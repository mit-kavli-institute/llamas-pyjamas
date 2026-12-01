"""Static per-(camera, slit-position) OH-line LSF-residual template (Phase B).

After the Phase-A per-line refine (:mod:`Sky.skyLineRefine`), a small (~1-3 % of line amplitude) but
COHERENT residual remains: an across-slit **LSF wing asymmetry** (line tilt / optical aberration), which
flips sign from one slit edge to the other and is **static/field-independent**. This module calibrates
that residual SHAPE once, per camera, as a function of slit position and offset-from-line-centre (in
the fixed-xshift frame), from many frames/fields with positive-outlier rejection (objects move between
dithers -> rejected).

It is applied by :func:`Sky.skyLineRefine.refine_fibre` as a ``delta * T[cam, slit](offset)`` basis term
with a per-line FITTED amplitude: the shape is static but its amplitude varies, so a fixed amplitude
does much worse.
"""
from __future__ import annotations

import logging
import os
from collections import defaultdict

import numpy as np
from astropy.io import fits

from llamas_pyjamas.Sky.skyLineRefine import refine_fibre

logger = logging.getLogger(__name__)

N_SLITBIN = 8                          # slit-position bins per camera
OFF = np.round(np.arange(-6.0, 6.0001, 0.3), 4)   # offset-from-line-centre grid (xshift px), 41 pts
AMP_FLOOR = 200.0                      # min line amplitude (counts) to contribute a profile
PAD_PIX = 12                           # native-pixel half-window around each line
SEARCH_PIX = 3                         # the profile is centred on the sky-line peak within this
# Isolated bright singlets used to calibrate the LSF shape (avoid blends/doublets, e.g. NaD). The
# wavelengths only LOCATE a line: each profile is centred on the sky-line peak, as refine_fibre does
# when it applies the template, so an air/vacuum or velocity offset of a pixel or two does not matter.
# Red: bright OH lines with no neighbour > 10% of their peak within 16 A (vacuum, measured on the
# 2026-10-01 sky); 21 lines give ~25k profiles per camera from 4 frames.
LINES_BY_CHANNEL = {
    "green": [5577.34, 6300.30],
    "red": [7277.97, 7341.78, 7794.80, 7823.51, 7965.48, 8027.69, 8400.96, 8869.93, 8887.48,
            8905.02, 8920.97, 8944.90, 8960.85, 9378.78, 9442.59, 9460.14, 9479.28, 9570.20,
            9793.52, 9874.87, 9917.94],
    "blue": [],
}


def _line_profile(w, c, sr, x, lam):
    """Normalised Phase-A residual profile of one line on the OFF grid (or None).

    Centred on the peak of the refined sky ``sr`` near ``lam`` (the reference point refine_fibre uses
    when it applies the template), not on the pixel nearest ``lam``.
    """
    if not (np.nanmin(w) < lam < np.nanmax(w)):
        return None
    near = int(np.argmin(np.abs(w - lam)))
    s0, s1 = max(0, near - SEARCH_PIX), min(w.size, near + SEARCH_PIX + 1)
    if not np.all(np.isfinite(sr[s0:s1])):
        return None
    pix = s0 + int(np.argmax(sr[s0:s1]))
    if pix in (s0, s1 - 1) and 0 < s0 and s1 < w.size:
        return None                                         # peak not inside the search window
    lo = max(0, pix - PAD_PIX); hi = min(w.size, pix + PAD_PIX + 1)
    sl = slice(lo, hi); xr = np.arange(hi - lo, dtype=float)
    sky = sr[sl]; cc = c[sl]; xsh = x[sl]
    if not (np.all(np.isfinite(sky)) and np.all(np.isfinite(cc)) and np.all(np.isfinite(xsh))):
        return None
    a = np.polyfit([xr[0], xr[-1]], [np.median(sky[:2]), np.median(sky[-2:])], 1)
    amp = np.nanmax(sky - np.polyval(a, xr))
    if not np.isfinite(amp) or amp < AMP_FLOOR:
        return None
    resid = cc - sky
    b = np.polyfit([xr[0], xr[-1]], [np.median(resid[:2]), np.median(resid[-2:])], 1)
    resid = resid - np.polyval(b, xr)                       # local DC removed
    x0 = x[pix]
    return np.interp(OFF, xsh - x0, resid / amp, left=np.nan, right=np.nan)


def _sky_rows(e, nf, sky_only):
    """Fibre rows to use: the sky fibres skyModel_1d recorded, else all (older pkls)."""
    m = getattr(e, "sky_fibre_mask", None) if sky_only else None
    if m is not None and len(m) == nf and np.any(m):
        return np.where(np.asarray(m, bool))[0], True
    return np.arange(nf), False


def _camera_items(d, channels):
    """(channel, camera label, extraction) for the wanted channels of one loaded pkl."""
    md = d.get("metadata", [])
    for i, e in enumerate(d["extractions"]):
        m = md[i] if i < len(md) else {}
        ch = str(m.get("channel", getattr(e, "channel", ""))).lower()
        if ch in channels and getattr(e, "sky", None) is not None:
            yield ch, f"{m.get('bench', getattr(e, 'bench', ''))}{m.get('side', getattr(e, 'side', ''))}", e


def collect_profiles(pkl_files, channels=("green",), lines_by_channel=None, sky_only=True):
    """Phase-A residual line profiles from sky1d pkls, each pkl loaded once.

    Returns ``({channel: {camera: [N_SLITBIN lists of profiles]}}, info)``; ``info`` records
    whether sky-only rows were available (``sky_rows``) and the frames' primary headers.
    """
    from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas
    lbc = dict(LINES_BY_CHANNEL); lbc.update(lines_by_channel or {})
    stacks = {ch: defaultdict(lambda: [[] for _ in range(N_SLITBIN)]) for ch in channels}
    info = {"sky_rows": set(), "headers": []}
    for f in pkl_files:
        d = ExtractLlamas.loadExtraction(f)
        info["headers"].append(d.get("primary_header"))
        for ch, cam, e in _camera_items(d, channels):
            lines = lbc.get(ch, [])
            W = np.asarray(e.wave, float); C = np.asarray(e.counts, float)
            X = np.asarray(e.xshift, float); S = np.asarray(e.sky, float)
            nf = W.shape[0]
            rows, used_mask = _sky_rows(e, nf, sky_only)
            info["sky_rows"].add(used_mask)
            for fb in rows:
                sr = S[fb] + refine_fibre(C[fb], S[fb])     # Phase-A refined sky
                sb = min(N_SLITBIN - 1, int((fb / max(1, nf - 1)) * N_SLITBIN))
                for lam in lines:
                    prof = _line_profile(W[fb], C[fb], sr, X[fb], lam)
                    if prof is not None:
                        stacks[ch][cam][sb].append(prof)
        del d
    return stacks, info


def templates_from_profiles(stacks_ch, channel="green"):
    """Median the profiles of one channel into ``(templates, OFF, diag)``."""
    templates = {}; diag = {"n_prof": {}}
    for cam, bins in stacks_ch.items():
        T = np.zeros((N_SLITBIN, OFF.size))
        n = np.zeros(N_SLITBIN, int)
        for sb in range(N_SLITBIN):
            if bins[sb]:
                A = np.vstack(bins[sb])
                T[sb] = np.nanmedian(A, axis=0)             # median rejects object positives
                n[sb] = A.shape[0]
        templates[cam] = np.nan_to_num(T)
        diag["n_prof"][cam] = n.tolist()
        logger.info("skyLineTemplate[%s]: %s built from %d profiles", channel, cam, int(n.sum()))
    return templates, OFF, diag


def build_line_template(pkl_files, channel="green", lines=None, sky_only=True):
    """Build the per-(camera, slit-bin) LSF-residual template from a list of sky1d pkls.

    ``lines`` (wavelengths, A) overrides :data:`LINES_BY_CHANNEL` for the channel. With
    ``sky_only`` only the fibres skyModel_1d used for the sky contribute (all fibres for
    pkls made before that was recorded). Returns ``(templates, off, diag)``: ``templates``
    maps benchside -> ``(N_SLITBIN, len(OFF))`` (normalised residual / line amplitude).
    """
    lines = list(lines) if lines is not None else LINES_BY_CHANNEL.get(channel, [])
    if not lines:
        logger.warning("skyLineTemplate: no calibration lines defined for channel %r", channel)
    stacks, _info = collect_profiles(pkl_files, (channel,), {channel: lines}, sky_only)
    return templates_from_profiles(stacks[channel], channel)


def save_template(path, templates, off, channel="green", diag=None, meta=None):
    """Write the template to FITS: primary header carries the grid, one ImageHDU per camera.

    ``meta`` (optional) is the provenance: keys ``frames`` (names), ``dates``
    (DATE-OBS values), ``extmeth``, ``exthw``, ``pipever``, ``lines``, ``sky_only``,
    ``heldout`` ({camera: fractional change of the held-out at-line residual}).
    """
    hdus = [fits.PrimaryHDU()]
    h0 = hdus[0].header
    h0["CHANNEL"] = channel; h0["NSLITBIN"] = N_SLITBIN
    h0["NOFF"] = len(off); h0["OFF0"] = float(off[0]); h0["OFFSTEP"] = float(off[1] - off[0])
    meta = meta or {}
    if meta:
        dates = sorted(str(x) for x in meta.get("dates", []) if x)
        h0["TNFRAME"] = (len(meta.get("frames", [])), "Frames the template was built from")
        if dates:
            h0["TDATE0"] = (dates[0], "First DATE-OBS of those frames")
            h0["TDATE1"] = (dates[-1], "Last DATE-OBS of those frames")
        h0["EXTMETH"] = (str(meta.get("extmeth") or "unknown"), "Extraction method of the frames")
        if meta.get("exthw") is not None:
            h0["EXTHW"] = (meta["exthw"], "Extraction half-width")
        h0["PIPEVER"] = (str(meta.get("pipever") or "unknown"), "Pipeline commit that built it")
        h0["SKYONLY"] = (bool(meta.get("sky_only", False)), "Profiles from sky fibres only")
        h0["NLINES"] = (len(meta.get("lines", [])), "Calibration lines")
        ho = meta.get("heldout") or {}
        if ho:
            h0["HOGAIN"] = (float(np.median(list(ho.values()))),
                            "Median held-out change of at-line residual")
        for f in meta.get("frames", []):
            h0.add_history(f"frame {f}")
        h0.add_history("lines " + " ".join(f"{x:.2f}" for x in meta.get("lines", [])))
    for cam, T in templates.items():
        hdu = fits.ImageHDU(np.asarray(T, np.float32), name=cam)
        if diag and cam in diag.get("n_prof", {}):
            hdu.header["NPROF"] = int(np.sum(diag["n_prof"][cam]))
        if cam in (meta.get("heldout") or {}):
            hdu.header["HOGAIN"] = (float(meta["heldout"][cam]),
                                    "Held-out change of at-line residual (fraction)")
        hdus.append(hdu)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    logger.info("skyLineTemplate: wrote %s (%d cameras)", path, len(templates))


def load_template(path, channel="green"):
    """Load a template written by :func:`save_template`. Returns ``(templates, off)``."""
    templates = {}
    with fits.open(path) as h:
        h0 = h[0].header
        n = int(h0["NOFF"]); off = h0["OFF0"] + h0["OFFSTEP"] * np.arange(n)
        for hdu in h[1:]:
            if hdu.data is not None:
                templates[hdu.name] = np.asarray(hdu.data, float)
    return templates, off


# ---------------------------------------------------------------------------
# Packaged templates and ``sky_line_template = auto``
# ---------------------------------------------------------------------------

#: Templates shipped with the pipeline, ``line_template_{channel}_{YYYY-MM}.fits``.
PACKAGED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "LUT", "sky_line_templates")
MAX_AGE_DAYS = 183        # warn when the nearest packaged template is further than this from the frame


def _day(s):
    """Days since 1970 of an ISO date/time string (only the date part is used); None if unparseable."""
    import datetime
    try:
        return (datetime.date.fromisoformat(str(s).strip()[:10]) - datetime.date(1970, 1, 1)).days
    except ValueError:
        return None


def packaged_templates(channel, directory=None):
    """The packaged templates of one channel: list of dicts with ``path``, ``day0``, ``day1``, ``extmeth``."""
    import glob
    out = []
    for p in sorted(glob.glob(os.path.join(directory or PACKAGED_DIR, f"line_template_{channel}_*.fits"))):
        try:
            h0 = fits.getheader(p, 0)
        except OSError as exc:
            logger.warning("skyLineTemplate: cannot read packaged template %s (%s)", p, exc)
            continue
        d0, d1 = _day(h0.get("TDATE0")), _day(h0.get("TDATE1"))
        if d0 is None or d1 is None:
            continue
        out.append({"path": p, "day0": d0, "day1": d1,
                    "extmeth": str(h0.get("EXTMETH", "unknown")).strip().lower()})
    return out


def select_packaged_template(channel, date_obs, extmeth=None, directory=None):
    """Pick the packaged template for a frame: same extraction method if one exists, then the nearest
    in date (zero inside a template's date range). Returns ``(path or None, [warnings])``."""
    cands = packaged_templates(channel, directory)
    if not cands:
        return None, []
    warns = []
    meth = str(extmeth).strip().lower() if extmeth else None
    if meth == "optimal":
        meth = "horne"
    if meth:
        same = [c for c in cands if c["extmeth"] == meth]
        if same:
            cands = same
        else:
            warns.append(f"no packaged {channel} template for extraction method '{meth}' "
                         f"(have {sorted({c['extmeth'] for c in cands})})")
    day = _day(date_obs)
    if day is None:
        best = max(cands, key=lambda c: c["day1"])          # no date: the most recent
        warns.append(f"frame has no usable DATE-OBS; using the newest {channel} template")
        return best["path"], warns
    dist = [max(c["day0"] - day, day - c["day1"], 0) for c in cands]
    i = int(np.argmin(dist))
    if dist[i] > MAX_AGE_DAYS:
        warns.append(f"nearest packaged {channel} template {os.path.basename(cands[i]['path'])} is "
                     f"{dist[i]} days from the frame; consider building one for this run")
    return cands[i]["path"], warns


# ---------------------------------------------------------------------------
# Building a template for a run, with held-out validation
# ---------------------------------------------------------------------------

MIN_FRAMES = 4            # frames needed (half build, half test)
MIN_EXPTIME = 900.0       # s; shorter frames have too few lines above AMP_FLOOR
MIN_PROFILES = 2000       # per camera, from the build half
GATE_GAIN = -0.03         # a camera's template is kept if the held-out residual drops >= 3%
HALF_WIN = 4              # +- px window (centred on the sky peak) for the at-line residual


def _lineonly(y):
    xr = np.arange(y.size)
    a = np.polyfit([xr[0], xr[-1]], [np.median(y[:2]), np.median(y[-2:])], 1)
    return y - np.polyval(a, xr)


def at_line_residual(science, metadata, channel, lines, sky_only=True):
    """{camera: [std(counts - sky) / line amplitude]} over sky fibres and lines, +-HALF_WIN px."""
    out = {}
    d = {"extractions": science, "metadata": metadata}
    for ch, cam, e in _camera_items(d, (channel,)):
        W = np.asarray(e.wave, float); C = np.asarray(e.counts, float); S = np.asarray(e.sky, float)
        nf = W.shape[0]
        rows, _ = _sky_rows(e, nf, sky_only)
        for fb in rows:
            w = W[fb]
            if not np.any(np.isfinite(w)):
                continue
            for lam in lines:
                if not (np.nanmin(w) < lam < np.nanmax(w)):
                    continue
                near = int(np.nanargmin(np.abs(w - lam)))
                s0, s1 = max(0, near - SEARCH_PIX), min(w.size, near + SEARCH_PIX + 1)
                if not np.all(np.isfinite(S[fb, s0:s1])):
                    continue
                p = s0 + int(np.argmax(S[fb, s0:s1]))
                lo, hi = p - HALF_WIN, p + HALF_WIN + 1
                if lo < 0 or hi > w.size:
                    continue
                c, s = C[fb, lo:hi], S[fb, lo:hi]
                if not (np.all(np.isfinite(c)) and np.all(np.isfinite(s))):
                    continue
                sl = _lineonly(s); amp = np.nanmax(sl)
                if amp < AMP_FLOOR:
                    continue
                out.setdefault(cam, []).append(np.std(_lineonly(c) - sl) / amp)
    return out


def _pipever():
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.run(["git", "-C", here, "describe", "--always", "--dirty"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:                                              # noqa: BLE001
        return "unknown"


def select_frames(pkl_files, min_exptime=MIN_EXPTIME):
    """(kept, skipped) sky1d pkls: kept are at least ``min_exptime`` long, sorted by time."""
    from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas
    kept, skipped = [], []
    for f in sorted(pkl_files):
        try:
            h = ExtractLlamas.loadExtraction(f).get("primary_header") or {}
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((f, f"unreadable ({exc})"))
            continue
        t = h.get("REXPTIME", h.get("EXPTIME"))
        try:
            t = float(t)
        except (TypeError, ValueError):
            t = None
        if t is None or t < min_exptime:
            skipped.append((f, f"exposure {t} s < {min_exptime:g} s"))
        else:
            kept.append(f)
    return kept, skipped


def build_run_templates(pkl_files, out_dir, channels=("green", "red"), sky_only=True,
                        min_frames=MIN_FRAMES, min_exptime=MIN_EXPTIME, tag=None):
    """Build, validate and write LSF templates for one run.

    The frames (``*_sky1d_extractions.pkl``, at least ``min_exptime`` long) are split by
    time into alternate build and test halves. A template built from the build half is
    applied to the test half; a camera keeps its template only if that lowers the median
    at-line residual by at least ``-GATE_GAIN`` (3%). The written template is then built
    from all the frames, for the cameras that passed. A channel with no passing camera
    gets no file. Returns ``{channel: {'path', 'heldout', 'kept', 'dropped', 'reason'}}``.
    """
    import copy
    from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas
    from llamas_pyjamas.Sky.skyLineRefine import refine_sky_lines_pkl
    frames, skipped = select_frames(pkl_files, min_exptime)
    for f, why in skipped:
        logger.info("skyLineTemplate: skipping %s (%s)", os.path.basename(f), why)
    report = {}
    if len(frames) < min_frames:
        msg = (f"{len(frames)} frame(s) of at least {min_exptime:g} s; need {min_frames}. "
               f"Use the packaged template instead.")
        logger.warning("skyLineTemplate: %s", msg)
        return {ch: {"path": None, "reason": msg} for ch in channels}
    build, test = frames[0::2], frames[1::2]
    lines = {ch: LINES_BY_CHANNEL.get(ch, []) for ch in channels}
    stacks, _ = collect_profiles(build, channels, lines, sky_only)
    held = {ch: templates_from_profiles(stacks[ch], ch)[0] for ch in channels}
    nprof = {ch: {c: sum(len(b) for b in bins) for c, bins in stacks[ch].items()} for ch in channels}
    res = {ch: {"A": {}, "T": {}} for ch in channels}
    for f in test:
        d = ExtractLlamas.loadExtraction(f)
        keep = [i for i, m in enumerate(d["metadata"]) if str(m.get("channel")).lower() in channels]
        sci = [d["extractions"][i] for i in keep]
        md = [d["metadata"][i] for i in keep]
        a = copy.deepcopy(sci)
        refine_sky_lines_pkl(a, {}, md)
        refine_sky_lines_pkl(sci, {}, md, templates=held, offgrid=OFF)
        for ch in channels:
            for k, v in at_line_residual(a, md, ch, lines[ch], sky_only).items():
                res[ch]["A"].setdefault(k, []).extend(v)
            for k, v in at_line_residual(sci, md, ch, lines[ch], sky_only).items():
                res[ch]["T"].setdefault(k, []).extend(v)
        del d, a, sci
    stacks_all, info = collect_profiles(frames, channels, lines, sky_only)
    hdrs = [h for h in info["headers"] if h is not None]
    tag = tag or (sorted(str(h.get("DATE-OBS", "")) for h in hdrs) or ["run"])[0][:7]
    for ch in channels:
        heldout, kept, dropped = {}, [], {}
        for cam in sorted(held[ch]):
            A, T = res[ch]["A"].get(cam, []), res[ch]["T"].get(cam, [])
            if nprof[ch].get(cam, 0) < MIN_PROFILES or not A or not T:
                dropped[cam] = f"{nprof[ch].get(cam, 0)} profiles"
                continue
            g = float(np.median(T) / np.median(A) - 1.0)
            heldout[cam] = g
            (kept.append(cam) if g <= GATE_GAIN else dropped.__setitem__(cam, f"held-out {100 * g:+.0f}%"))
        if not kept:
            report[ch] = {"path": None, "heldout": heldout, "kept": [], "dropped": dropped,
                          "reason": "no camera improved on the held-out frames"}
            continue
        T_all, off, diag = templates_from_profiles(stacks_all[ch], ch)
        T_all = {c: T_all[c] for c in kept if c in T_all}
        meta = {"frames": [os.path.basename(f) for f in frames],
                "dates": [h.get("DATE-OBS") for h in hdrs],
                "extmeth": next((h.get("EXTMETH") for h in hdrs if h.get("EXTMETH")), None),
                "exthw": next((h.get("EXTHW") for h in hdrs if h.get("EXTHW") is not None), None),
                "pipever": _pipever(), "lines": lines[ch],
                "sky_only": sky_only and True in info["sky_rows"],
                "heldout": {c: heldout[c] for c in kept}}
        path = os.path.join(out_dir, f"line_template_{ch}_{tag}.fits")
        os.makedirs(out_dir, exist_ok=True)
        save_template(path, T_all, off, ch, diag, meta)
        report[ch] = {"path": path, "heldout": heldout, "kept": kept, "dropped": dropped,
                      "reason": ""}
    return report


def _main(argv=None):
    import argparse
    import glob
    p = argparse.ArgumentParser(
        prog="python -m llamas_pyjamas.Sky.skyLineTemplate",
        description="Build OH-line LSF-residual templates for one run from its sky1d pkls "
                    "(reduce with save_extraction_pkl = true), with a held-out check.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build + validate templates")
    b.add_argument("extractions_dir")
    b.add_argument("--out", default=None, help="output folder (default <extractions_dir>/line_templates)")
    b.add_argument("--channels", nargs="+", default=["green", "red"])
    b.add_argument("--min-exptime", type=float, default=MIN_EXPTIME)
    b.add_argument("--min-frames", type=int, default=MIN_FRAMES)
    b.add_argument("--all-fibres", action="store_true", help="use all fibres, not only sky fibres")
    b.add_argument("--tag", default=None, help="file tag (default YYYY-MM of the first frame)")
    a = p.parse_args(argv)
    pkls = sorted(glob.glob(os.path.join(a.extractions_dir, "*_sky1d_extractions.pkl")))
    if not pkls:
        p.error(f"no *_sky1d_extractions.pkl in {a.extractions_dir}")
    out = a.out or os.path.join(a.extractions_dir, "line_templates")
    rep = build_run_templates(pkls, out, tuple(a.channels), not a.all_fibres,
                              a.min_frames, a.min_exptime, a.tag)
    for ch, r in rep.items():
        print(f"\n{ch}: " + (f"wrote {r['path']}" if r.get("path") else f"NO TEMPLATE ({r['reason']})"))
        for cam, g in sorted((r.get("heldout") or {}).items()):
            mark = "kept" if cam in r.get("kept", []) else "dropped"
            print(f"  {cam}: held-out at-line residual {100 * g:+.0f}%  ({mark})")
        for cam, why in sorted((r.get("dropped") or {}).items()):
            if cam not in (r.get("heldout") or {}):
                print(f"  {cam}: dropped ({why})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _main()
