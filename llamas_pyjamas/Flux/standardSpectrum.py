"""
Total-flux spectrum of a standard star with an aperture that follows it in wavelength.

At high airmass (or with the ADC off) differential atmospheric refraction walks a star across
the IFU with wavelength: the oct26 Feige110 frames at airmass 1.9 move 2.7-5.3" between 3500 and
9600 A. A fixed aperture then keeps a wavelength-dependent fraction of the light, and a
sensitivity function built from it is wrong in colour (low in the blue). Here the aperture
follows the star instead:

1. the centroid track vs wavelength is measured and fitted linearly in air refractivity
   (:func:`llamas_pyjamas.Combine.spectrum.measure_dar`, the combine's own DAR model);
2. every fibre is resampled onto one wavelength grid per channel (the combine's resampler);
3. at each wavelength the fibres within ``radius`` (default 6") of the track are summed. At 6"
   this is the star's total flux, red PSF halo included, so no aperture correction is applied.

A masked pixel inside the aperture would otherwise count as zero flux. Short gaps are filled
along wavelength from the same fibre; a fibre with too little good data in the aperture (e.g. a
bad-fibre-table fibre) gets its share of the total from the star's fitted PSF. Because the 6"
aperture holds all the light, that only rescales the live sum by 1/(1 - dead PSF fraction); the
PSF never shapes the spectrum. The fraction of the summed flux that had to be filled is
returned so a caller can judge it.

Several exposures of the same standard are summed (total counts over total exposure time), each
with its own track. The result feeds :func:`llamas_pyjamas.Flux.sensFunc.build_sensfunc`, so the
masks, fit and saved file are those of the interactive path.

Command line (writes the sensitivity function and a QA plot)::

    python -m llamas_pyjamas.Flux.standardSpectrum STD_RSS [STD_RSS ...] [-o OUT] [--radius 6]

Functions
---------
track_aperture_spectrum   Total-flux spectrum per channel of one SuperRSS along a DAR track
standard_spectrum         The same for one standard exposure on disk (finds the star itself)
build_dar_sensfunc        Sensitivity function from one or more standard exposures
"""

import argparse
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits

logger = logging.getLogger(__name__)

#: Aperture radius (arcsec). 6" holds the whole star at LLAMAS seeing, red halo included.
DEFAULT_RADIUS_ARCSEC = 6.0
#: Radius (arcsec) used to centroid the star when measuring the DAR track.
TRACK_RADIUS_ARCSEC = 3.0
#: A fibre needs this fraction of its in-aperture pixels good to be filled along wavelength;
#: below it the fibre is treated as dead and gets its PSF share of the total.
MIN_GOOD_FRAC = 0.5
#: Above this fraction of filled flux in a channel a warning is logged.
FILL_WARN_FRAC = 0.02
#: Aperture label recorded in the sensitivity function (meta 'aperture').
APERTURE_LABEL = 'dartrack'


@dataclass
class TrackSpectrum:
    """One channel's total-flux spectrum along the track (flux in the SuperRSS plane units)."""
    channel: str
    wave: np.ndarray
    flux: np.ndarray
    var: np.ndarray
    filled_frac: float          #: fraction of the summed flux that came from filled pixels
    n_fibres: int               #: fibres that entered the aperture at some wavelength


@dataclass
class StandardSpectrum:
    """A standard exposure's track-aperture spectra, with the provenance a sensfunc records."""
    path: str
    exptime: float
    airmass: Optional[float]
    spectra: Dict[str, TrackSpectrum]
    dar_shift: float            #: centroid shift across the band (arcsec)
    track: object = None        #: the fitted DARModel
    header: Optional[fits.Header] = None
    notes: List[str] = field(default_factory=list)


def _fill_along_wave(x: np.ndarray, bad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of one fibre's INTERIOR bad samples from its good ones. Samples
    beyond its first/last good one are outside its coverage and stay bad (never extrapolated).
    Returns ``(x, filled)``."""
    good = ~bad
    filled = np.zeros_like(bad)
    if good.all() or good.sum() < 2:
        return x, filled
    idx = np.arange(x.size)
    g = idx[good]
    filled = bad & (idx > g[0]) & (idx < g[-1])
    out = x.copy()
    out[filled] = np.interp(idx[filled], g, x[good])
    return out, filled


def _psf_fraction(dx, dy, cx, cy, sigma, solid_angle):
    """Fraction of the star's total flux in each fibre at each wavelength: a circular Gaussian
    PSF of width ``sigma`` (scalar or per wavelength) centred on the track, times the fibre area."""
    s = np.broadcast_to(np.asarray(sigma, float), cx.shape)[None, :]
    r2 = (dx[:, None] - cx[None, :]) ** 2 + (dy[:, None] - cy[None, :]) ** 2
    return np.exp(-0.5 * r2 / s ** 2) * solid_angle[:, None] / (2.0 * np.pi * s ** 2)


#: Wavelength samples per chunk when fitting the PSF width along the track.
PSF_CHUNK = 40


def _sigma_along_track(x, ok, dx, dy, cx, cy, default=0.6):
    """Circular-Gaussian PSF sigma (arcsec) per wavelength, fitted in chunks around the track
    centre to the live fibres within 3" (so the DAR walk never broadens it); chunks that fail
    take the median of the others."""
    from scipy.optimize import curve_fit

    def g(r, a, s):
        return a * np.exp(-0.5 * (r / s) ** 2)

    nw = x.shape[1]
    starts = np.arange(0, nw, PSF_CHUNK)
    sig = np.full(starts.size, np.nan)
    for k, s0 in enumerate(starts):
        sl = slice(s0, min(s0 + PSF_CHUNK, nw))
        mid = (sl.start + sl.stop - 1) // 2
        r = np.hypot(dx - cx[mid], dy - cy[mid])
        use = (r < TRACK_RADIUS_ARCSEC) & ok[:, sl].all(axis=1)
        if use.sum() < 6:
            continue
        f = x[use, sl].mean(axis=1)
        if not np.any(f > 0):
            continue
        try:
            p, _ = curve_fit(g, r[use], f, p0=(f.max(), default), maxfev=2000,
                             bounds=([0.0, 0.2], [np.inf, TRACK_RADIUS_ARCSEC]))
            sig[k] = p[1]
        except (RuntimeError, ValueError):
            continue
    if not np.isfinite(sig).any():
        return np.full(nw, default)
    sig = np.where(np.isfinite(sig), sig, np.nanmedian(sig))
    centres = np.array([(s0 + min(s0 + PSF_CHUNK, nw) - 1) / 2 for s0 in starts])
    return np.interp(np.arange(nw), centres, sig)


def track_aperture_spectrum(super_rss, ra: float, dec: float, track,
                            radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
                            channels: Optional[Sequence[str]] = None,
                            dwave: Optional[float] = None,
                            psf_sigma: Optional[float] = None
                            ) -> Dict[str, TrackSpectrum]:
    """Sum, per wavelength, every fibre within ``radius_arcsec`` of the DAR track.

    ``track`` is a :class:`~llamas_pyjamas.Combine.spectrum.DARModel` (offsets in arcsec from
    ``(ra, dec)``), or None for a fixed centre at ``(ra, dec)``. Masked samples inside the
    aperture never count as zero flux: short gaps are filled along wavelength within the fibre,
    and a fibre with too little good data gets its share of the total from the star's PSF: a
    circular Gaussian whose width is fitted around the track in wavelength chunks (or the fixed
    ``psf_sigma``, arcsec).
    """
    from llamas_pyjamas.Combine.cube import _resample_fibres, _wave_grid
    from llamas_pyjamas.Combine.spectrum import _subselect

    chans = [c for c in ('blue', 'green', 'red')
             if c in super_rss.channels and (channels is None or c in channels)]
    cosd = np.cos(np.deg2rad(dec))
    out: Dict[str, TrackSpectrum] = {}
    for c in chans:
        st = super_rss.channels[c]
        dx = (st.ra - ra) * cosd * 3600.0
        dy = (st.dec - dec) * 3600.0
        wl_all, _ = _wave_grid(st, dwave, None)
        if track is not None:
            cx, cy = track.center(wl_all)
        else:
            cx, cy = np.zeros_like(wl_all), np.zeros_like(wl_all)
        # fibres that are inside the aperture at SOME wavelength (plus the neighbour margin)
        dmin = np.min(np.hypot(dx[:, None] - cx[None, ::50], dy[:, None] - cy[None, ::50]), axis=1)
        sel = np.isfinite(dmin) & (dmin < radius_arcsec + 1.0)
        if sel.sum() == 0:
            continue
        sub = _subselect(st, sel)
        x, V, bad = _resample_fibres(sub, wl_all, units='flux')
        sdx, sdy = dx[sel], dy[sel]
        inap = np.hypot(sdx[:, None] - cx[None, :], sdy[:, None] - cy[None, :]) <= radius_arcsec
        x = x.astype(np.float64)
        filled = np.zeros_like(bad)

        # 1. fill along wavelength within each fibre that is mostly good where it is in aperture
        dead = np.zeros(sub.n_fibres, bool)
        for i in range(sub.n_fibres):
            need = inap[i]
            if not need.any():
                continue
            b = bad[i]
            if not (b & need).any():
                continue
            if (~b[need]).mean() < MIN_GOOD_FRAC:
                dead[i] = True
                continue
            x[i], f = _fill_along_wave(x[i], b)
            vfin = V[i][~b]
            V[i] = np.where(f, np.median(vfin) if vfin.size else np.inf, V[i])
            filled[i] = f
            bad[i] = b & ~f

        # 2. sum the live fibres; dead ones get their PSF share of the total. With the aperture
        #    holding all the light, total = live / (1 - sum of the dead fibres' PSF fractions):
        #    the PSF model only sets the (small) dead fraction, never the shape of the spectrum.
        Vf = np.where(np.isfinite(V), V, 0.0)
        live = inap & ~dead[:, None]
        flux_live = np.sum(np.where(live, x, 0.0), axis=0)
        var_live = np.sum(np.where(live, Vf, 0.0), axis=0)
        dead_in = inap & dead[:, None]
        if dead_in.any():
            sigma = (psf_sigma if psf_sigma is not None else
                     _sigma_along_track(x, ~bad & ~dead[:, None], sdx, sdy, cx, cy))
            pfrac = _psf_fraction(sdx, sdy, cx, cy, sigma, sub.solid_angle)   # (nsel, nw)
            pdead = np.clip(np.sum(np.where(dead_in, pfrac, 0.0), axis=0), 0.0, 0.5)
            scale = 1.0 / (1.0 - pdead)
            x = np.where(dead_in, pfrac * (flux_live * scale)[None, :], x)
            filled |= dead_in
            flux = flux_live * scale
            var = var_live * scale ** 2
        else:
            flux, var = flux_live, var_live
        # complete coverage: where a live in-aperture fibre still has no data (outside its
        # wavelength coverage) the sum is incomplete, so that wavelength is left out
        incomplete = np.any(live & bad, axis=0)
        flux = np.where(incomplete, np.nan, flux)
        var = np.where(incomplete, np.nan, var)
        fill_flux = np.sum(np.where(inap & filled, np.clip(x, 0.0, None), 0.0))
        tot_flux = np.sum(np.where(inap, np.clip(x, 0.0, None), 0.0))
        frac = float(fill_flux / tot_flux) if tot_flux > 0 else 0.0
        if frac > FILL_WARN_FRAC:
            logger.warning('%s: %.1f%% of the aperture flux came from filled (masked) samples',
                           c, 100 * frac)
        out[c] = TrackSpectrum(channel=c, wave=wl_all, flux=flux, var=var, filled_frac=frac,
                               n_fibres=int(np.any(inap, axis=1).sum()))
    return out


def _brightest_position(super_rss, channel: str = 'green') -> Tuple[float, float]:
    """(ra, dec) of the brightest fibre over the channel (the standard dominates the field)."""
    from llamas_pyjamas.Combine.spectrum import _full_band
    chans = [channel] if channel in super_rss.channels else list(super_rss.channels)
    lo, hi = _full_band(super_rss, chans)
    ft = super_rss.collapse_band(lo, hi, channels=chans)
    k = int(np.nanargmax(ft.value))
    return float(ft.ra[k]), float(ft.dec[k])


def standard_spectrum(rss_path: str, radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
                      channels: Optional[Sequence[str]] = None) -> StandardSpectrum:
    """Track-aperture spectra (counts/s) of the standard in one exposure.

    Reads the exposure's final stage (any channel's file may be given) on the instrumental SKYSUB
    plane, finds the star as the brightest fibre, refines the centroid and fits the DAR track.
    """
    from llamas_pyjamas.Combine.spectrum import _full_band, measure_dar
    from llamas_pyjamas.Combine.superRSS import build_super_rss
    from llamas_pyjamas.File.llamasRSS import final_rss

    final = final_rss(rss_path)
    sr = build_super_rss([final], plane='skysub', channels=channels, reject_bad_fibres=False)
    meta = sr.exposures[0]
    ra0, dec0 = _brightest_position(sr)
    track = measure_dar(sr, ra0, dec0, radius_arcsec=TRACK_RADIUS_ARCSEC)
    if track is None:
        raise ValueError(f'{os.path.basename(final)}: could not measure the star\'s centroid track')
    lo, hi = _full_band(sr, None)
    spectra = track_aperture_spectrum(sr, ra0, dec0, track, radius_arcsec=radius_arcsec,
                                      channels=channels)
    if not spectra:
        raise ValueError(f'{os.path.basename(final)}: no channel had fibres in the aperture')
    hdr = fits.getheader(final, 0)
    return StandardSpectrum(path=final, exptime=float(meta.exptime),
                            airmass=(float(meta.airmass) if np.isfinite(meta.airmass) else None),
                            spectra=spectra, dar_shift=float(track.shift(lo, hi)), track=track,
                            header=hdr)


def _stack_counts(stds: Sequence[StandardSpectrum]) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], float]:
    """Sum several exposures' spectra as COUNTS on the first exposure's grid per channel.

    Returns ``({channel: (wave, counts)}, total_exptime)``. A channel missing from any exposure
    is left out, so every wavelength has the same total exposure time.
    """
    chans = [c for c in stds[0].spectra if all(c in s.spectra for s in stds)]
    total_t = float(sum(s.exptime for s in stds))
    out = {}
    for c in chans:
        wave = stds[0].spectra[c].wave
        counts = np.zeros_like(wave)
        for s in stds:
            ts = s.spectra[c]
            counts += np.interp(wave, ts.wave, ts.flux, left=np.nan, right=np.nan) * s.exptime
        good = np.isfinite(counts)
        out[c] = (wave[good], counts[good])
    return out, total_t


def build_dar_sensfunc(rss_paths: Sequence[str], radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
                       **fit_kwargs):
    """Sensitivity function from one or more exposures of the same standard, track aperture.

    Returns ``(SensFunc, [StandardSpectrum, ...])``. The standard is identified from the first
    exposure's pointing; every exposure must match the same star and share FFVER and the
    extraction method (the sensfunc records them, and the apply step refuses mismatches).
    """
    from llamas_pyjamas.File.llamasRSS import rss_stage
    from llamas_pyjamas.Flux.fluxStandards import load_catalog
    from llamas_pyjamas.Flux.sensFunc import build_sensfunc
    from llamas_pyjamas.Utils.recipes import (LEGACY_EXTMETH, normalise_method,
                                              pipeline_git_version)

    stds = [standard_spectrum(p, radius_arcsec=radius_arcsec) for p in rss_paths]
    cat = load_catalog()
    names, ffvers, methods, stages = set(), set(), set(), set()
    for s in stds:
        m = cat.match_header(s.header)
        if m is None:
            raise ValueError(f'{os.path.basename(s.path)} does not point at a catalogue standard')
        names.add(m.name)
        ffvers.add(int(s.header.get('FFVER', 1)))
        methods.add(normalise_method(s.header.get('EXTMETH', LEGACY_EXTMETH)))
        stages.add(rss_stage(s.path))
    for what, vals in (('standard', names), ('FFVER', ffvers), ('extraction method', methods),
                       ('RSS stage', stages)):
        if len(vals) != 1:
            raise ValueError(f'the exposures differ in {what}: {sorted(map(str, vals))}')
    match = cat.match_header(stds[0].header)
    ref_wave, ref_flux = match.standard.load_spectrum()

    spectra, total_t = _stack_counts(stds)
    ams = [(s.airmass, s.exptime) for s in stds if s.airmass is not None]
    airmass = (sum(a * t for a, t in ams) / sum(t for _, t in ams)) if ams else None
    stage = stages.pop()
    meta = {'standard': match.name, 'rssstage': stage, 'fibrflat': stage != 'base',
            'ffver': ffvers.pop(), 'extmeth': methods.pop(),
            'stdfile': os.path.basename(stds[0].path), 'nstdexp': len(stds),
            'naper': len(spectra), 'aperture': APERTURE_LABEL, 'aprad': float(radius_arcsec),
            'darshift': round(max(s.dar_shift for s in stds), 3),
            'filled': round(max(ts.filled_frac for s in stds for ts in s.spectra.values()), 4),
            'gitver': pipeline_git_version()}
    sens = build_sensfunc(spectra, total_t, ref_wave, ref_flux, airmass=airmass, meta=meta,
                          **fit_kwargs)
    return sens, stds


def qa_plot(sens, stds: Sequence[StandardSpectrum], path: str) -> str:
    """Sensitivity per channel, the per-exposure count-rate spectra, and the DAR tracks."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    colours = {'blue': 'tab:blue', 'green': 'tab:green', 'red': 'tab:red'}
    for name, ch in sens.channels.items():
        ok = np.isfinite(ch.raw) & (ch.raw > 0)
        ax[0].plot(ch.wave[ok], ch.raw[ok], ',', color=colours.get(name, 'k'), alpha=0.3)
        ax[0].plot(ch.wave, ch.sens, color=colours.get(name, 'k'), lw=1.2, label=name)
    ax[0].set_yscale('log')
    ax[0].set_xlabel('wavelength (A)')
    ax[0].set_ylabel('S = F_ref / (counts/s)')
    ax[0].set_title(f"{sens.meta.get('standard')}  {sens.meta.get('nstdexp')} exp, "
                    f"{sens.meta.get('aprad')}\" track aperture")
    ax[0].legend(fontsize=8)
    for s in stds:
        lab = os.path.basename(s.path).split('_RSS')[0].replace('LLAMAS_', '')
        for c, ts in s.spectra.items():
            ax[1].plot(ts.wave, ts.flux, lw=0.5, color=colours.get(c, 'k'), alpha=0.7)
        ax[1].plot([], [], lw=0.8, label=f'{lab} X={s.airmass}')
        wl = np.linspace(3500, 9800, 60)
        cx, cy = s.track.center(wl)
        ax[2].plot(cx, cy, '-', lw=1)
        ax[2].plot(cx[0], cy[0], 'o', ms=3, color='tab:blue')
        ax[2].plot(cx[-1], cy[-1], 's', ms=3, color='tab:red')
    ax[1].set_xlabel('wavelength (A)')
    ax[1].set_ylabel('counts/s in the track aperture')
    ax[1].legend(fontsize=6)
    ax[2].set_aspect('equal')
    ax[2].set_xlabel('dRA (arcsec)')
    ax[2].set_ylabel('dDec (arcsec)')
    ax[2].set_title('DAR track 3500 A (o) -> 9800 A (s)')
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def default_output(rss_paths: Sequence[str]) -> str:
    """``<first exposure>_sensfunc_dar.fits`` beside the first file (``_dar<N>exp`` for N > 1)."""
    from llamas_pyjamas.Combine.superRSS import exposure_prefix
    first = rss_paths[0]
    base = os.path.basename(exposure_prefix(first))
    tag = '_sensfunc_dar' + (f'{len(rss_paths)}exp' if len(rss_paths) > 1 else '')
    return os.path.join(os.path.dirname(first), base + tag + '.fits')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Sensitivity function from standard-star exposures, '
                                             'with an aperture that follows the star in wavelength '
                                             '(total flux; corrects differential refraction).')
    ap.add_argument('rss', nargs='+', help='standard RSS file(s); any channel of each exposure')
    ap.add_argument('-o', '--output', help='output sensfunc FITS (default: beside the first file)')
    ap.add_argument('--radius', type=float, default=DEFAULT_RADIUS_ARCSEC,
                    help=f'aperture radius in arcsec (default {DEFAULT_RADIUS_ARCSEC:g}: total flux)')
    ap.add_argument('--qa', help='QA plot path (default: output with .png)')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')

    out = args.output or default_output(args.rss)
    sens, stds = build_dar_sensfunc(args.rss, radius_arcsec=args.radius)
    sens.save(out)
    qa = args.qa or os.path.splitext(out)[0] + '.png'
    qa_plot(sens, stds, qa)
    for s in stds:
        fills = ', '.join(f'{c} {100 * ts.filled_frac:.2f}%' for c, ts in s.spectra.items())
        print(f'{os.path.basename(s.path)}: exptime {s.exptime:g}s airmass {s.airmass} '
              f'DAR shift {s.dar_shift:.2f}" filled {fills}')
    print(f'wrote {out}\nwrote {qa}')
    return out


if __name__ == '__main__':
    main()
