"""
Display LLAMAS RSS files in DS9 with benchside overlays, for diagnosing sky and fibre systematics.

The requested extension (SKYSUB, COUNTS, SKY, SKYRESID, ...) is loaded into DS9's current frame
over XPA (further extensions or files each get a new frame), with these regions drawn on it:

* a horizontal line at every benchside boundary, with a short label in the left margin giving
  the benchside, its number of sky fibres and its along-slit slope (the change in per-fibre
  median from the first fibre to the last, from a linear fit);
* green bars just left of the image marking runs of sky fibres (SKYMASK);
* red bars just right of the image marking dead fibres (no finite, non-zero samples);
* a title line above the image (file, extension, channel, exposure time).

The same per-benchside numbers are printed to the terminal. All regions carry the group tag
``rssdiag``, so a refresh replaces them without touching regions you drew yourself.

RSS layout (rows bottom to top in DS9): 1A, 1B, 2A, 2B, 3A, 3B, 4A, 4B; within a benchside
FIBER_ID, and detector y, increase upward. Bench 1 is the outer ring of the field, bench 4 the
core; side A is +x, side B is -x.

Usage
-----
Start DS9 first (the XPA client tools xpaset/xpaget must be installed; see CubeViewer docs)::

    python -m llamas_pyjamas.Utils.rssDS9 LLAMAS_..._RSS_green.fits
    python -m llamas_pyjamas.Utils.rssDS9 LLAMAS_..._RSS_green.fits --ext SKYSUB COUNTS SKY
    python -m llamas_pyjamas.Utils.rssDS9 ..._RSS_blue.fits ..._RSS_green.fits ..._RSS_red.fits
    python -m llamas_pyjamas.Utils.rssDS9 RSS.fits --regions-only    # print regions, no DS9

Nothing is written to disk; images are piped to DS9 from memory.
"""

import argparse
import os
import sys
import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from astropy.io import fits

REGION_TAG = 'rssdiag'
DEFAULT_EXTS = ('SKYSUB',)
# Fraction of detector columns trimmed from each end before taking medians; the ends carry
# the dichroic roll-off and partial wavelength coverage.
EDGE_TRIM = 0.10
SKY_BAR_X = (-14.0, -4.0)   # image-x span of the sky-fibre bars (left of column 1)
DEAD_BAR_OFFSET = (4.0, 14.0)  # offset beyond the last column for dead-fibre bars
LABEL_X = -170.0            # image-x anchor of benchside labels (left margin)
LABEL_COLOR = 'magenta'     # legible on both light and dark colour maps


@dataclass
class BenchsideStats:
    name: str
    row_lo: int      # first row (0-based)
    row_hi: int      # last row (0-based, inclusive)
    nfib: int
    nsky: int
    ndead: int
    median: float    # median of per-fibre medians
    slope: float     # linear-fit change from first to last fibre
    fid_lo: int
    fid_hi: int


def benchside_runs(benchside: Sequence[str]) -> List[tuple]:
    """Return ``(name, first_row, last_row)`` for each contiguous run of equal benchside labels."""
    runs = []
    start = 0
    for i in range(1, len(benchside) + 1):
        if i == len(benchside) or benchside[i] != benchside[start]:
            runs.append((benchside[start], start, i - 1))
            start = i
    return runs


def bool_runs(flags: np.ndarray) -> List[tuple]:
    """Return ``(first, last)`` index pairs (inclusive) for each run of True in `flags`."""
    flags = np.asarray(flags, bool)
    if not flags.any():
        return []
    edges = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    stops = np.where(edges == -1)[0] - 1
    return list(zip(starts.tolist(), stops.tolist()))


def fibre_medians(data: np.ndarray) -> np.ndarray:
    """Per-fibre median over the central columns, ignoring non-finite samples."""
    ncol = data.shape[1]
    cols = slice(int(EDGE_TRIM * ncol), int((1 - EDGE_TRIM) * ncol))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN (dead) fibres
        return np.nanmedian(np.asarray(data, float)[:, cols], axis=1)


def dead_fibres(counts: np.ndarray) -> np.ndarray:
    """True for fibres with no finite, non-zero sample."""
    c = np.asarray(counts, float)
    return ~np.any(np.isfinite(c) & (c != 0), axis=1)


def benchside_stats(data: np.ndarray, benchside: Sequence[str], fiber_id: np.ndarray,
                    skymask: Optional[np.ndarray], dead: np.ndarray) -> List[BenchsideStats]:
    """Per-benchside fibre counts, median level and along-slit slope of `data`."""
    med = fibre_medians(data)
    out = []
    for name, lo, hi in benchside_runs(benchside):
        rows = np.arange(lo, hi + 1)
        y = med[rows]
        ok = np.isfinite(y) & ~dead[rows]
        if ok.sum() > 5:
            x = np.linspace(0.0, 1.0, rows.size)
            slope = float(np.polyfit(x[ok], y[ok], 1)[0])
            level = float(np.median(y[ok]))
        else:
            slope = level = float('nan')
        nsky = int(skymask[rows].sum()) if skymask is not None else -1
        out.append(BenchsideStats(name, lo, hi, rows.size, nsky, int(dead[rows].sum()), level,
                                  slope, int(fiber_id[lo]), int(fiber_id[hi])))
    return out


def build_regions(stats: List[BenchsideStats], ncol: int, skymask: Optional[np.ndarray],
                  dead: np.ndarray, title: str) -> str:
    """DS9 region text (image coordinates) for the benchside overlay.

    DS9 image coordinates put the centre of 0-based row ``r`` at ``y = r + 1``, so the boundary
    between rows ``r-1`` and ``r`` lies at ``y = r + 0.5``.
    """
    tag = f'tag={{{REGION_TAG}}}'
    lines = ['# Region file format: DS9 version 4.1',
             f'global color={LABEL_COLOR} font="helvetica 9 normal" select=0 edit=0 move=0 '
             'delete=1 highlite=0',
             'image']
    xr = ncol + 0.5
    for i, s in enumerate(stats):
        if i > 0:
            y = s.row_lo + 0.5
            lines.append(f'line(0.5,{y},{xr},{y}) # line=0 0 color={LABEL_COLOR} width=1 {tag}')
        ymid = 0.5 * (s.row_lo + s.row_hi) + 1
        sky = f'sky {s.nsky}' if s.nsky >= 0 else 'sky ?'
        dead_txt = f' dead {s.ndead}' if s.ndead else ''
        # Short label in the left margin so it never covers data (DS9 centres text on its
        # anchor); the full numbers are printed to the terminal.
        label = f'{s.name} {sky}{dead_txt} slope {s.slope:+.1f}'
        lines.append(f'text({LABEL_X:.1f},{ymid:.1f}) # text={{{label}}} {tag}')
    if skymask is not None:
        for a, b in bool_runs(skymask):
            lines.append(f'line({SKY_BAR_X[0]},{a + 0.6},{SKY_BAR_X[0]},{b + 1.4}) # line=0 0 '
                         f'color=green width=3 {tag}')
    for a, b in bool_runs(dead):
        x = ncol + DEAD_BAR_OFFSET[1]
        lines.append(f'line({x},{a + 0.5},{x},{b + 1.5}) # line=0 0 color=red width=4 {tag}')
    top = stats[-1].row_hi + 1 if stats else 0
    lines.append(f'text({0.5 * ncol:.1f},{top + 25:.1f}) # text={{{title}}} {tag}')
    lines.append(f'text({SKY_BAR_X[0]:.1f},{top + 10:.1f}) # text={{sky}} color=green {tag}')
    lines.append(f'text({ncol + DEAD_BAR_OFFSET[1]:.1f},{top + 10:.1f}) # text={{dead}} '
                 f'color=red {tag}')
    return '\n'.join(lines) + '\n'


@dataclass
class RSSFrame:
    path: str
    ext: str
    data: np.ndarray
    header: fits.Header
    stats: List[BenchsideStats]
    regions: str


def load_rss(path: str, ext: str) -> RSSFrame:
    """Read one extension of an RSS file and compute its overlay."""
    with fits.open(path) as h:
        names = [e.name for e in h]
        if ext not in names:
            raise KeyError(f'{os.path.basename(path)} has no {ext} extension (has {names})')
        data = np.asarray(h[ext].data, float)
        primary = h[0].header.copy()
        fm = h['FIBERMAP'].data
        benchside = [str(b).strip() for b in fm['BENCHSIDE']]
        fiber_id = np.asarray(fm['FIBER_ID'])
        skymask = np.asarray(h['SKYMASK'].data).astype(bool) if 'SKYMASK' in names else None
        counts = np.asarray(h['COUNTS'].data, float) if 'COUNTS' in names else data
    dead = dead_fibres(counts)
    stats = benchside_stats(data, benchside, fiber_id, skymask, dead)
    channel = primary.get('CHANNEL', '')
    exptime = primary.get('EXPTIME', primary.get('REXPTIME', ''))
    title = f'{os.path.basename(path)}  [{ext}]  {channel}  {exptime}s'
    regions = build_regions(stats, data.shape[1], skymask, dead, title)
    return RSSFrame(path, ext, data, primary, stats, regions)


def format_stats(frame: RSSFrame) -> str:
    rows = [f'{os.path.basename(frame.path)}  [{frame.ext}]',
            f'  {"bs":3}{"rows":>12}{"fibres":>8}{"sky":>6}{"dead":>6}{"median":>10}{"slope":>9}']
    for s in frame.stats:
        rows.append(f'  {s.name:3}{s.row_lo:>6}-{s.row_hi:<5}{s.nfib:>8}{s.nsky:>6}{s.ndead:>6}'
                    f'{s.median:>10.2f}{s.slope:>+9.2f}')
    return '\n'.join(rows)


def display(frames: List[RSSFrame], target: str = 'ds9', scale: str = 'zscale',
            new_frame: bool = False) -> None:
    """Send each frame and its regions to DS9.

    The first image replaces the one in DS9's current frame (or goes into a new frame with
    `new_frame`); any further images each get a new frame.
    """
    from llamas_pyjamas.CubeViewer.cubeViewDS9 import DS9, DS9Error

    ds9 = DS9(target)
    if not ds9.is_alive():
        raise DS9Error(f'No DS9 is answering on XPA target {target!r}. Start DS9 and retry.')
    # After 'delete all frames' DS9 has no frame, and a load would silently do nothing.
    has_frame = bool(ds9.get('frame active').split())
    for i, f in enumerate(frames):
        if i > 0 or new_frame or not has_frame:
            ds9.set('frame new')
        hdu = fits.PrimaryHDU(data=f.data.astype(np.float32), header=None)
        for key in ('OBJECT', 'CHANNEL', 'EXPTIME', 'DATE-OBS'):
            if key in f.header:
                hdu.header[key] = f.header[key]
        hdu.header['RSSFILE'] = os.path.basename(f.path)[:68]
        hdu.header['RSSEXT'] = f.ext
        ds9.set_fits(fits.HDUList([hdu]), preserve=False)
        ds9.set(f'scale {scale}')
        ds9.delete_region_group(REGION_TAG)
        ds9.set_regions(f.regions)
    if len(frames) > 1:
        try:
            ds9.set('lock frame image')
        except DS9Error:
            pass
    try:
        ds9.set('zoom to fit')
    except DS9Error:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description='Display LLAMAS RSS files in DS9 with benchside overlays.')
    p.add_argument('rss', nargs='+', help='RSS FITS file(s)')
    p.add_argument('--ext', nargs='+', default=list(DEFAULT_EXTS),
                   help='extension(s) to show (default SKYSUB); a second and later image each '
                        'get their own DS9 frame')
    p.add_argument('--target', default='ds9', help='XPA target (default ds9)')
    p.add_argument('--scale', default='zscale', help='DS9 scale mode (default zscale)')
    p.add_argument('--new-frame', action='store_true',
                   help='load the first image into a new DS9 frame instead of the current one')
    p.add_argument('--regions-only', action='store_true',
                   help='print the region text and statistics; do not contact DS9')
    args = p.parse_args(argv)

    frames = [load_rss(path, ext.upper()) for path in args.rss for ext in args.ext]
    for f in frames:
        print(format_stats(f))
    if args.regions_only:
        for f in frames:
            print(f'\n# --- regions for {os.path.basename(f.path)} [{f.ext}] ---')
            print(f.regions, end='')
        return 0
    from llamas_pyjamas.CubeViewer.cubeViewDS9 import DS9Error
    try:
        display(frames, target=args.target, scale=args.scale, new_frame=args.new_frame)
    except DS9Error as exc:
        print(f'\nDS9 error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
