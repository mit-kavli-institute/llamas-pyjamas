"""
CLI: co-add a field's dithers into an image.

Discovers a field's registered RSS files (or takes them explicitly), builds the super-RSS, and
writes a DS9-ready co-add image (or, with --cube, a cube) with its depth maps.

Each exposure is combined from its FINAL processing stage (``_FF_SKYSUB`` > ``_FF`` > base, or
the consolidated file) whichever of its files is named, unless ``--stage`` picks one. The inputs
must be flux-calibrated (FLAM; ``--plane skysub`` for the instrumental plane) and registered on
that stage: an exposure whose registration or FLAM sits on another stage is refused -- bring it
across with ``python -m llamas_pyjamas.Postprocessing.promote_final_rss``.

Examples
--------
Broadband green co-add of a field, auto-discovered in a reduction directory::

    python -m llamas_pyjamas.Combine.combineField --dir /path/reduced/extractions \\
        --object MYFIELD --channels green -o myfield_green.fits --png

A narrowband window across all channels, surface brightness, from explicit files::

    python -m llamas_pyjamas.Combine.combineField a_RSS_green.fits b_RSS_green.fits \\
        --band 6560 6620 -o field_nb.fits

Open the result in DS9 (SCI is the primary; VAR/SNR/COVERAGE/NEXP are extensions).
"""

import argparse
import logging
import os
import sys
from typing import List, Optional

import numpy as np
from astropy.io import fits

from llamas_pyjamas.Combine.superRSS import build_super_rss, combined_dir, CHANNELS, CROSSOVER_A
from llamas_pyjamas.Combine.coadd import (combine_image, WHITELIGHT_BLUE_MIN_A, whitelight_floor,
                                          COVERAGE_FRAC_MIN, low_coverage_mask,
                                          DEFAULT_KERNEL_FWHM, default_kernel_fwhm)

logger = logging.getLogger(__name__)


def discover_field(directory: str, obj: str) -> List[str]:
    """One RSS path per exposure in ``directory`` whose OBJECT header starts with ``obj``.

    Every stage and channel of an exposure (long per-stage names, a consolidated name) counts as
    the same exposure; which stage is combined is decided by ``build_super_rss(stage=...)``, not
    here. A green file is returned when there is one."""
    from llamas_pyjamas.File.llamasRSS import RSS_STAGE_RE, exposure_key
    by_exposure = {}
    for name in sorted(os.listdir(directory)):
        m = RSS_STAGE_RE.match(name)
        if m is None or not os.path.isfile(os.path.join(directory, name)):
            continue
        cur = by_exposure.get(exposure_key(name))
        if cur is None or (m.group(2) == 'green' and RSS_STAGE_RE.match(cur).group(2) != 'green'):
            by_exposure[exposure_key(name)] = name
    hits = []
    for key in sorted(by_exposure):
        f = os.path.join(directory, by_exposure[key])
        try:
            name = str(fits.getheader(f, 0).get('OBJECT', ''))
        except Exception:                              # noqa: BLE001
            continue
        if name.startswith(obj):
            hits.append(f)
    return hits


def _band(super_rss, args) -> tuple:
    """Resolve the white-light window: explicit --band, else the full range of the chosen channels
    floored at the blue white-light limit. An explicit --band below the floor is respected but warned
    (data is never discarded from the cube; this is only the collapse window)."""
    if args.band is not None:
        lo, hi = float(args.band[0]), float(args.band[1])
        if lo < WHITELIGHT_BLUE_MIN_A and hi > WHITELIGHT_BLUE_MIN_A:
            logger.warning("--band %.0f-%.0f includes wavelengths below %.0f A (low-sensitivity blue "
                           "edge; flux cal diverges there). Proceeding as requested.",
                           lo, hi, WHITELIGHT_BLUE_MIN_A)
        return lo, hi
    lo, hi = np.inf, -np.inf
    for c in (args.channels or list(super_rss.channels)):
        st = super_rss.channels.get(c)
        if st is None:
            continue
        w = st.wave[np.isfinite(st.wave)]
        if w.size:
            lo, hi = min(lo, float(w.min())), max(hi, float(w.max()))
    lo2, below = whitelight_floor(lo, hi)
    if below:
        logger.info("white-light window floored to >= %.0f A (blue edge below that is kept in the "
                    "cube but excluded from the default white light).", WHITELIGHT_BLUE_MIN_A)
    return lo2, hi


def _dar_tracks(paths, args):
    """{exposure_id: DAR track} for --dar, or None when there is no source to measure it on.

    The tracks are fit across every channel of each exposure, whatever --channels asks for,
    with the excluded and the down-weighted cameras left out and the crossover trimmed. The
    sources are --scale-source, else the two brightest in green."""
    from llamas_pyjamas.Combine.dar import measure_tracks
    from llamas_pyjamas.Combine.transparency import find_reference_sources
    out = (args.exclude_camera or []) + (args.downweight_camera or [])
    sr = build_super_rss(paths, plane=args.plane, channels=None,
                         reject_bad_fibres=not args.keep_bad_fibres, stage=args.stage,
                         allow_mixed_stage=args.allow_mixed_stage,
                         allow_header_mismatch=args.allow_header_mismatch,
                         allow_unregistered=args.allow_unregistered,
                         exclude_cameras=out or None)
    if not args.keep_crossover:
        sr.trim_crossover()
    if args.scale_source:
        sources = [(r, d) for r, d in args.scale_source]
    else:
        sources = find_reference_sources(sr, n=2, channels=['green'] if 'green' in sr.channels
                                         else None)
    if not sources:
        logger.warning('--dar: no reference source to measure the refraction on; products are '
                       'NOT corrected')
        return None
    tracks = measure_tracks(sr, sources)
    if not any(t is not None for t in tracks.values()):
        logger.warning('--dar: the refraction could not be measured in any exposure; products '
                       'are NOT corrected')
        return None
    return tracks


def _write_png(img, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from astropy.visualization import ZScaleInterval
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    snr = img.snr()
    for a, (arr, ttl, zscale) in zip(ax, [(img.data, 'co-add', True),
                                          (img.nexp, 'depth: N exposures', False),
                                          (snr, 'S/N', True)]):
        d = arr.astype(float)
        fin = np.isfinite(d)
        if zscale and fin.any():
            vmin, vmax = ZScaleInterval().get_limits(d[fin])
        else:
            vmin, vmax = 0, (np.nanmax(d) if fin.any() else 1)
        im = a.imshow(d, origin='lower', cmap='viridis', vmin=vmin, vmax=vmax)
        a.set_title(f"{img.meta.get('FIELD', '')} {ttl}")
        plt.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    return path


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description='Co-add a field\'s dithers into a DS9 image.')
    p.add_argument('rss', nargs='*', help='RSS files (any channel, any stage; each exposure is '
                                          'combined from its --stage file). Or use --dir/--object '
                                          'to discover.')
    p.add_argument('--dir', help='reduction directory to search for --object')
    p.add_argument('--object', help='OBJECT prefix to select a field (e.g. J2151)')
    p.add_argument('--band', nargs=2, type=float, metavar=('LO', 'HI'),
                   help='white-light window (A); default = full range of the chosen channels, floored '
                        'at %d A (the low-sensitivity blue edge is kept in the cube but excluded from '
                        'the default white light; pass an explicit --band below it to override)'
                        % int(WHITELIGHT_BLUE_MIN_A))
    p.add_argument('--channels', nargs='+', choices=CHANNELS, help='channels (default: all)')
    p.add_argument('--units', choices=('sb', 'flux'), default='sb')
    p.add_argument('--weight', choices=('ivar', 'uniform', 'exptime'), default='ivar')
    p.add_argument('--kernel', choices=('gaussian', 'tophat'), default='gaussian')
    p.add_argument('--fwhm', type=float, default=None,
                   help='kernel FWHM in arcsec (default per channel: %s; the widest of the '
                        'channels combined)' % ', '.join(f'{c} {v:g}' for c, v in
                                                         DEFAULT_KERNEL_FWHM.items()))
    p.add_argument('--pixscale', type=float, default=0.5, help='output pixel scale, arcsec')
    p.add_argument('--min-coverage', type=int, default=1, dest='min_coverage')
    p.add_argument('--min-coverage-frac', type=float, default=COVERAGE_FRAC_MIN, dest='min_coverage_frac',
                   help='exclude image spaxels shallower than this fraction of peak NEXP (noisy/biased at '
                        'partial-coverage boundaries; default %(default)s = full field; 0.7 = deep core). The cube (--cube) '
                        'always keeps every spaxel; this only masks the 2-D image.')
    p.add_argument('--cube', action='store_true',
                   help='build an (RA,DEC,wave) cube (single channel) instead of a 2-D image')
    p.add_argument('--dwave', type=float, help='cube wavelength step (A); default native median')
    p.add_argument('--plane', choices=('auto', 'flam', 'skysub'), default='auto',
                   help='data plane: auto/flam = flux-calibrated FLAM, required in every exposure '
                        '(no silent fallback); skysub = the instrumental sky-subtracted plane')
    p.add_argument('--stage', choices=('auto', 'base', 'ff', 'ff_skysub'), default='auto',
                   help='which processing stage of each exposure to combine (default: the most '
                        'corrected one on disk); recorded as RSSSTAGE in the output header')
    p.add_argument('--sky-penalty', type=float, default=0.0, metavar='ALPHA',
                   help='inflate the variance where the residual-sky estimate (SKYRESID, ff_skysub '
                        'stage only) exceeds the formal error: var *= 1 + (ALPHA*SKYRESID/ERROR)^2, '
                        'so sky-line residuals are down-weighted in the co-add. 0 (default) = off; '
                        'needs tuning. Recorded as SKYPEN.')
    p.add_argument('--allow-mixed-stage', action='store_true',
                   help='combine exposures/channels at different RSS stages (flat-fielded and '
                        'not); recorded as OVR_MIX in the output header')
    p.add_argument('--allow-header-mismatch', action='store_true',
                   help="use files whose primary header differs from their exposure's other "
                        'stages; recorded as OVR_HDR in the output header')
    p.add_argument('--allow-unregistered', action='store_true',
                   help='combine exposures that have no registered astrometry (fibres at the '
                        'rough header positions, so the exposures will not line up); not '
                        'with --dar; recorded as OVR_UREG in the output header')
    p.add_argument('--keep-bad-fibres', action='store_true',
                   help='do NOT mask strongly-negative (broken) fibres as no-data')
    p.add_argument('--exclude-camera', action='append', default=[], metavar='CHANNEL:BENCHSIDE',
                   dest='exclude_camera',
                   help='leave a whole camera out (no-data), e.g. green:2B (ADC bit leak) for '
                        'narrowband work; repeatable; recorded as EXCLCAM in the output header')
    p.add_argument('--downweight-camera', action='append', default=[], metavar='CHANNEL:BENCHSIDE',
                   dest='downweight_camera',
                   help='keep a poor camera but multiply its variance by 1e4, so it only fills '
                        'the pixels no other camera covers, e.g. green:2B for a broadband '
                        'image; repeatable; recorded as DWGTCAM in the output header')
    p.add_argument('--keep-crossover', action='store_true',
                   help='do NOT mask green redward and red blueward of the dichroic crossover '
                        '(%d A), where a channel carries little light' % int(CROSSOVER_A))
    p.add_argument('--no-reject', action='store_true',
                   help='do NOT reject single-exposure outliers (missed cosmic rays) across the '
                        'exposures; the rejection needs at least four exposures')
    p.add_argument('--wave-weight', action='store_true',
                   help='weight the image along wavelength by the inverse of the typical '
                        'variance at each wavelength (down-weights sky lines); the effective '
                        'wavelength is recorded as LAMEFF. Images only.')
    p.add_argument('--dar', action='store_true',
                   help='correct differential atmospheric refraction: the walk of the sources '
                        'with wavelength is measured in every exposure from the reference '
                        'source(s) across all channels and each fibre is moved back by it '
                        '(for data taken without a working ADC); recorded as DARCORR')
    p.add_argument('--scale-transparency', action='store_true',
                   help='scale exposures to the clearest one via the in-field point source(s)')
    p.add_argument('--scale-radius', type=float, default=3.0,
                   help='reference aperture radius for transparency, arcsec')
    p.add_argument('--scale-sources', type=int, default=1,
                   help='number of reference sources to auto-find for transparency')
    p.add_argument('--scale-source', nargs=2, type=float, action='append', metavar=('RA', 'DEC'),
                   help='explicit reference source RA DEC (deg); repeatable, overrides auto-find')
    p.add_argument('-o', '--out', help='output FITS (default: <field>_coadd.fits)')
    p.add_argument('--png', action='store_true', help='also write a quick preview PNG')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')

    paths = list(args.rss)
    if args.dir and args.object:
        paths += discover_field(args.dir, args.object)
    if not paths:
        p.error('give RSS files, or --dir and --object')
    logger.info('combining %d exposure file(s)', len(paths))

    from llamas_pyjamas.File.llamasRSS import RSSStageError
    from llamas_pyjamas.Combine.superRSS import MissingFluxCalibrationError
    from llamas_pyjamas.Combine.transparency import TransparencyError
    tracks = None
    try:
        if args.dar:
            tracks = _dar_tracks(paths, args)
        sr = build_super_rss(paths, plane=args.plane, channels=args.channels,
                             reject_bad_fibres=not args.keep_bad_fibres, stage=args.stage,
                             sky_penalty=args.sky_penalty,
                             allow_mixed_stage=args.allow_mixed_stage,
                             allow_header_mismatch=args.allow_header_mismatch,
                             allow_unregistered=args.allow_unregistered,
                             exclude_cameras=args.exclude_camera or None)
        logger.info(sr.summary())
        if not args.keep_crossover:
            sr.trim_crossover()

        if args.scale_transparency:
            from llamas_pyjamas.Combine.transparency import transparency_scales
            sources = None
            if args.scale_source:
                from astropy.coordinates import SkyCoord
                import astropy.units as u
                sources = [SkyCoord(r * u.deg, d * u.deg) for r, d in args.scale_source]
            scales = transparency_scales(sr, sources=sources, n_sources=args.scale_sources,
                                         radius_arcsec=args.scale_radius, channels=args.channels,
                                         reference='max')
            sr.apply_scales(scales)
            logger.info('after transparency scaling: %s', sr.summary())
        if args.downweight_camera:
            sr.downweight_cameras(args.downweight_camera)
        if not args.no_reject:
            sr.reject_outliers()
    except (RSSStageError, MissingFluxCalibrationError, TransparencyError, FileNotFoundError,
            ValueError) as exc:
        logger.error('%s: %s', type(exc).__name__, exc)
        print(f'combineField: not combined -- {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2

    if args.cube:
        from llamas_pyjamas.Combine.cube import combine_cube
        chan = args.channels[0] if args.channels else 'green'
        fwhm = args.fwhm if args.fwhm is not None else default_kernel_fwhm([chan])
        kw = dict(dwave=args.dwave, units=args.units, weighting=args.weight, kernel=args.kernel,
                  kernel_fwhm=fwhm, pixscale=args.pixscale, min_coverage=args.min_coverage)
        if tracks:
            from llamas_pyjamas.Combine.dar import dar_cube
            cube = dar_cube(sr, chan, tracks, **kw)
        else:
            cube = combine_cube(sr, chan, **kw)
        out = args.out or os.path.join(combined_dir(paths, create=True),
                                       f'{sr.field or "field"}_cube_{chan}.fits')
        cube.write(out)
        logger.info('wrote %s  (%dx%dx%d, %.1f-%.1f A, max depth %d/%d)', out, cube.data.shape[2],
                    cube.data.shape[1], cube.data.shape[0], cube.wave[0], cube.wave[-1],
                    int(cube.nexp.max()), cube.meta['NEXPTOT'])
        print(f'cube: {out}')
        return 0

    lo, hi = _band(sr, args)
    logger.info('window %.1f-%.1f A, channels=%s, units=%s, weight=%s',
                lo, hi, args.channels or 'all', args.units, args.weight)

    fwhm = args.fwhm if args.fwhm is not None else default_kernel_fwhm(
        args.channels or list(sr.channels))
    img = combine_image(sr, lo, hi, channels=args.channels, units=args.units,
                        weighting=args.weight, kernel=args.kernel, kernel_fwhm=fwhm,
                        pixscale=args.pixscale, min_coverage=args.min_coverage,
                        wave_weight=args.wave_weight, dar_tracks=tracks)
    if args.wave_weight:
        logger.info('weighted along wavelength: effective wavelength %.0f A, effective width '
                    '%.0f A', img.meta['LAMEFF'], img.meta['WIDEFF'])

    # default-exclude biased partial-coverage spaxels from the IMAGE (coverage maps kept for reversal)
    excl = low_coverage_mask(img.nexp, args.min_coverage_frac)
    n_excl = int((excl & np.isfinite(img.data)).sum())
    if n_excl:
        img.data[excl] = np.nan
        img.meta['COVFRAC'] = float(args.min_coverage_frac)
        logger.info('excluded %d partial-coverage spaxels (NEXP < %.2f x peak) from the image; the '
                    'coverage/NEXP maps are kept.', n_excl, args.min_coverage_frac)

    out = args.out or os.path.join(combined_dir(paths, create=True),
                                   f'{sr.field or "field"}_coadd.fits')
    img.write(out)
    cov = img.coverage
    logger.info('wrote %s  (%dx%d, max depth %d/%d exposures, max coverage %d fibres)',
                out, img.data.shape[1], img.data.shape[0], int(img.nexp.max()),
                img.meta['NEXPTOT'], int(cov.max()))
    print(f'co-add: {out}')
    if args.png:
        png = os.path.splitext(out)[0] + '.png'
        _write_png(img, png)
        print(f'preview: {png}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
