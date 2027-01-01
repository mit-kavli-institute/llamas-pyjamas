"""
llamas_pyjamas.Narrowband.nbLya
===============================
Narrowband (pseudo-filter) Ly-alpha imaging with quasar PSF subtraction.

Given a flux-calibrated LLAMAS cube and the quasar positions/redshift, build a narrowband SB image
straddling Ly-alpha, model each quasar as a point source whose continuum under the band is measured
JUST OUTSIDE the band and interpolated across it, subtract them, and leave the diffuse Ly-alpha.

Method (matches the design agreed with RS):
  * One common band for the pair (mean z) so structure spanning the QSOs' velocity interval survives.
  * Continuum estimate: fit each QSO's PSF AMPLITUDE in blueward + redward continuum windows just
    outside the band, then interpolate the amplitude across the band (linear in wavelength -- a first
    proxy for the quasar spectrum; swap in a power-law/template later). The PSF itself is the QSO's
    own off-line profile, chromatically interpolated to the line (see :mod:`psf`).
  * Subtract sum_i amp_i * PSF and mask a core radius (~PSF FWHM) where the QSO's own broad Ly-alpha
    is irreducible.

Caveat (documented, not silently handled): the BLUEWARD continuum window sits in the Ly-alpha forest
(absorbed), so a linear blue<->red interpolation slightly UNDER-estimates the continuum and leaves a
small positive residual. Pass explicit ``cont_windows`` (e.g. redward-only) to control this.
"""
import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits

from llamas_pyjamas.Narrowband import psf as P

logger = logging.getLogger(__name__)

C_KMS = 299792.458
LYA_REST = 1215.67          # Angstrom, Ly-alpha rest wavelength


def nb_window(z: float, dv_kms: float = 1000.0, voff_kms: float = 0.0,
              lam_rest: float = LYA_REST):
    """Narrowband window around Ly-alpha at redshift ``z``: returns ``(lo, hi, lam_center)`` Angstrom.

    ``voff_kms`` offsets the band CENTRE from the line (default 0 = on Ly-alpha). Set e.g. +2500 to
    place the band in the pure continuum redward of the line — an off-line control to test that the
    PSF subtraction leaves a clean point source where no diffuse Ly-alpha exists."""
    lam_line = lam_rest * (1.0 + z)
    lam = lam_line * (1.0 + voff_kms / C_KMS)
    half = lam * dv_kms / C_KMS
    return lam - half, lam + half, lam


def bracket_windows(band, lam_center, gap_kms: float = 1000.0, width_kms: float = 3000.0):
    """Continuum windows just OUTSIDE ``band`` on each side (blue, red), sized in velocity."""
    lo, hi = band
    gap = lam_center * gap_kms / C_KMS
    width = lam_center * width_kms / C_KMS
    return (lo - gap - width, lo - gap), (hi + gap, hi + gap + width)


def subtract_qso_layers(data, wave, band, psf, centers, var=None):
    """Per-wavelength PSF subtraction of point sources across ``band``.

    At EACH cube slice in the band, fit the point-source amplitude(s) at ``centers`` with the fixed
    spatial ``psf`` (from off-line continuum) and subtract. The fitted amplitude captures the QSO's
    point-source spectrum layer by layer — its continuum AND its BROAD Ly-alpha, both compact — so
    both are removed. The diffuse Ly-alpha (spectrally narrow, spatially extended) cannot be matched
    by a point-source PSF and remains in the residual. This is the "model the broad Ly-alpha from the
    quasar's central pixels using the off-line spatial PSF" step.

    Returns ``(idx, resid, amp_lambda, model)`` — the band slice indices, the residual cube
    ``(nlam, ny, nx)``, the fitted amplitude per slice per source ``(nlam, nsrc)``, and the
    subtracted point-source model cube ``(nlam, ny, nx)``.
    """
    idx = np.where((wave >= band[0]) & (wave <= band[1]))[0]
    ny, nx = data.shape[1:]
    resid = np.full((idx.size, ny, nx), np.nan)
    model = np.zeros((idx.size, ny, nx))
    amp = np.full((idx.size, len(centers)), np.nan)
    for k, i in enumerate(idx):
        img = data[i]
        v = var[i] if var is not None else None
        if not np.any(np.isfinite(img)):
            continue
        a, m, r = P.fit_point_sources(img, psf, centers, var=v)
        amp[k] = a
        model[k] = m
        resid[k] = r
    return idx, resid, amp, model


def _fwhm_px(psf: P.PSFModel) -> float:
    """Rough PSF FWHM in pixels from the half-maximum area of the normalised stamp."""
    g = psf.grid
    pk = float(np.nanmax(g))
    if pk <= 0:
        return 3.0
    area = float(np.sum(g >= 0.5 * pk))
    return max(2.0, 2.0 * np.sqrt(area / np.pi))


def run(cube_path: str, z, radec: Sequence[Tuple[float, float]], *,
        dv_kms: float = 1000.0, voff_kms: float = 0.0, cont_windows=None, r_stamp: float = 12.0,
        recentroid_r: float = 3.0, psf_model: str = 'emoffat', moffat_r_fit: float = 10.0,
        core_mask_px: Optional[float] = None, out_path: Optional[str] = None):
    """Build the PSF-subtracted narrowband Ly-alpha map for a field.

    cube_path : flux-calibrated cube (the channel that contains Ly-alpha at ``z``).
    z         : a single redshift, or a list (pair) -> the MEAN is used (one common band).
    radec     : list of ``(ra_deg, dec_deg)`` quasar positions (any number).
    dv_kms    : band half-width in km/s (default ±1000).
    cont_windows : optional ``((blo, bhi), (rlo, rhi))`` continuum windows; default brackets the band.
    core_mask_px : core-mask radius (px); default ~PSF FWHM.
    out_path  : if given, write a multi-extension FITS (NB, QSO_MODEL, LYA, VAR, MASK).

    Returns a dict with the band, centers, per-QSO amplitudes, and the NB / model / Ly-alpha / mask
    / variance images.
    """
    data, wave, var, wcs2d = P.load_cube(cube_path)
    zc = float(np.mean(z)) if np.iterable(z) else float(z)
    lo, hi, lam = nb_window(zc, dv_kms, voff_kms)
    if lam < wave[0] or lam > wave[-1]:
        raise ValueError(f'Ly-alpha at z={zc:.4f} ({lam:.1f} A) is outside this cube '
                         f'({wave[0]:.0f}-{wave[-1]:.0f} A) — wrong channel?')
    blue, red = cont_windows if cont_windows is not None else bracket_windows((lo, hi), lam)
    # RA/DEC -> pixel is only a GUESS: the absolute WCS zero-point can be off by ~1 px (seen as a
    # positive/negative dipole in the PSF residual). Re-centroid each QSO on the off-line continuum
    # image and use the data peak everywhere (PSF build + per-layer fit); ``recentroid_r=0`` trusts
    # the WCS instead.
    guesses = [P.radec_to_xy(wcs2d, ra, dec) for ra, dec in radec]
    logger.info('NB %.1f-%.1f A (z=%.4f lam=%.1f dv=%.0f voff=%.0f); cont blue=%s red=%s; %d QSO(s); psf=%s',
                lo, hi, zc, lam, dv_kms, voff_kms, blue, red, len(guesses), psf_model)
    cimg, vcimg = P.continuum_image(data, wave, [blue, red], var=var)

    if psf_model in ('moffat', 'emoffat', 'hybrid'):
        # Fit a Moffat to EACH QSO independently on the off-line continuum: smooth core/shoulder/wings
        # (no per-pixel noise, fixes the shape bias) and the centroid is a free parameter (fixes the
        # mis-placed position). 'emoffat' = ELLIPTICAL Moffat (default): the J1613 PSF is elliptical, so
        # a circular fit leaves a left/right dipole in the residual. 'hybrid' splices the Moffat CORE to
        # the QSO's EMPIRICAL shoulder+wings. Each QSO gets its own shape + centre.
        centers, psfs = [], []
        for gx, gy in guesses:
            if psf_model == 'hybrid':
                pars, pm = P.hybrid_psf(cimg, gx, gy, r_stamp=r_stamp, r_fit=moffat_r_fit, var=vcimg)
            else:
                pars, pm = P.fit_moffat(cimg, gx, gy, r_fit=moffat_r_fit, var=vcimg, r_stamp=r_stamp,
                                        elliptical=(psf_model == 'emoffat'))
            centers.append((pars['x0'], pars['y0']))
            psfs.append(pm)
            if psf_model == 'emoffat':
                logger.info('QSO emoffat: guess (%.2f,%.2f) -> fit (%.2f,%.2f) shift %.2f px; '
                            'FWHM %.2f x %.2f px (e=%.2f, PA=%.0f deg) beta=%.2f', gx, gy, pars['x0'],
                            pars['y0'], float(np.hypot(pars['x0'] - gx, pars['y0'] - gy)),
                            pars['fwhm_x'], pars['fwhm_y'], pars['ellipticity'],
                            np.degrees(pars['theta']), pars['beta'])
            else:
                logger.info('QSO %s: guess (%.2f,%.2f) -> fit (%.2f,%.2f) shift %.2f px; '
                            'alpha=%.2f beta=%.2f FWHM=%.2f px', psf_model, gx, gy, pars['x0'],
                            pars['y0'], float(np.hypot(pars['x0'] - gx, pars['y0'] - gy)),
                            pars['alpha'], pars['beta'], pars['fwhm'])
        psf_for_layers = psfs                              # per-QSO PSFs
        psf_ref = psfs[0]
    elif psf_model == 'selfpsf':
        # Each QSO's OWN continuum image is its PSF (no analytic shape). The stacked-fibre PSF has a
        # sharper core and less shoulder than any Moffat, which over-subtracts the shoulder (seen in the
        # +2500 km/s control as well, 2026-12-10). Elliptical Moffats are fit only to fix the centres and
        # to remove each NEIGHBOUR's light from a QSO's stamp before it is cut (pairs sit 10-30 px apart).
        fits_ = [P.fit_moffat(cimg, gx, gy, r_fit=moffat_r_fit, var=vcimg, r_stamp=r_stamp,
                              elliptical=True) for gx, gy in guesses]
        centers = [(p['x0'], p['y0']) for p, _ in fits_]
        moff = [m for _, m in fits_]
        clean = np.where(np.isfinite(cimg), cimg, 0.0)
        a_c, _, _ = P.fit_point_sources(clean, moff, centers, var=vcimg)
        ny_, nx_ = cimg.shape
        renders = [a * m.render(cx, cy, (ny_, nx_)) for a, m, (cx, cy) in zip(a_c, moff, centers)]
        psfs = []
        for k, (cx, cy) in enumerate(centers):
            img_k = cimg - sum(r_ for j, r_ in enumerate(renders) if j != k)
            pm = P.psf_from_image(img_k, cx, cy, r_stamp=r_stamp, recenter=False)
            # a square stamp edge prints a box (stamp noise / background x per-slice amplitude):
            # taper to a circle, cosine roll-off over the outer third of r_stamp
            rr = np.hypot(*np.meshgrid(pm.rx, pm.ry))
            r1 = 2.0 * r_stamp / 3.0
            w = np.clip(0.5 * (1 + np.cos(np.pi * (rr - r1) / (r_stamp - r1))), 0.0, 1.0)
            g = pm.grid * np.where(rr <= r1, 1.0, w)
            pm.grid = g / g.sum() if g.sum() > 0 else g
            psfs.append(pm)
            logger.info('QSO selfpsf: guess (%.2f,%.2f) -> centre (%.2f,%.2f); %d neighbour(s) removed '
                        'from its stamp', guesses[k][0], guesses[k][1], cx, cy, len(centers) - 1)
        psf_for_layers = psfs
        psf_ref = psfs[0]
    else:  # 'empirical' — iterative re-centroid + one shared chromatic empirical PSF
        centers = [P.image_centroid(cimg, gx, gy, r=recentroid_r) if recentroid_r and recentroid_r > 0
                   else (gx, gy) for gx, gy in guesses]
        for g, c in zip(guesses, centers):
            logger.info('QSO re-centroid: WCS px (%.2f,%.2f) -> peak (%.2f,%.2f), shift %.2f px',
                        g[0], g[1], c[0], c[1], float(np.hypot(c[0] - g[0], c[1] - g[1])))
        psf_ref = P.chromatic_psf(data, wave, centers[0], blue, red, lam, r_stamp=r_stamp, var=var)
        psf_for_layers = psf_ref

    # Per-wavelength PSF subtraction across the band: at each slice, fit the point-source amplitude(s)
    # with the fixed spatial PSF(s) and subtract. The amplitude tracks each QSO's point-source spectrum
    # layer by layer — its continuum AND its broad (>1000 km/s) Ly-alpha, both compact — so both are
    # removed; the diffuse Ly-alpha (extended at every layer, even where narrow clumps sit) survives.
    idx, resid, amp_lam, model_cube = subtract_qso_layers(data, wave, (lo, hi), psf_for_layers,
                                                          centers, var=var)
    dw = float(np.nanmedian(np.diff(wave))) if wave.size > 1 else 1.0
    nb, vnb = P.band_image(data, wave, lo, hi, var=var, mode='sum')      # raw NB (integrated line SB)
    lya = np.nansum(resid, axis=0) * dw                                  # diffuse Ly-alpha (point src removed)
    qmodel = np.nansum(model_cube, axis=0) * dw                          # removed point source (cont + broad Lya)
    ny, nx = nb.shape
    vlya = np.nansum(var[idx], axis=0) * dw ** 2 if var is not None else None
    amps = np.nansum(amp_lam, axis=0) * dw                               # band-integrated flux per QSO

    # Core mask (~PSF FWHM): the innermost seeing disk is where a point-source fit and the diffuse
    # emission are degenerate; measure the halo outside it.
    if core_mask_px is None:
        core_mask_px = _fwhm_px(psf_ref)
    yy, xx = np.mgrid[0:ny, 0:nx]
    mask = np.zeros((ny, nx), bool)
    for c in centers:
        mask |= np.hypot(xx - c[0], yy - c[1]) <= core_mask_px

    result = dict(band=(lo, hi), lam=lam, z=zc, dv_kms=dv_kms, centers=centers,
                  amps=amps, amp_lambda=amp_lam, wave_band=wave[idx], nb=nb, qmodel=qmodel,
                  lya=lya, mask=mask, var=vlya, cont_windows=(blue, red), core_mask_px=core_mask_px,
                  psfs=(psf_for_layers if isinstance(psf_for_layers, list) else [psf_ref]),
                  cimg=cimg, vcimg=vcimg, psf_model=psf_model)
    logger.info('band-integrated point-source flux per QSO: %s', np.array2string(amps, precision=3))
    if out_path:
        _write(out_path, cube_path, result, wcs2d)
    return result


def run_compare(cube_path: str, z, radec, *, voff_control_kms: float = 2500.0,
                out_path: Optional[str] = None, **kw):
    """Run the on-line Ly-alpha map AND an off-line control (band shifted by ``voff_control_kms``),
    and write ONE multi-extension FITS so DS9 (`ds9 -multiframe`) can blink all panels:
    ONLINE_LYA (primary) · OFFLINE_LYA · DIFF (on-off) · NB · QSO_MODEL · MASK · VAR.
    All extensions share the 2-D celestial WCS and the same units, so DS9 scaling is fair."""
    on = run(cube_path, z, radec, voff_kms=0.0, **kw)
    off = run(cube_path, z, radec, voff_kms=voff_control_kms, **kw)
    _, _, _, wcs2d = P.load_cube(cube_path)
    hdr = wcs2d.to_header()
    hdr['NB_Z'] = (float(on['z']), 'redshift')
    hdr['NB_LAM'] = (float(on['lam']), 'on-line band centre [A]')
    hdr['NB_DV'] = (float(on['dv_kms']), 'band half-width [km/s]')
    hdr['NB_VOFF'] = (float(voff_control_kms), 'control band offset [km/s]')
    msk = on['mask'] | off['mask']
    diff = np.where(~msk, on['lya'] - off['lya'], np.nan)

    def im(d, name):
        return fits.ImageHDU(np.asarray(d, np.float32), header=hdr.copy(), name=name)

    prim = fits.PrimaryHDU(np.asarray(on['lya'], np.float32), header=hdr.copy())
    prim.header['EXTNAME'] = 'ONLINE_LYA'
    hdus = [prim, im(off['lya'], 'OFFLINE_LYA'), im(diff, 'DIFF'), im(on['nb'], 'NB'),
            im(on['qmodel'], 'QSO_MODEL'), im(msk.astype(np.int16), 'MASK'),
            im(on['var'] if on['var'] is not None else np.zeros_like(on['lya']), 'VAR')]
    if out_path:
        fits.HDUList(hdus).writeto(out_path, overwrite=True)
        logger.info('wrote comparison FITS %s', out_path)
    return on, off, out_path


def _write(out_path, cube_path, r, wcs2d):
    """Write the NB products as a multi-extension FITS with the 2-D celestial WCS."""
    hdr = wcs2d.to_header()
    hdr['NB_LO'] = (float(r['band'][0]), 'narrowband lower edge [Angstrom]')
    hdr['NB_HI'] = (float(r['band'][1]), 'narrowband upper edge [Angstrom]')
    hdr['NB_LAM'] = (float(r['lam']), 'band centre (Ly-alpha) [Angstrom]')
    hdr['NB_Z'] = (float(r['z']), 'redshift used for the band')
    hdr['NB_DV'] = (float(r['dv_kms']), 'band half-width [km/s]')
    hdr['NB_CORE'] = (float(r['core_mask_px']), 'QSO core-mask radius [pix]')
    hdr['NB_SRC'] = (len(r['centers']), 'number of PSF-subtracted sources')
    for i, (c, a) in enumerate(zip(r['centers'], r['amps']), 1):
        hdr[f'NB_X{i}'] = (float(c[0]), f'source {i} x [pix]')
        hdr[f'NB_Y{i}'] = (float(c[1]), f'source {i} y [pix]')
        hdr[f'NB_A{i}'] = (float(a), f'source {i} band continuum amplitude')

    def _im(data, name):
        return fits.ImageHDU(np.asarray(data, np.float32), header=hdr.copy(), name=name)

    hdus = [fits.PrimaryHDU(np.asarray(r['lya'], np.float32), header=hdr),   # LYA = the science map
            _im(r['nb'], 'NB'),
            _im(r['qmodel'], 'QSO_MODEL'),
            _im(r['var'] if r['var'] is not None else np.zeros_like(r['nb']), 'VAR'),
            _im(r['mask'].astype(np.int16), 'MASK')]
    fits.HDUList(hdus).writeto(out_path, overwrite=True)
    logger.info('wrote %s', out_path)
    return out_path
