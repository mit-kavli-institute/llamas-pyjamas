"""
Cube co-add: resample a field's fibres into an (RA, DEC, wavelength) datacube.

The general container the image and spectrum views are slices of. Each fibre keeps its native
wavelength solution until here; the cube is where the ONE spectral resample happens (onto a common
linear grid) alongside the spatial co-add.

Done efficiently with a single sparse spatial-kernel matrix. The spatial kernel (which output
spaxels a fibre touches, with what weight) is wavelength-independent, so it is built once as a
sparse matrix S (n_spaxel x n_fibre) and applied to every wavelength plane by sparse-dense matrix
products:

    num[p, l] = Σ_i S[p,i] w[i,l] x[i,l]  =  S · (w·x)
    den[p, l] = Σ_i S[p,i] w[i,l]         =  S · w
    var[p, l] = Σ_i S[p,i]^2 w[i,l]^2 V[i,l] / den^2  =  S² · (w²·V) / den²

so the whole cube is a few (n_spaxel x n_fibre) · (n_fibre x n_wave) products rather than a Python
loop over planes. With ``weighting='ivar'`` (w = 1/V) this is the inverse-variance combine plane by
plane; ``units='sb'`` gives an intensity-conserving surface-brightness cube.

Facility-general: channel, wavelength grid (dwave / range), pixel scale, kernel, weighting, units,
min-coverage are all parameters. A masked or uncovered (fibre, wavelength) is no-data (weight 0),
so broken fibres and gaps simply lower the coverage.

Classes
-------
CoaddCube    Datacube + variance + coverage/exposure-depth maps + 3-D WCS; writes a FITS cube

Functions
---------
combine_cube   SuperRSS + channel -> CoaddCube
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.sparse import coo_matrix

from llamas_pyjamas.Combine.coadd import _kernel, make_output_grid, _coverage_bool
from llamas_pyjamas.Utils.maskedSums import band_integral, unbridged_gaps

logger = logging.getLogger(__name__)


@dataclass
class CoaddCube:
    """A combined datacube (nwave, ny, nx) with variance, 2-D depth maps, wavelength axis + WCS."""
    data: np.ndarray               #: (nw, ny, nx) combined value (SB or flux)
    var: np.ndarray                #: (nw, ny, nx) variance
    wave: np.ndarray               #: (nw,) Angstrom
    coverage: np.ndarray           #: (ny, nx) number of fibres contributing (spatial)
    nexp: np.ndarray               #: (ny, nx) distinct exposures contributing (spatial)
    wcs: WCS                       #: 3-D (RA, DEC, WAVE)
    bunit: str
    meta: Dict = field(default_factory=dict)

    def white_light(self):
        """Median over wavelength -> a 2-D image (quick sanity view)."""
        return np.nanmedian(self.data, axis=0)

    def write(self, path):
        """Write a FITS cube: SCI primary (3-D WCS) + VAR, COVERAGE, NEXP, and a WAVELENGTH table.
        CRVAL3/CDELT3 carry the linear wave axis, but astropy SI-normalises it on write, so the
        WAVELENGTH bin-table is the authoritative Angstrom axis (as in the pipeline cubes)."""
        hdr = self.wcs.to_header()
        hdr['BUNIT'] = self.bunit
        for k, v in self.meta.items():
            if k == 'exposure_paths':
                continue                                  # written as RSSFILn cards below
            try:
                hdr[k] = v
            except (ValueError, TypeError):
                hdr[k] = str(v)
        exps = self.meta.get('exposure_paths') or []
        if exps:                                          # provenance to rebuild the super-RSS
            hdr['NRSSFILE'] = (len(exps), 'contributing RSS exposures (super-RSS rebuild)')
            for i, p in enumerate(exps, 1):
                hdr[f'RSSFIL{i}'] = str(p)
        hdus = [fits.PrimaryHDU(self.data.astype(np.float32), header=hdr),
                fits.ImageHDU(self.var.astype(np.float32), header=self.wcs.to_header(), name='VAR'),
                fits.ImageHDU(self.coverage.astype(np.int32), name='COVERAGE'),
                fits.ImageHDU(self.nexp.astype(np.int32), name='NEXP'),
                fits.BinTableHDU.from_columns(
                    [fits.Column(name='WAVELENGTH', format='D', unit='Angstrom', array=self.wave)],
                    name='WAVELENGTH')]
        fits.HDUList(hdus).writeto(path, overwrite=True)
        return path


def _wave_grid(st, dwave, wave_range):
    finite = st.wave[np.isfinite(st.wave)]
    lo, hi = (wave_range if wave_range is not None
              else (float(np.percentile(finite, 0.5)), float(np.percentile(finite, 99.5))))
    if dwave is None:
        dwave = float(np.nanmedian(np.abs(np.diff(st.wave, axis=1))))
    nw = int(round((hi - lo) / dwave)) + 1
    return lo + np.arange(nw) * dwave, dwave


def _resample_fibres(st, wl, units):
    """Resample every fibre onto the common wave grid ``wl``. Returns (x, V, bad) each (N, nw):
    x = flux (or SB), V = variance, bad = no-data (outside the fibre's coverage or masked). The one
    spectral resample -- linear interp, so mildly non-flux-conserving (documented).

    Interpolation bridges a single masked native pixel (a lone zero-count sample), but a run of
    two or more stays bad on the output grid, and a cosmic-ray gap (``st.nobridge``) never is
    bridged: filling it would invent data that other fibres and exposures can supply."""
    n, nw = st.n_fibres, wl.size
    x = np.zeros((n, nw), np.float32)
    V = np.full((n, nw), np.inf, np.float64)
    for i in range(n):
        fin_w = np.isfinite(st.wave[i])
        b = st.mask[i] | ~fin_w | ~np.isfinite(st.flux[i]) | ~np.isfinite(st.var[i])
        m = ~b
        if m.sum() < 2:
            continue
        wv = st.wave[i][m]
        order = np.argsort(wv)
        wv = wv[order]
        fi = np.interp(wl, wv, st.flux[i][m][order], left=np.nan, right=np.nan)
        vi = np.interp(wl, wv, st.var[i][m][order], left=np.inf, right=np.inf)
        gap = unbridged_gaps(wl, st.wave[i], b,
                             None if st.nobridge is None else st.nobridge[i])
        cov = np.isfinite(fi) & ~gap
        x[i, cov] = fi[cov]
        V[i, cov] = vi[cov]
    bad = ~np.isfinite(x) | ~np.isfinite(V) | (V <= 0)
    x[bad] = 0.0
    V[bad] = np.inf
    if units == 'sb':
        a = st.solid_angle[:, None]
        x = (x / a).astype(np.float32)
        V = V / a ** 2
    return x, V, bad


def field_grid(super_rss, channels=None, *, pixscale=0.5, kernel='gaussian', kernel_fwhm=0.9,
               center=None):
    """A common output spatial grid (wcs, ny, nx) covering all requested channels' fibres, so
    per-channel cubes share spaxels (a spaxel is the same sky position across blue/green/red)."""
    chans = [c for c in super_rss.channels if channels is None or c in channels]
    ra = np.concatenate([super_rss.channels[c].ra for c in chans])
    dec = np.concatenate([super_rss.channels[c].dec for c in chans])
    r, _ = _kernel(kernel, kernel_fwhm, pixscale)
    wcs, ny, nx, _, _ = make_output_grid(ra, dec, pixscale, r, center)
    return wcs, ny, nx


def combine_field_cubes(super_rss, *, channels=None, pixscale=0.5, kernel='gaussian',
                        kernel_fwhm=0.9, dar_tracks=None, **kwargs) -> Dict[str, 'CoaddCube']:
    """Build a cube for every channel on ONE shared spatial grid. Returns {channel: CoaddCube},
    so a viewer can show the full blue+green+red spectrum at each spaxel.

    ``kernel_fwhm=None`` gives each channel its default width
    (:data:`~llamas_pyjamas.Combine.coadd.DEFAULT_KERNEL_FWHM`). ``dar_tracks`` ({exposure_id:
    track}, from :func:`llamas_pyjamas.Combine.dar.measure_tracks`) corrects differential
    refraction per exposure."""
    from llamas_pyjamas.Combine.coadd import default_kernel_fwhm
    chans = [c for c in ('blue', 'green', 'red')
             if c in super_rss.channels and (channels is None or c in channels)]
    fwhm = {c: (default_kernel_fwhm([c]) if kernel_fwhm is None else kernel_fwhm) for c in chans}
    grid = field_grid(super_rss, chans, pixscale=pixscale, kernel=kernel,
                      kernel_fwhm=max(fwhm.values()), center=kwargs.pop('center', None))
    if dar_tracks and any(t is not None for t in dar_tracks.values()):
        from llamas_pyjamas.Combine.dar import dar_cube
        return {c: dar_cube(super_rss, c, dar_tracks, pixscale=pixscale, kernel=kernel,
                            kernel_fwhm=fwhm[c], grid=grid, **kwargs) for c in chans}
    return {c: combine_cube(super_rss, c, pixscale=pixscale, kernel=kernel,
                            kernel_fwhm=fwhm[c], grid=grid, **kwargs) for c in chans}


def combine_cube(super_rss, channel='green', *, dwave=None, wave_range=None, pixscale=0.5,
                 kernel='gaussian', kernel_fwhm=0.9, weighting='ivar', units='sb',
                 min_coverage=1, center=None, grid=None) -> CoaddCube:
    """Resample one channel of a :class:`SuperRSS` into an (RA, DEC, wave) cube.

    ``units='sb'`` (default) is intensity-conserving surface brightness; ``'flux'`` co-adds flux.
    ``weighting``: ivar (default) | uniform | exptime. The wave grid defaults to the channel's
    range at its median native dispersion. Spaxels below ``min_coverage`` fibres are NaN.
    ``grid`` (wcs, ny, nx) forces a shared spatial grid (see :func:`combine_field_cubes`)."""
    if channel not in super_rss.channels:
        raise ValueError(f'channel {channel!r} not in super-RSS ({list(super_rss.channels)})')
    st = super_rss.channels[channel]
    wl, dwave = _wave_grid(st, dwave, wave_range)
    nw = wl.size

    x, V, bad = _resample_fibres(st, wl, units)
    if weighting == 'ivar':
        w = np.where(bad, 0.0, 1.0 / V)
    elif weighting == 'uniform':
        w = np.where(bad, 0.0, 1.0)
    elif weighting == 'exptime':
        et = np.array([e.exptime for e in super_rss.exposures], float)[st.exposure][:, None]
        w = np.where(bad, 0.0, et)
    else:
        raise ValueError(f'unknown weighting {weighting!r}')

    # spatial kernel matrix S (n_spaxel x n_fibre), wavelength-independent
    r, kern = _kernel(kernel, kernel_fwhm, pixscale)
    if grid is None:
        wcs2, ny, nx, px, py = make_output_grid(st.ra, st.dec, pixscale, r, center)
    else:                                                # shared grid: project this channel onto it
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        wcs2, ny, nx = grid
        px, py = wcs2.world_to_pixel(SkyCoord(st.ra * u.deg, st.dec * u.deg))
        px, py = np.asarray(px, float), np.asarray(py, float)
    r2 = r * r
    rows, cols, vals = [], [], []
    for i in range(st.n_fibres):
        xi, yi = px[i], py[i]
        x0, x1 = max(0, int(np.floor(xi - r))), min(nx - 1, int(np.ceil(xi + r)))
        y0, y1 = max(0, int(np.floor(yi - r))), min(ny - 1, int(np.ceil(yi + r)))
        if x0 > x1 or y0 > y1:
            continue
        xs = np.arange(x0, x1 + 1)
        ys = np.arange(y0, y1 + 1)
        d2 = (xs[None, :] - xi) ** 2 + (ys[:, None] - yi) ** 2
        inside = d2 <= r2
        if not inside.any():
            continue
        yy, xx = np.nonzero(inside)
        rows.append((y0 + yy) * nx + (x0 + xx))
        cols.append(np.full(yy.size, i))
        vals.append(kern(np.sqrt(d2[inside])).astype(np.float32))
    npix = ny * nx
    S = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(npix, st.n_fibres)).tocsr()
    S2 = S.multiply(S)

    # float64 throughout: with FLAM ~1e-16, ivar weights ~1e34 and den^2 ~1e68 overflow float32.
    Vsafe = np.where(bad, 1.0, V)                         # avoid 0*inf in w^2 V
    wx = w * x
    w2V = np.where(bad, 0.0, w * w * Vsafe)
    with np.errstate(invalid='ignore', divide='ignore'):
        den = S.dot(w)                                    # (npix, nw)
        data = S.dot(wx) / den
        var = S2.dot(w2V) / den ** 2

    # Depth maps count only fibres that carry data in this channel: a fully-masked fibre adds
    # no information, and counting it would overstate coverage (and under-apply COVFRAC).
    has_data = ~bad.all(axis=1)
    coverage = np.asarray((S[:, has_data] > 0).sum(axis=1)).ravel().astype(np.int64)
    below = coverage < min_coverage
    data[below, :] = np.nan
    var[below, :] = np.nan

    nexp = np.zeros(npix, dtype=np.int32)
    for e in np.unique(st.exposure):
        sel = (st.exposure == e) & has_data
        if sel.any():
            nexp += _coverage_bool(px[sel], py[sel], r, ny, nx).astype(np.int32).ravel()
    nexp[below] = 0

    # to (nw, ny, nx)
    data = np.moveaxis(data.reshape(ny, nx, nw), 2, 0)
    var = np.moveaxis(var.reshape(ny, nx, nw), 2, 0)

    wcs = _wcs3d(wcs2, wl[0], dwave)
    unit = (super_rss.bunit + '/arcsec2') if units == 'sb' else super_rss.bunit
    meta = dict(FIELD=super_rss.field, CHANNEL=channel, WGHT=weighting, UNITS=units,
                KERNFWHM=kernel_fwhm, PIXSCALE=pixscale, DWAVE=dwave,
                NEXPTOT=super_rss.n_exposures,
                exposure_paths=[e.path for e in super_rss.exposures])   # provenance for rebuild
    meta.update(super_rss.provenance())                  # PLANE, RSSSTAGE, OVR_*
    return CoaddCube(data=data, var=var, wave=wl, coverage=coverage.reshape(ny, nx),
                     nexp=nexp.reshape(ny, nx), wcs=wcs, bunit=unit, meta=meta)


def narrowband_image(cube, line_wave, *, half_width=5.0, cont_half_width=None, cont_gap=None,
                     min_coverage=1):
    """Continuum-subtracted narrowband line image from a cube (e.g. an emission line at a source's redshift).

    Integrates surface brightness over the line window ``|lambda-line_wave| <= half_width`` and
    subtracts a continuum estimated from two side windows (each ``cont_half_width`` wide, offset by
    ``cont_gap`` from the line; defaults: cont_half_width=half_width, cont_gap=2*half_width), scaled
    to the line width. Returns a :class:`~llamas_pyjamas.Combine.coadd.CoaddImage` whose value is the
    integrated line SB (erg/s/cm2/arcsec2). Extended line emission shows as positive residual around
    the (continuum-subtracted) sources; no point-source PSF subtraction is done here."""
    from llamas_pyjamas.Combine.coadd import CoaddImage
    wl = cube.wave
    dw = float(np.nanmedian(np.abs(np.diff(wl))))
    hw = half_width
    chw = cont_half_width if cont_half_width is not None else hw
    gap = cont_gap if cont_gap is not None else 2 * hw
    line_sl = np.abs(wl - line_wave) <= hw
    cont_sl = (((wl >= line_wave - gap - chw) & (wl <= line_wave - gap)) |
               ((wl >= line_wave + gap) & (wl <= line_wave + gap + chw)))
    if not line_sl.any():
        raise ValueError(f'line window {line_wave}+-{hw} A outside cube {wl[0]:.0f}-{wl[-1]:.0f}')
    line_w = int(line_sl.sum()) * dw
    ny, nx = cube.data.shape[1:]
    with np.errstate(invalid='ignore', divide='ignore'):
        # Line integral per spaxel: mean of the valid planes x the window (a NaN plane must not
        # count as zero line flux); NaN below the minimum valid fraction.
        flat_d = cube.data.reshape(wl.size, -1).T
        flat_v = cube.var.reshape(wl.size, -1).T
        bi = band_integral(flat_d, wl, ~np.isfinite(flat_d) | ~np.isfinite(flat_v),
                           line_wave - hw, line_wave + hw, var=flat_v)
        line_int = (bi.value * dw).reshape(ny, nx)
        vline = (bi.var * dw ** 2).reshape(ny, nx)
        if cont_sl.any():
            cd, cv = cube.data[cont_sl], cube.var[cont_sl]
            cvalid = np.isfinite(cd) & np.isfinite(cv)
            ncont = cvalid.sum(axis=0)
            cont = np.where(ncont > 0, np.where(cvalid, cd, 0.0).sum(axis=0) / np.maximum(ncont, 1),
                            np.nan)
            vcont = np.where(ncont > 0, np.where(cvalid, cv, 0.0).sum(axis=0) /
                             np.maximum(ncont, 1) ** 2, np.nan)
        else:
            cont = np.zeros(cube.data.shape[1:])
            vcont = np.zeros(cube.data.shape[1:])
    data = line_int - cont * line_w
    var = vline + vcont * line_w ** 2
    below = cube.coverage < min_coverage
    data[below] = np.nan
    var[below] = np.nan
    bunit = cube.bunit.replace('/Angstrom', '')          # integrated over lambda -> SB, no /A
    meta = dict(FIELD=cube.meta.get('FIELD', ''), CHANNEL=cube.meta.get('CHANNEL', ''),
                LINEWAVE=float(line_wave), LINEHW=float(hw), CONTGAP=float(gap),
                PIXSCALE=cube.meta.get('PIXSCALE', 0.5), NARROWBD=True)
    meta.update({k: v for k, v in cube.meta.items()
                 if k in ('PLANE', 'RSSSTAGE', 'EXCLCAM') or str(k).startswith('OVR_')})
    return CoaddImage(data=data, var=var, coverage=cube.coverage, nexp=cube.nexp,
                      wcs=cube.wcs.celestial, bunit=bunit, meta=meta)


def _wcs3d(wcs2, wl0, dwave):
    """Extend a 2-D spatial WCS with a linear WAVE axis (Angstrom)."""
    w = WCS(naxis=3)
    w.wcs.ctype = [wcs2.wcs.ctype[0], wcs2.wcs.ctype[1], 'WAVE']
    w.wcs.crval = [wcs2.wcs.crval[0], wcs2.wcs.crval[1], wl0]
    w.wcs.crpix = [wcs2.wcs.crpix[0], wcs2.wcs.crpix[1], 1.0]
    w.wcs.cdelt = [wcs2.wcs.cdelt[0], wcs2.wcs.cdelt[1], dwave]
    w.wcs.cunit = ['deg', 'deg', 'Angstrom']
    return w
