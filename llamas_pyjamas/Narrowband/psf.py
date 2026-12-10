"""
llamas_pyjamas.Narrowband.psf
=============================
Point-source PSF modelling for narrowband (pseudo-filter) images built from a LLAMAS cube.

For QSO Ly-alpha halo imaging we need to remove the compact quasar(s) from a narrowband image so
the diffuse emission is left behind. The quasar itself is the best PSF star: its light in off-line
CONTINUUM windows is a pure point source, so its normalised 2-D profile there IS the effective
image PSF (seeing + resampling kernel + DAR), at the quasar's own SED. This module:

  * builds an EMPIRICAL PSF from a source in one or more continuum wavelength windows,
  * (optionally) interpolates the PSF shape + centroid between two bracketing windows to the line
    wavelength, absorbing the chromatic seeing change and the DAR centroid shift,
  * renders a PSF at an arbitrary sub-pixel position (interpolation, not integer shifts),
  * fits the amplitudes of several point sources SIMULTANEOUSLY (the two QSOs overlap), inverse-
    variance weighted, at fixed positions supplied as RA/DEC.

Everything operates on plain arrays (data cube ``(nw, ny, nx)``, ``wave``, ``var``) plus the 2-D
celestial WCS, so it is decoupled from the combine code and unit-testable. Analytic (Moffat) PSFs
are intentionally NOT here yet — start empirical, add analytic only if the empirical wings/core do
not subtract cleanly.
"""
import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

logger = logging.getLogger(__name__)


@dataclass
class PSFModel:
    """A normalised empirical PSF sampled on offset axes centred on the source.

    ``grid`` is the PSF on a grid of row/column OFFSETS from the source centroid (so offset (0,0)
    is the centre); ``ry``/``rx`` are those offset axes in pixels; ``center`` is the (x, y) image
    pixel the PSF was measured at (provenance). :meth:`render` places it at any sub-pixel position.
    """
    grid: np.ndarray
    ry: np.ndarray
    rx: np.ndarray
    center: Tuple[float, float]

    def render(self, tx: float, ty: float, shape: Tuple[int, int]) -> np.ndarray:
        """Render the PSF centred at image pixel ``(tx, ty)`` onto an image of ``shape`` (ny, nx).
        Sub-pixel exact via linear interpolation of the offset grid; 0 outside the stamp."""
        from scipy.interpolate import RegularGridInterpolator
        ny, nx = shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        interp = RegularGridInterpolator((self.ry, self.rx), self.grid,
                                         bounds_error=False, fill_value=0.0)
        pts = np.stack([(yy - ty).ravel(), (xx - tx).ravel()], axis=-1)
        return interp(pts).reshape(ny, nx)


def load_cube(path: str):
    """Load a combined LLAMAS cube written by :class:`Combine.cube.CoaddCube`.

    Returns ``(data, wave, var, wcs2d)`` — data ``(nw, ny, nx)``, wave ``(nw,)`` Angstrom, var
    (same shape as data or None), and the 2-D CELESTIAL WCS (spectral axis dropped)."""
    with fits.open(path) as h:
        data = np.asarray(h[0].data, float)
        var = np.asarray(h['VAR'].data, float) if 'VAR' in h else None
        if 'WAVELENGTH' in h:
            wave = np.asarray(h['WAVELENGTH'].data['WAVELENGTH'], float)
        else:
            wave = np.arange(data.shape[0], dtype=float)
        wcs = WCS(h[0].header)
    wcs2d = wcs.celestial if wcs.has_celestial else wcs.sub([1, 2])
    return data, wave, var, wcs2d


def radec_to_xy(wcs2d, ra_deg: float, dec_deg: float) -> Tuple[float, float]:
    """Convert an RA/DEC (deg) to a cube spatial pixel (x, y) via the 2-D celestial WCS."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    x, y = wcs2d.world_to_pixel(SkyCoord(ra_deg * u.deg, dec_deg * u.deg))
    return float(x), float(y)


def band_image(data: np.ndarray, wave: np.ndarray, lo: float, hi: float,
               var: Optional[np.ndarray] = None, mode: str = 'mean'):
    """Collapse the cube over ``[lo, hi]`` Angstrom into a 2-D image (+ propagated variance).

    ``mode='mean'`` -> mean SB over the band (for PSF shape / continuum amplitude);
    ``mode='sum'``  -> wavelength-integrated line SB (SB x dlambda; for a Ly-alpha flux map).
    NaN slices (no coverage) are ignored per spaxel. Returns ``(img, var_img)`` (var_img None if
    ``var`` is None)."""
    m = (wave >= lo) & (wave <= hi)
    if not np.any(m):
        raise ValueError(f'no cube slices in [{lo:.2f}, {hi:.2f}] A')
    sl = data[m]
    dw = float(np.nanmedian(np.diff(wave))) if wave.size > 1 else 1.0
    n = np.sum(np.isfinite(sl), axis=0)
    if mode == 'mean':
        img = np.nanmean(sl, axis=0)
    elif mode == 'sum':
        img = np.nansum(sl, axis=0) * dw
    else:
        raise ValueError("mode must be 'mean' or 'sum'")
    img = np.where(n > 0, img, np.nan)
    vimg = None
    if var is not None:
        vsl = var[m]
        if mode == 'mean':
            vimg = np.nansum(vsl, axis=0) / np.maximum(n, 1) ** 2
        else:
            vimg = np.nansum(vsl, axis=0) * dw ** 2
        vimg = np.where(n > 0, vimg, np.nan)
    return img, vimg


def image_centroid(img: np.ndarray, x0: float, y0: float, r: float = 3.0,
                   iters: int = 4) -> Tuple[float, float]:
    """Iterative flux-weighted centroid within radius ``r`` px of ``(x0, y0)`` (positive flux only).

    Iterating with a small window walks the aperture onto the true peak and reduces the pull of a
    nearby source (the companion QSO / a background streak) that biases a single-pass centroid."""
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x, y = float(x0), float(y0)
    for _ in range(max(1, iters)):
        rr = np.hypot(xx - x, yy - y)
        w = np.where((rr <= r) & np.isfinite(img), np.clip(img, 0.0, None), 0.0)
        s = w.sum()
        if s <= 0:
            break
        nx_, ny_ = float((xx * w).sum() / s), float((yy * w).sum() / s)
        if np.hypot(nx_ - x, ny_ - y) < 1e-3:
            x, y = nx_, ny_
            break
        x, y = nx_, ny_
    return x, y


def continuum_image(data, wave, windows, var=None):
    """Mean SB image over the union of continuum ``windows`` (list of ``(lo, hi)``) + variance."""
    imgs, vims = [], []
    for lo, hi in windows:
        im, vi = band_image(data, wave, lo, hi, var=var, mode='mean')
        imgs.append(im)
        if vi is not None:
            vims.append(vi)
    img = np.nanmean(np.stack(imgs), axis=0)
    vimg = np.nanmean(np.stack(vims), axis=0) / len(vims) if vims else None   # mean of independent means
    return img, vimg


def _clipped_median(a, nsig: float = 3.0, iters: int = 3) -> float:
    """Sigma-clipped median of finite values (rejects bright sources/streaks from a background)."""
    v = np.asarray(a, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    for _ in range(iters):
        m = np.median(v)
        s = 1.4826 * np.median(np.abs(v - m)) or (np.std(v) or 1.0)
        keep = np.abs(v - m) <= nsig * s
        if keep.all() or keep.sum() < 5:
            break
        v = v[keep]
    return float(np.median(v))


def empirical_psf(data, wave, xy, windows, *, r_stamp: float = 12.0, var=None,
                  recenter: bool = True) -> PSFModel:
    """Empirical PSF: the normalised 2-D profile of the source near ``xy`` in continuum ``windows``.

    ``xy`` is a first-guess image pixel (from the QSO RA/DEC). ``windows`` are off-line continuum
    ``(lo, hi)`` bands. ``r_stamp`` (default 12 px) must be large enough to hold the PSF WINGS —
    truncating them, or subtracting a "background" measured inside them, makes the normalised PSF too
    peaked and OVER-subtracts point sources. The background is therefore a sigma-clipped GLOBAL sky
    level (the cube is already sky-subtracted, so ~0) rather than a local wing annulus; the stamp is
    then clipped to be non-negative and normalised to unit sum.
    """
    cont, _ = continuum_image(data, wave, windows, var=var)
    return psf_from_image(cont, xy[0], xy[1], r_stamp=r_stamp, recenter=recenter)


def psf_from_image(image, x0, y0, *, r_stamp: float = 12.0, recenter: bool = True,
                   bg: Optional[float] = None) -> PSFModel:
    """Empirical PSF stamp built directly from a 2-D image (the guts of :func:`empirical_psf`).
    Global sky-clipped background (does NOT eat the wings), non-negative, unit-sum normalised."""
    x0f, y0f = float(x0), float(y0)
    if recenter:
        x0f, y0f = image_centroid(image, x0f, y0f, r=max(2.0, r_stamp / 4.0))
    if bg is None:
        bg = _clipped_median(image)
    r = int(np.ceil(r_stamp))
    ix, iy = int(round(x0f)), int(round(y0f))
    ny, nx = image.shape
    y_lo, y_hi = max(0, iy - r), min(ny, iy + r + 1)
    x_lo, x_hi = max(0, ix - r), min(nx, ix + r + 1)
    stamp = image[y_lo:y_hi, x_lo:x_hi].astype(float) - bg
    ry = np.arange(y_lo, y_hi) - y0f
    rx = np.arange(x_lo, x_hi) - x0f
    stamp = np.clip(np.where(np.isfinite(stamp), stamp, 0.0), 0.0, None)
    tot = stamp.sum()
    if tot > 0:
        stamp = stamp / tot
    return PSFModel(grid=stamp, ry=ry, rx=rx, center=(x0f, y0f))


def radial_profile(psf: PSFModel, rmax: float = 6.0, dr: float = 0.5):
    """Azimuthally-averaged radial profile of a PSFModel: returns ``(r_centers, mean_flux)`` where
    flux is the stamp value (unit-sum-normalised) averaged in each ``dr``-wide annulus."""
    yy, xx = np.meshgrid(psf.ry, psf.rx, indexing='ij')
    rho = np.hypot(xx, yy).ravel()
    val = psf.grid.ravel()
    edges = np.arange(0.0, rmax + dr, dr)
    rc = 0.5 * (edges[:-1] + edges[1:])
    prof = np.full(rc.size, np.nan)
    for i in range(rc.size):
        m = (rho >= edges[i]) & (rho < edges[i + 1]) & np.isfinite(val)
        if np.any(m):
            prof[i] = float(np.mean(val[m]))
    return rc, prof


def hybrid_psf(image, x0, y0, *, r_core: float = 1.5, r_blend: float = 1.0, r_stamp: float = 12.0,
               r_fit: float = 10.0, var=None):
    """Hybrid PSF: analytic Moffat CORE spliced to the EMPIRICAL shoulder+wings.

    A single Moffat fits the sharp core but under-predicts the broad shoulder this LLAMAS PSF has; the
    empirical stamp carries the real shoulder+wings but is noisy in the core. So use the Moffat inside
    ``r_core`` px (smooth, correctly-scaled core + fitted centroid) and the empirical outside, with a
    cosine taper over ``r_blend``. The empirical is rescaled to match the Moffat across the transition
    annulus for a continuous profile, then the whole thing is unit-sum normalised. Returns
    ``(moffat_params, PSFModel)``."""
    from scipy.interpolate import RegularGridInterpolator
    pars, moff = fit_moffat(image, x0, y0, r_fit=r_fit, var=var, r_stamp=r_stamp)
    emp = psf_from_image(image, pars['x0'], pars['y0'], r_stamp=r_stamp, recenter=False)
    ry, rx = moff.ry, moff.rx
    yy, xx = np.meshgrid(ry, rx, indexing='ij')
    ie = RegularGridInterpolator((emp.ry, emp.rx), emp.grid, bounds_error=False, fill_value=0.0)
    emp_g = ie(np.stack([yy.ravel(), xx.ravel()], -1)).reshape(yy.shape)
    rho = np.hypot(xx, yy)
    ann = (rho >= r_core) & (rho <= r_core + r_blend)
    denom = float(np.sum(emp_g[ann] ** 2))
    scale = float(np.sum(moff.grid[ann] * emp_g[ann]) / denom) if denom > 0 else 1.0
    emp_s = emp_g * scale
    w = np.clip((r_core + r_blend - rho) / max(r_blend, 1e-6), 0.0, 1.0)   # 1=Moffat core -> 0=empirical
    grid = np.clip(w * moff.grid + (1.0 - w) * emp_s, 0.0, None)
    tot = grid.sum()
    if tot > 0:
        grid = grid / tot
    return pars, PSFModel(grid=grid, ry=ry, rx=rx, center=(pars['x0'], pars['y0']))


def chromatic_psf(data, wave, xy, blue_win, red_win, lam, *, r_stamp: float = 12.0,
                  var=None) -> PSFModel:
    """PSF at wavelength ``lam`` interpolated between two bracketing continuum windows.

    Builds an empirical PSF in ``blue_win`` and ``red_win`` (each a ``(lo, hi)``), blends the two
    normalised shapes by the fractional wavelength position of ``lam`` and linearly interpolates the
    centroid — capturing the chromatic seeing change and the DAR position shift across the band."""
    pb = empirical_psf(data, wave, xy, [blue_win], r_stamp=r_stamp, var=var)
    pr = empirical_psf(data, wave, xy, [red_win], r_stamp=r_stamp, var=var)
    lb = 0.5 * (blue_win[0] + blue_win[1])
    lr = 0.5 * (red_win[0] + red_win[1])
    w = 0.0 if lr == lb else float(np.clip((lam - lb) / (lr - lb), 0.0, 1.0))
    # blend the shapes on a common offset grid, and interpolate the centroid (DAR)
    r = int(np.ceil(r_stamp))
    ry = np.arange(-r, r + 1).astype(float)
    rx = np.arange(-r, r + 1).astype(float)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]

    def _resample(pm):
        from scipy.interpolate import RegularGridInterpolator
        it = RegularGridInterpolator((pm.ry, pm.rx), pm.grid, bounds_error=False, fill_value=0.0)
        g = it(np.stack([yy.ravel(), xx.ravel()], -1)).reshape(yy.shape)
        s = g.sum()
        return g / s if s > 0 else g

    grid = (1.0 - w) * _resample(pb) + w * _resample(pr)
    s = grid.sum()
    if s > 0:
        grid = grid / s
    cx = (1.0 - w) * pb.center[0] + w * pr.center[0]
    cy = (1.0 - w) * pb.center[1] + w * pr.center[1]
    return PSFModel(grid=grid, ry=ry, rx=rx, center=(cx, cy))


def _moffat2d(yy, xx, amp, x0, y0, alpha, beta, bg):
    r2 = (xx - x0) ** 2 + (yy - y0) ** 2
    return amp * (1.0 + r2 / (alpha ** 2)) ** (-beta) + bg


def _moffat2d_ell(yy, xx, amp, x0, y0, ax, ay, theta, beta, bg):
    """Elliptical Moffat: semi-axes ``ax,ay`` along a frame rotated by ``theta`` (rad, CCW from +x)."""
    dx, dy = xx - x0, yy - y0
    ct, st = np.cos(theta), np.sin(theta)
    xp = dx * ct + dy * st
    yp = -dx * st + dy * ct
    r2 = (xp / ax) ** 2 + (yp / ay) ** 2
    return amp * (1.0 + r2) ** (-beta) + bg


def fit_moffat(image, x0, y0, *, r_fit: float = 10.0, var=None, r_stamp: float = 12.0,
               recentroid_r: float = 3.0, elliptical: bool = False, loss: str = 'soft_l1'):
    """Fit a 2-D Moffat to a point source near ``(x0, y0)`` in ``image``.

    ``elliptical=False`` fits a circular Moffat (params ``amp,x0,y0,alpha,beta,bg``); ``elliptical=True``
    fits an elliptical Moffat with independent semi-axes and a position angle (adds ``alpha_x,alpha_y,
    theta,fwhm_x,fwhm_y,ellipticity``; ``alpha``/``fwhm`` are then the geometric means). The J1613 PSF
    is measurably elliptical, so a circular fit leaves a left/right dipole in the residual — use the
    elliptical form to remove it. Returns ``(params, PSFModel)`` rendered unit-sum on an offset grid so
    it drops straight into :func:`fit_point_sources`.

    Two things that MUST be right or the fit collapses to a 1-px spike (learned the hard way on J1613):
      * Pre-centre on the data with :func:`image_centroid` — the Moffat centroid barely moves under
        least-squares, so a ~1 px WCS-guess offset otherwise pins the fit off-peak and it fits a narrow
        core to the shoulder. ``recentroid_r=0`` trusts the passed position.
      * Do NOT inverse-variance weight the SHAPE. The cube VAR here is dominated by systematic/flat
        structure, not photon noise; weighting by 1/var drags the fit onto the peak and yields FWHM
        ~0.8-1.2 px when the real PSF is ~2.8 px. ``var`` is used only to MASK bad pixels (<=0 / NaN).
    """
    from scipy.optimize import least_squares
    if recentroid_r and recentroid_r > 0:
        x0, y0 = image_centroid(image, x0, y0, r=recentroid_r)
    ny, nx = image.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = (np.hypot(xx - x0, yy - y0) <= r_fit) & np.isfinite(image)
    if var is not None:
        m &= np.isfinite(var) & (var > 0)                 # mask bad pixels only; do NOT weight by 1/var
    xd, yd = xx[m].astype(float), yy[m].astype(float)
    # SB fluxes here are ~1e-17, so their squares are denormal and least_squares/BLAS misbehave. Fit in
    # SCALE-FREE units: normalise the stamp to O(1) (robust peak scale), fit, then scale amp/bg back.
    # The shape params (x0,y0,alpha,beta,theta) are scale-invariant so this changes nothing but numerics.
    zraw = image[m].astype(float)
    scale = float(np.nanmax(zraw) - np.nanmedian(zraw)) or 1.0
    zd = zraw / scale
    bg0 = float(np.nanmedian(zd))
    amp0 = float(np.nanmax(zd) - bg0) or 1.0
    # seed alpha from the measured half-max radius (FWHM) so the fit starts near the real core width
    rr_fit = np.hypot(xd - x0, yd - y0)
    above = rr_fit[zd - bg0 >= 0.5 * amp0]
    fwhm0 = float(2.0 * (np.nanmax(above) if above.size else 1.5))
    beta0 = 2.5
    alpha0 = max(0.6, 0.5 * fwhm0 / np.sqrt(2 ** (1 / beta0) - 1))
    alpha0 = min(alpha0, 0.5 * r_fit)               # a noisy stamp can seed a width outside the bounds

    if elliptical:
        p0 = [amp0, float(x0), float(y0), alpha0, alpha0, 0.0, beta0, bg0]
        lo = [0.0, x0 - r_fit, y0 - r_fit, 0.5, 0.5, -np.pi / 2, 1.0, -np.inf]
        hi = [np.inf, x0 + r_fit, y0 + r_fit, r_fit, r_fit, np.pi / 2, 5.0, np.inf]

        def resid(p):
            return _moffat2d_ell(yd, xd, p[0], p[1], p[2], abs(p[3]), abs(p[4]), p[5],
                                 abs(p[6]), p[7]) - zd
    else:
        p0 = [amp0, float(x0), float(y0), alpha0, beta0, bg0]
        lo = [0.0, x0 - r_fit, y0 - r_fit, 0.5, 1.0, -np.inf]   # beta<=5 keeps it a seeing PSF, not a spike
        hi = [np.inf, x0 + r_fit, y0 + r_fit, r_fit, 5.0, np.inf]

        def resid(p):
            # soft_l1 robust loss (below) resists the odd outlier without the pathological 1/var weighting
            return _moffat2d(yd, xd, p[0], p[1], p[2], abs(p[3]), abs(p[4]), p[5]) - zd

    sol = least_squares(resid, p0, bounds=(lo, hi), loss=loss, f_scale=0.1, max_nfev=8000)
    r = int(np.ceil(r_stamp))
    ry = np.arange(-r, r + 1).astype(float)
    rx = ry.copy()
    Y, X = np.meshgrid(ry, rx, indexing='ij')
    if elliptical:
        amp, X0, Y0, ax_, ay_, theta, beta, bg = sol.x
        ax_, ay_, beta = abs(ax_), abs(ay_), abs(beta)
        amp, bg = amp * scale, bg * scale
        k = 2.0 * np.sqrt(2 ** (1 / beta) - 1)
        fwhm_x, fwhm_y = ax_ * k, ay_ * k
        alpha = float(np.sqrt(ax_ * ay_))                 # geometric-mean circular-equivalent
        params = dict(amp=float(amp), x0=float(X0), y0=float(Y0), alpha=alpha, alpha_x=float(ax_),
                      alpha_y=float(ay_), theta=float(theta), beta=float(beta), bg=float(bg),
                      fwhm=float(np.sqrt(fwhm_x * fwhm_y)), fwhm_x=float(fwhm_x), fwhm_y=float(fwhm_y),
                      ellipticity=float(1.0 - min(ax_, ay_) / max(ax_, ay_)))
        g = _moffat2d_ell(Y, X, 1.0, 0.0, 0.0, ax_, ay_, theta, beta, 0.0)   # unit-sum, centred at (0,0)
    else:
        amp, X0, Y0, alpha, beta, bg = sol.x
        amp, bg = amp * scale, bg * scale                 # undo the O(1) normalisation
        alpha, beta = abs(alpha), abs(beta)
        params = dict(amp=float(amp), x0=float(X0), y0=float(Y0), alpha=float(alpha), beta=float(beta),
                      bg=float(bg), fwhm=float(2.0 * alpha * np.sqrt(2 ** (1 / beta) - 1)))
        g = (1.0 + (X ** 2 + Y ** 2) / (alpha ** 2)) ** (-beta)
    g = g / g.sum()
    return params, PSFModel(grid=g, ry=ry, rx=rx, center=(float(X0), float(Y0)))


def fit_sources_radec(image, psf, radec: Sequence[Tuple[float, float]], wcs2d, var=None):
    """Fit an ARBITRARY number of point sources given a list of ``(ra_deg, dec_deg)``.

    Converts each RA/DEC to a cube pixel via ``wcs2d`` and defers to :func:`fit_point_sources`.
    Returns ``(amps, model, residual, centers)`` — one amplitude per input source, in list order."""
    centers = [radec_to_xy(wcs2d, ra, dec) for ra, dec in radec]
    amps, model, resid = fit_point_sources(image, psf, centers, var=var)
    return amps, model, resid, centers


def fit_point_sources(image, psf, centers: Sequence[Tuple[float, float]], var=None):
    """Simultaneous inverse-variance least-squares fit of point-source AMPLITUDES at fixed positions.

    ``psf`` is a :class:`PSFModel` (or a list, one per source) rendered at each ``centers`` (x, y).
    Returns ``(amps, model, residual)``: amps (one per source), the summed model image, and
    ``image - model``. The two overlapping QSOs are fit together so their shared wings do not bias
    each other."""
    ny, nx = image.shape
    psfs = psf if isinstance(psf, (list, tuple)) else [psf] * len(centers)
    cols = [p.render(cx, cy, (ny, nx)).ravel() for p, (cx, cy) in zip(psfs, centers)]
    A = np.stack(cols, axis=1)                            # (npix, nsrc)
    b = image.ravel().astype(float)
    # SB fluxes are ~1e-17 so their squares in the normal equations are denormal and BLAS raises
    # spurious FP flags / loses precision. Solve in SCALE-FREE units: divide the data by a robust flux
    # scale, solve, then scale the amplitudes back. A common scale cancels exactly in least squares.
    fin = b[np.isfinite(b)]
    bscale = float(np.nanmax(np.abs(fin))) if fin.size else 1.0
    bscale = bscale or 1.0
    b = b / bscale
    if var is not None:
        vv = var.ravel().astype(float)
        pos = vv[np.isfinite(vv) & (vv > 0)]
        vfloor = float(np.median(pos)) if pos.size else 1.0   # SB variances are ~1e-39; without a
        ok = np.isfinite(vv) & (vv > 0)                       # floor a few near-zero-var pixels get
        wv = np.where(ok, vfloor / np.clip(vv, vfloor, None), 0.0)  # ~1e30 weight and dominate/overflow
    else:                                                     # the normal equations. Floor at the
        wv = np.ones_like(b)                                  # median -> weights in (0,1], well-scaled.
    good = np.isfinite(b) & np.all(np.isfinite(A), axis=1) & (wv > 0)
    nsrc = A.shape[1]
    Ag, bg, wg = A[good], b[good], wv[good]
    if Ag.shape[0] < nsrc:                                    # too few good pixels to constrain the fit
        return np.zeros(nsrc), np.zeros((ny, nx)), image.copy()
    AtW = Ag.T * wg
    # lstsq on the (weighted) normal equations tolerates a rank-deficient matrix (degenerate/near-empty
    # slices) instead of raising; such slices come back ~0 and are harmless downstream. A near-singular
    # slice can still return a finite-but-enormous amp that would overflow A@amps to inf and poison the
    # residual (nansum does NOT drop inf), so reject implausible amps: cap at a few x the brightest pixel.
    # errstate: on a rank-deficient slice lstsq's internal SVD trips harmless FP flags (tiny singular
    # values); the data is already O(1)-scaled, this only silences the degenerate-slice SVD. rcond=None
    # rank-truncates, so the min-norm solution is bounded — no runaway amps to cap (just guard non-finite
    # from a fully-degenerate slice). NB: amp multiplies a UNIT-SUM PSF, so amp == total flux, which is
    # ~peak/PSF_peak_fraction (tens x the brightest pixel) — do NOT cap it against the pixel value.
    with np.errstate(all='ignore'):
        amps, *_ = np.linalg.lstsq(AtW @ Ag, AtW @ bg, rcond=None)
        amps = np.where(np.isfinite(amps), amps, 0.0)
        amps = amps * bscale                              # undo the O(1) data normalisation
        model = (A @ amps).reshape(ny, nx)                # macOS Accelerate flags this matmul spuriously
    return amps, model, image - model
