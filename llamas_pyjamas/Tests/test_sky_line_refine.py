"""Unit tests for skyLineRefine.refine_fibre (pkl-domain per-line OH refinement)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import numpy as np
from llamas_pyjamas.Sky.skyLineRefine import refine_fibre, refine_sky_lines_pkl

rng = np.random.default_rng(0)


def _gauss(x, c, s, a):
    return a * np.exp(-0.5 * ((x - c) / s) ** 2)


def _sky_with_lines(n=400):
    x = np.arange(n, dtype=float)
    sky = 40.0 + _gauss(x, 100, 2.2, 5000) + _gauss(x, 250, 2.2, 3000) + _gauss(x, 330, 2.0, 1500)
    return x, sky


def test_amplitude_residual_removed():
    x, sky = _sky_with_lines()
    line = sky - 40.0
    counts = sky + 0.15 * line                       # base under-subtracted lines by 15%
    corr = refine_fibre(counts, sky)
    before = counts - sky
    after = counts - (sky + corr)
    core = line > 0.3 * line.max()
    assert np.std(after[core]) < 0.25 * np.std(before[core])   # >75% of the line residual removed


def test_shift_residual_removed():
    x, sky = _sky_with_lines()
    # data lines shifted +0.4 px vs the model -> a derivative (shift) residual
    counts = 40.0 + _gauss(x, 100.4, 2.2, 5000) + _gauss(x, 250.4, 2.2, 3000) + _gauss(x, 330.4, 2.0, 1500)
    corr = refine_fibre(counts, sky)
    before = counts - sky
    after = counts - (sky + corr)
    core = (sky - 40.0) > 0.3 * (sky - 40.0).max()
    assert np.std(after[core]) < 0.4 * np.std(before[core])


def test_continuum_untouched():
    x, sky = _sky_with_lines()
    counts = sky + 0.1 * (sky - 40.0)
    corr = refine_fibre(counts, sky)
    offline = (sky - 40.0) < 1.0                      # far from any line
    assert np.allclose(corr[offline], 0.0, atol=1e-6)  # correction is line-localised


def test_no_lines_is_noop():
    x = np.arange(300, dtype=float)
    sky = 40.0 + rng.normal(0, 0.3, x.size)           # flat, no OH lines
    counts = sky + rng.normal(0, 0.3, x.size)
    corr = refine_fibre(counts, sky)
    assert np.allclose(corr, 0.0)


def test_camera_driver_folds_into_sky():
    class Cam:
        pass
    x, sky = _sky_with_lines()
    S = np.vstack([sky, sky]); C = S + 0.12 * np.vstack([sky - 40, sky - 40])
    cam = Cam(); cam.sky = S.copy(); cam.counts = C
    refine_sky_lines_pkl([cam], {}, metadata=[{"channel": "green"}])
    assert hasattr(cam, "sky_line_refine") and cam.sky_line_refine.shape == S.shape
    line = sky - 40.0; core = line > 0.3 * line.max()
    assert np.std((C - cam.sky)[0][core]) < np.std((C - S)[0][core])


def test_template_term_removes_shape():
    from llamas_pyjamas.Sky.skyLineTemplate import OFF
    x, sky = _sky_with_lines()
    line = sky - 40.0
    xshift = np.arange(x.size, dtype=float)
    tprof = 0.04 * (OFF / 3.0) * np.exp(-((OFF / 3.0) ** 2))   # antisymmetric wing, ~few %
    resid = np.zeros(x.size)
    for c0, p0 in [(100, 5000.0), (250, 3000.0), (330, 1500.0)]:
        resid += p0 * np.interp(xshift - c0, OFF, tprof, left=0.0, right=0.0)
    counts = sky + resid                                        # residual is a pure template shape
    corr = refine_fibre(counts, sky, xshift_1d=xshift, tprof=tprof, offgrid=OFF)
    m = line > 0.05 * line.max()
    assert np.std((resid - corr)[m]) < 0.35 * np.std(resid[m])  # template component removed


def test_template_save_load_roundtrip(tmp_path=None):
    import tempfile, os
    from llamas_pyjamas.Sky.skyLineTemplate import save_template, load_template, OFF, N_SLITBIN
    tmpl = {"1A": rng.normal(0, 0.02, (N_SLITBIN, OFF.size)),
            "2B": rng.normal(0, 0.02, (N_SLITBIN, OFF.size))}
    d = tmp_path or tempfile.mkdtemp()
    p = os.path.join(str(d), "line_template_green.fits")
    save_template(p, tmpl, OFF, "green")
    t2, o2 = load_template(p, "green")
    assert sorted(t2) == sorted(tmpl)
    assert np.allclose(o2, OFF)
    assert np.allclose(t2["1A"], tmpl["1A"], atol=1e-5)


def _moderate_line_trials(min_half, weighted, n_trials=300, seed=3):
    """Base sky exact; a moderate line (peak/continuum 3) with pure Poisson-like noise, detected over
    only 2 px (as moderate lines are in the data, giving a 2 + 2*PAD = 8 px segment that the line
    does not fall to zero within). Returns (rms of counts - sky, rms of counts - sky - corr) within
    ±3 px of the line, in units of the noise."""
    r = np.random.default_rng(seed)
    x = np.arange(200, dtype=float)
    sky = 150.0 + _gauss(x, 100, 1.5, 450.0)
    var = sky + 120.0                                            # shot + read/dark
    lm = np.zeros(x.size, bool); lm[100:102] = True
    near = np.abs(x - 100) <= 3
    b, a = [], []
    for _ in range(n_trials):
        counts = sky + r.normal(size=x.size) * np.sqrt(var)
        corr = refine_fibre(counts, sky, min_half=min_half, var_1d=var if weighted else None,
                            line_mask=lm)
        b.append(((counts - sky) / np.sqrt(var))[near])
        a.append(((counts - sky - corr) / np.sqrt(var))[near])
    return np.sqrt(np.mean(np.square(b))), np.sqrt(np.mean(np.square(a)))


def test_moderate_line_is_not_made_worse_than_the_bspline():
    base, new = _moderate_line_trials(min_half=8, weighted=True)
    assert new < 1.10 * base, (base, new)          # fitting 3 line terms costs a little noise, no more
    base0, old = _moderate_line_trials(min_half=0, weighted=False)
    assert old > 1.4 * base0, (base0, old)         # the old short-segment fit made it worse


def test_fit_windows_minimum_width_and_merge():
    from scipy.ndimage import label
    from llamas_pyjamas.Sky.skyLineRefine import _fit_windows
    n = 100
    s_line = np.zeros(n); s_line[[20, 30, 70]] = [5.0, 4.0, 3.0]
    mask = np.zeros(n, bool); mask[[19, 20, 21, 30, 70]] = True
    lab, nlab = label(mask)
    w = _fit_windows(lab, nlab, s_line, n, pad=1, min_half=8)
    assert w == [[12, 39], [62, 79]]               # 20 and 30 overlap -> merged; 70 alone, ±8
    w0 = _fit_windows(lab, nlab, s_line, n, pad=1, min_half=0)
    assert w0 == [[18, 23], [29, 32], [69, 72]]    # old behaviour: segment + pad, never merged


def test_model_variance_is_evaluated_at_the_sky():
    from llamas_pyjamas.Sky.skyLineRefine import model_variance
    x, sky = _sky_with_lines()
    counts = sky + rng.normal(0, 5, x.size)
    err = np.sqrt(0.95 * np.clip(counts, 0, None) + 300.0)       # the extraction's form
    v = model_variance(counts, err, sky)
    assert np.allclose(v, 0.95 * sky + 300.0, rtol=1e-6)
    assert model_variance(counts, np.full(x.size, np.nan), sky) is None


def test_camera_driver_uses_the_errors_for_weights():
    class Cam:
        pass
    x, sky = _sky_with_lines()
    S = np.vstack([sky, sky]); C = S + 0.12 * np.vstack([sky - 40, sky - 40])
    outs = []
    for errs in (None, np.sqrt(np.clip(C, 0, None) + 100.0)):
        cam = Cam(); cam.sky = S.copy(); cam.counts = C
        if errs is not None:
            cam.errors = errs
        refine_sky_lines_pkl([cam], {}, metadata=[{"channel": "green"}])
        outs.append(cam.sky_line_refine)
    line = sky - 40.0; core = line > 0.3 * line.max()
    for o in outs:                                  # noiseless amplitude residual: both remove it
        assert np.std((C - S - o)[0][core]) < 0.25 * np.std((C - S)[0][core])
    assert not np.allclose(outs[0], outs[1])       # and the weights were actually used


if __name__ == "__main__":
    p = f = 0
    for name in list(globals()):
        if name.startswith("test_"):
            try:
                globals()[name](); print("PASS", name); p += 1
            except AssertionError as e:
                print("FAIL", name, e); f += 1
    print(f"{p}/{p+f} passed")
