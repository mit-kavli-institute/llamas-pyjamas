"""The Horne extraction's ERROR follows its own weights.

For F = sum(w f) / sum(w P) with w = P/V, a per-pixel noise B that is the same in every
aperture pixel (read noise, dark shot noise) adds B * sum(w^2) / sum(w P)^2 = B * A_eff, with
A_eff ~ 1/sum(P^2) (~3.5 px for a sigma = 1 px Gaussian), not the 5 px boxcar width; the
source's own shot noise adds (F/g) * sum(w^2 P) / sum(w P)^2. Monte Carlo: the scatter of the
extracted counts over many columns must match the reported error, at the read/dark-noise limit
(where the old 5 px aperture over-estimated the variance by ~40%) and at high signal.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas

NX, NY, YC, SIG = 4000, 21, 10.0, 1.0


def _trace():
    rows = np.arange(NY)[:, None]
    prof = np.where(np.abs(rows - YC) <= 6, np.exp(-0.5 * ((rows - YC) / SIG) ** 2), 0.0)
    prof = prof * np.ones((1, NX))
    prof /= prof.sum(axis=0, keepdims=True)
    tr = SimpleNamespace(bench='1', side='A', channel='blue', nfibers=1, naxis1=NX, naxis2=NY,
                         fiberimg=np.where(prof > 0, 0, -1), profimg=prof,
                         traces=np.full((1, NX), YC), fitsfile='s.fits')
    return tr, prof


def _run(signal, dark_dn, rn_e, seed=1):
    tr, prof = _trace()
    rng = np.random.default_rng(seed)
    src = signal * prof                                   # DN, gain 1
    # dark already subtracted: its shot noise (and the read noise) remain in the frame
    var = src + dark_dn + rn_e ** 2
    frame = src + rng.normal(size=src.shape) * np.sqrt(var)
    hdr = {'GAIN': 1.0, 'RDNOISE': rn_e, 'COLOR': 'blue', 'BENCH': '1', 'SIDE': 'A'}
    dark = np.full(src.shape, float(dark_dn))
    ex = ExtractLlamas(tr, frame, hdr, method='horne', dark=dark, dark_noise=0.0)
    inner = slice(20, NX - 20)                            # away from the smoothing edges
    return ex.counts[0, inner], ex.counts_err[0, inner], prof


def _check_scatter(signal, dark_dn, rn_e):
    counts, err, _ = _run(signal, dark_dn, rn_e)
    ratio = np.std(counts) / np.median(err)
    assert abs(ratio - 1.0) < 0.04, ratio


def test_reported_error_matches_the_scatter_dark_limited():
    _check_scatter(20.0, 70.0, 2.4)          # blue-like sky, dark-limited


def test_reported_error_matches_the_scatter_shot_limited():
    _check_scatter(5000.0, 15.0, 2.4)        # bright line, source shot noise dominates


def test_dark_limited_aperture_is_the_weighted_one_not_the_boxcar():
    counts, err, prof = _run(0.0, 70.0, 2.4)
    a_ana = 1.0 / np.sum(prof[:, 0] ** 2)                 # uniform weights at zero signal
    assert 3.3 < a_ana < 3.7
    expect = np.sqrt(a_ana * (70.0 + 2.4 ** 2))
    assert np.median(err) == pytest.approx(expect, rel=0.01)
    # the old boxcar-width (5 px) error would be ~19% too large
    assert np.sqrt(5.0 * (70.0 + 2.4 ** 2)) / np.std(counts) > 1.15
