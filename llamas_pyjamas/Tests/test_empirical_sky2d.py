"""Empirical multi-dither 2D sky: a source fibre must get the same sky as its blank neighbours.

Regression for the flux loss on ut20260930_01 (red): the dithers were combined at their native sky
level and the blank dithers chosen on raw brightness, so a fibre whose source sat in the faint-sky
frames took its sky from the bright-sky ones and was over-subtracted.
"""
import numpy as np

from llamas_pyjamas.Combine.empiricalSky2D import build_camera_2d_sky

LEVELS = np.array([286, 288, 260, 237, 226, 249, 377], float) / 250.0   # sky level per dither
NFIB, ROWS, GAP, NX = 10, 4, 2, 200


def _field(sources):
    """7 dithers of one detector: fixed per-pixel sky pattern x a level per dither, plus sources.

    sources: {fibre: (dithers on source, added counts)}. Returns stack, fiberimg, pattern."""
    rng = np.random.default_rng(1)
    ny = NFIB * (ROWS + GAP)
    fiberimg = np.full((ny, NX), -1, int)
    for f in range(NFIB):
        fiberimg[f * (ROWS + GAP):f * (ROWS + GAP) + ROWS] = f
    pattern = 100.0 * (1.0 + 0.2 * rng.random((ny, NX)))            # per-pixel optics footprint
    pattern[:, 60:63] *= 6.0                                        # a sky line
    pattern[fiberimg < 0] *= 0.1                                    # gaps: scattered light only
    stack = pattern[None] * LEVELS[:, None, None] + rng.normal(0, 0.2, (LEVELS.size, ny, NX))
    for f, (dith, amp) in sources.items():
        for d in dith:
            stack[d][fiberimg == f] += amp
    return stack, fiberimg, pattern


def test_source_fibre_gets_the_sky_of_its_frame():
    # fibre 3: source in two of the faint-sky dithers; fibre 6: source in a bright-sky dither
    stack, fiberimg, pattern = _field({3: ((3, 4), 50.0), 6: ((0,), 50.0)})
    emp, nblank, _S = build_camera_2d_sky(stack, fiberimg)
    assert np.all(nblank >= 3)
    for t in range(LEVELS.size):
        truth = pattern * LEVELS[t]
        for f in (2, 3, 6):                                          # a blank fibre and both source fibres
            px = fiberimg == f
            err = np.median(emp[t][px] - truth[px])
            assert abs(err) < 0.5, (t, f, err)                       # sky level ~250: within 0.2%


def test_source_flux_is_kept():
    stack, fiberimg, _pattern = _field({3: ((3, 4), 50.0)})
    emp, _nblank, _S = build_camera_2d_sky(stack, fiberimg)
    px = fiberimg == 3
    for t in (3, 4):
        assert abs(np.median((stack[t] - emp[t])[px]) - 50.0) < 1.0
    for t in (0, 1, 2, 5, 6):                                        # off source: nothing left
        assert abs(np.median((stack[t] - emp[t])[px])) < 0.5


def test_blank_fibres_use_every_dither():
    # a fixed number of the faintest dithers left a different selection offset in each fibre
    # (1.5 ADU fixed pattern on ut20260930_01 red); a blank fibre must use all of them
    stack, fiberimg, _pattern = _field({3: ((3, 4), 50.0)})
    _emp, nblank, _S = build_camera_2d_sky(stack, fiberimg)
    blank = [f for f in range(NFIB) if f != 3]
    assert np.all(nblank[blank] == LEVELS.size), nblank
    assert nblank[3] == LEVELS.size - 2                              # the two dithers on source dropped


if __name__ == '__main__':
    import sys
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    bad = 0
    for k, v in fns:
        try:
            v()
            print('PASS', k)
        except Exception as exc:                                     # noqa: BLE001
            bad += 1
            print('FAIL', k, exc)
    print(bad, 'failed')
    sys.exit(1 if bad else 0)
