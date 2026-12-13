"""Night-sky superflat (Flat/superFlat.py) on synthetic frames.

Two bench sides (1A: 298 fibres; 1B: 300 with fibre 49 dead, so its rows are not fibre ids) in
all three channels. The twilight flat C_i = T_i W_i(lambda) is right in colour but wrong in level
by a known per-fibre scale s_i (a bench-side step and a fibre-to-fibre ripple, the same in every
channel, as a fibre's throughput is). Each frame is C_i s_i x (sky continuum + sky lines) x a
frame brightness, plus 0.5% pixel noise. Frames 0-2 are one field, 3-5 another.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from llamas_pyjamas.Flat import superFlat as sf
from llamas_pyjamas.Flat.fibreFlat import FFVER, _write_corrections_fits
from llamas_pyjamas.Utils.deadfibers import live_fibre_ids
from llamas_pyjamas.Utils.recipes import stamp_recipe

N_PIX = 1000
WAVE = {'blue': np.linspace(3700.0, 4800.0, N_PIX), 'green': np.linspace(5400.0, 6300.0, N_PIX),
        'red': np.linspace(7050.0, 9700.0, N_PIX)}
N_FIB = {'1A': 298, '1B': 300}
DEAD = {'1A': [], '1B': [49]}
FIELD_A, FIELD_B = (10.0, 0.0), (20.0, -5.0)
OBJECT = ('1A', 150)              # compact source, brighter in field A than in field B
SLIT_END = ('1B', range(290, 298))  # 15% more light than the twilight says, in every field


def physical(bs):
    return [f for f in range(N_FIB[bs]) if f not in DEAD[bs]]


def true_scale(bs, fid):
    s = (1.03 if bs == '1A' else 0.97) * (1 + 0.02 * np.sin(1.7 * fid))
    if bs == SLIT_END[0] and fid in SLIT_END[1]:
        s *= 1.15
    return s


def twilight_flat(bs, fid, c):
    x = (WAVE[c] - WAVE[c].mean()) / np.ptp(WAVE[c])
    return (0.8 + 0.4 * ((fid * 0.37) % 1)) * (1 + 0.2 * np.cos(fid) * x)


def sky(c):
    w = WAVE[c]
    s = 100.0 * (1 + 0.3 * (w - w.mean()) / np.ptp(w))
    for lam in np.arange(w[0] + 20, w[-1], 37.0):
        s = s + 300.0 * np.exp(-0.5 * ((w - lam) / 1.0) ** 2)
    return s


def write_twilight(tmp_path):
    corrections = {}
    for c in sf.CHANNELS:
        for bs in N_FIB:
            fids = np.array(physical(bs))
            corrections[f"{c}_{bs[0]}_{bs[1]}"] = {
                'fiber_ids': fids, 'channel': c, 'bench': bs[0], 'side': bs[1], 'n_ref': len(fids),
                'correction': np.array([twilight_flat(bs, f, c) for f in fids]),
                'wave': np.tile(WAVE[c], (len(fids), 1))}
    path = str(tmp_path / 'fibre_flat_corrections.fits')
    _write_corrections_fits(corrections, path, 'twilight',
                            header_extra={'FFVER': FFVER, **stamp_recipe({}, 'twilight')})
    return path


def extraction(seed, brightness, obj_excess=0.0):
    """One frame's wavelength-calibrated extraction (live rows, as correct_wavelengths gives)."""
    rng = np.random.default_rng(seed)
    objs, meta = [], []
    for c in sf.CHANNELS:
        for bs in N_FIB:
            rows = []
            for f in physical(bs):
                light = brightness * sky(c)
                if (bs, f) == OBJECT:
                    light = light + obj_excess * brightness * 100.0
                rows.append(twilight_flat(bs, f, c) * true_scale(bs, f) * light)
            counts = np.array(rows)
            counts *= 1 + 0.005 * rng.standard_normal(counts.shape)
            objs.append(SimpleNamespace(counts=counts, wave=np.tile(WAVE[c], (len(rows), 1)),
                                        dq=np.zeros(counts.shape, np.int16), dead_fibers=DEAD[bs]))
            meta.append({'channel': c, 'bench': bs[0], 'side': bs[1]})
    return {'extractions': objs, 'metadata': meta}


def frames(n_a=3, n_b=3, exptime=1800.0, obj=(0.3, 0.1)):
    out = []
    for i in range(n_a + n_b):
        in_a = i < n_a
        out.append({'name': f'LLAMAS_frame{i}_RSS.fits', 'exptime': exptime,
                    'pointing': FIELD_A if in_a else FIELD_B,
                    'load': (lambda i=i, in_a=in_a: extraction(
                        i, 1.0 + 0.1 * i, obj[0] if in_a else obj[1]))})
    return out


def scale_of(tables, c, bs, fid):
    t = tables[c]
    j = np.where((t['BENCHSIDE'] == bs) & (t['FIBER_ID'] == fid))[0][0]
    return {k: t[k][j] for k in sf.SCALE_COLUMNS}


def corrections(path):
    with fits.open(path) as h:
        return h[0].header.copy(), {e.header['EXTNAME']: np.array(e.data['CORRECTION'])
                                    for e in h[1:] if 'CHANNEL' in e.header}


def test_scale_recovered_and_split_into_bench_and_fibre_parts(tmp_path):
    corr = write_twilight(tmp_path)
    info = sf.run_superflat_stage(corr, frames(), {})
    assert info['source'] == 'run' and info['n_frames'] == 6 and info['n_fields'] == 2
    tables, hdr = sf.read_scale_file(info['scale_file'])
    assert hdr['SFLAT'] == 'run' and hdr['SFLATN'] == 6 and hdr['SFLATNF'] == 2
    for c in sf.CHANNELS:
        t = tables[c]
        truth = np.array([true_scale(b, f) for b, f in zip(t['BENCHSIDE'], t['FIBER_ID'])])
        truth /= np.median(truth)
        ok = ~t['FILLED']
        # fibres above the dead 1B fibre 49 included: rows were mapped to physical ids
        np.testing.assert_allclose(t['SCALE'][ok], truth[ok], rtol=3e-3)
        np.testing.assert_allclose(t['SCALE'], t['SCALE_BENCH'] * t['SCALE_FIBRE'], rtol=1e-12)
        assert np.median(t['SCALE']) == pytest.approx(1.0, abs=1e-12)
        for bs in N_FIB:
            sel = t['BENCHSIDE'] == bs
            assert np.median(t['SCALE_FIBRE'][sel]) == pytest.approx(1.0, abs=1e-12)
        assert ok.sum() > 0.97 * ok.size
    # the corrections file is now the twilight flat times s_i
    h, now = corrections(corr)
    _, twi = corrections(sf.twilight_corrections_path(corr))
    assert h['SFLAT'] == 'run' and h['SFLATN'] == 6 and h['SFLATNF'] == 2 and h['FFVER'] == FFVER
    t = tables['green']
    j = np.where(t['BENCHSIDE'] == '1B')[0]
    np.testing.assert_allclose(now['green_1_B'], twi['green_1_B'] * t['SCALE'][j][:, None])


def test_compact_object_that_differs_between_fields_stays_masked(tmp_path):
    info = sf.run_superflat_stage(write_twilight(tmp_path), frames(), {})
    for c in sf.CHANNELS:
        core = scale_of(info['tables'], c, *OBJECT)
        assert not core['RELEASED'] and core['FILLED'] and core['NFRAMES'] == 0
        # it takes its bench side's median, not the object's +10-30%
        assert core['SCALE'] == pytest.approx(core['SCALE_BENCH'], rel=1e-12)
        assert core['SCALE'] < 1.03 * core['SCALE_BENCH']
    # its IFU neighbours are masked too (grown by 1.5 fibre spacings)
    x, y = sf.fibre_positions(['1A'] * 298, range(298))
    d = np.hypot(x - x[OBJECT[1]], y - y[OBJECT[1]])
    nbr = np.where((d > 0) & (d < 1.2))[0]
    assert len(nbr) >= 4
    t = info['tables']['red']
    for f in nbr:
        bs_ = '1A'
        assert scale_of(info['tables'], 'red', bs_, int(f))['NFRAMES'] == 0
    assert t['FILLED'].sum() < 20


def test_slit_end_group_with_the_same_excess_in_both_fields_is_released(tmp_path):
    info = sf.run_superflat_stage(write_twilight(tmp_path), frames(), {})
    for c in sf.CHANNELS:
        t = info['tables'][c]
        truth = np.array([true_scale(b, f) for b, f in zip(t['BENCHSIDE'], t['FIBER_ID'])])
        truth /= np.median(truth)
        for fid in SLIT_END[1]:
            row = scale_of(info['tables'], c, SLIT_END[0], fid)
            assert row['RELEASED'] and not row['FILLED'] and row['NFRAMES'] == 6
            j = np.where((t['BENCHSIDE'] == SLIT_END[0]) & (t['FIBER_ID'] == fid))[0][0]
            assert row['SCALE'] == pytest.approx(truth[j], rel=3e-3)   # the 15% is corrected


def _check_fallback(tmp_path, case):
    corr = write_twilight(tmp_path)
    with open(corr, 'rb') as fh:
        before = fh.read()
    _, twi_before = corrections(corr)
    fr = {'one field': frames(6, 0), 'too few': frames(1, 1),
          'short': frames(exptime=600.0)}[case]
    info = sf.run_superflat_stage(corr, fr, {})
    assert info['source'] == 'none' and info['reason']
    h, after = corrections(corr)
    assert h['SFLAT'] == 'none' and h['SFLATN'] == 0 and 'SFLATWHY' in h
    for k in twi_before:
        np.testing.assert_array_equal(after[k], twi_before[k])
    with open(sf.twilight_corrections_path(corr), 'rb') as fh:
        assert fh.read() == before                      # the twilight-only copy, untouched
    tables, hdr = sf.read_scale_file(info['scale_file'])
    assert hdr['SFLAT'] == 'none'
    assert all(np.all(t['SCALE'] == 1.0) for t in tables.values())
    return info


def test_one_field_gives_the_twilight_flat(tmp_path):
    info = _check_fallback(tmp_path, 'one field')
    assert '1 field' in info['reason']


def test_too_few_frames_gives_the_twilight_flat(tmp_path):
    _check_fallback(tmp_path, 'too few')


def test_short_frames_are_not_eligible(tmp_path):
    info = _check_fallback(tmp_path, 'short')
    assert info['reason'].startswith('0 frame')


def test_off_gives_the_twilight_flat_without_measuring(tmp_path):
    corr = write_twilight(tmp_path)
    fr = frames()
    for f in fr:
        f['load'] = lambda: (_ for _ in ()).throw(AssertionError('measured with superflat = off'))
    info = sf.run_superflat_stage(corr, fr, {'superflat': 'off'})
    assert info['source'] == 'none' and info['reason'] == 'superflat = off'
    assert corrections(corr)[0]['SFLAT'] == 'none'


def test_applying_the_stage_twice_gives_the_same_corrections(tmp_path):
    corr = write_twilight(tmp_path)
    sf.run_superflat_stage(corr, frames(), {})
    _, first = corrections(corr)
    sf.run_superflat_stage(corr, frames(), {})        # starts from the twilight copy again
    _, second = corrections(corr)
    _, twi = corrections(sf.twilight_corrections_path(corr))
    for k in first:
        np.testing.assert_array_equal(second[k], first[k])
    assert any(not np.allclose(first[k], twi[k]) for k in first)


def test_sky_lines_are_masked_by_wavelength():
    c = 'green'
    w = np.tile(WAVE[c], (50, 1))
    vals = np.tile(sky(c), (50, 1))
    lines = sf.sky_line_pixels(vals, w, c)
    centres = np.arange(WAVE[c][0] + 20, WAVE[c][-1], 37.0)
    near = np.min(np.abs(WAVE[c][:, None] - centres[None, :]), axis=1)
    lo, hi = sf.CLEAN_WINDOWS[c]
    inside = (WAVE[c] >= lo) & (WAVE[c] <= hi)       # the mask is built around the window
    assert np.all(lines[:, inside & (near < 2.5)])     # line cores and +-LINE_PAD
    assert not np.any(lines[:, near > 7.0])            # continuum between lines kept


def test_levels_divide_by_the_twilight_flat():
    c = 'red'
    corr = np.array([twilight_flat('1A', f, c) for f in range(40)])
    counts = corr * np.arange(1, 41)[:, None] * sky(c)
    level, noise = sf.fibre_levels(counts, np.tile(WAVE[c], (40, 1)), np.zeros(counts.shape, bool),
                                   corr, c)
    np.testing.assert_allclose(level / level[0], np.arange(1, 41), rtol=1e-6)
    assert np.all(np.isfinite(noise))


def test_fields_are_grouped_by_pointing():
    p0, near, far = (30.0, -10.0), (30.0 + 5 / 3600, -10.0), (30.0, -10.0 + 20 / 3600)
    assert sf.group_fields([p0, near, far, None, p0]) == [0, 0, 1, 2, 0]


def _rss_and_flat(tmp_path):
    """Base green RSS (1A, 1B x 30 fibres) and its twilight corrections, CHANNEL-labelled."""
    from llamas_pyjamas.Tests.test_fibre_flat_fixes import _corrections, _rss_divided_by
    tp = np.random.default_rng(3).uniform(0.8, 1.2, 60)
    base, sky_ = _rss_divided_by(tmp_path, tp, tp)
    corr = _corrections(tmp_path, tp)
    with fits.open(corr, mode='update') as h:
        for e in h[1:]:
            _, bench, side = e.header['EXTNAME'].split('_')
            e.header['CHANNEL'], e.header['BENCH'], e.header['SIDE'] = 'green', bench, side
    return base, sky_, corr


def test_ff_product_carries_the_superflat_and_divides_by_it(tmp_path):
    from llamas_pyjamas.Flat.fibreFlat import apply_fibre_flat_to_rss, assess_fibre_flat
    base, sky_, corr = _rss_and_flat(tmp_path)
    keys, _ = sf.load_corrections(corr)
    tables = sf.unit_tables(keys)
    s = 1 + 0.05 * np.sin(np.arange(60))
    tables['green']['SCALE'] = s
    sf.finalise_corrections(corr, tables, 'run', frames=['a', 'b', 'c'], fields=[0, 0, 1])
    out = apply_fibre_flat_to_rss(base, corr, str(tmp_path / 'x_RSS_green_FF.fits'))
    with fits.open(out) as h:
        assert h[0].header['SFLAT'] == 'run' and h[0].header['SFLATN'] == 3
        assert h[0].header['SFLATNF'] == 2 and h[0].header['FFVER'] == FFVER
        np.testing.assert_allclose(h['SKYSUB'].data, np.tile(sky_, (60, 1)) / s[:, None],
                                   rtol=1e-5)
    lines, warns, report = assess_fibre_flat(corr, [out])
    assert any('superflat from 3 frames in 2 fields' in ln for ln in lines)
    assert not any('superflat' in w for w in warns) and 'superflat 3 frames/2 fields' in report


def test_missing_superflat_is_a_warning_in_the_report(tmp_path):
    from llamas_pyjamas.Flat.fibreFlat import apply_fibre_flat_to_rss, assess_fibre_flat
    base, _, corr = _rss_and_flat(tmp_path)
    sf.finalise_corrections(corr, None, 'none', reason='1 frame(s) >= 900 s in 1 field(s)')
    out = apply_fibre_flat_to_rss(base, corr, str(tmp_path / 'x_RSS_green_FF.fits'))
    assert fits.getheader(out)['SFLAT'] == 'none'
    _, warns, report = assess_fibre_flat(corr, [out])
    assert any('No night-sky superflat (1 frame' in w for w in warns) and 'no superflat' in report
    sf.finalise_corrections(corr, None, 'none', reason='superflat = off')
    _, warns, report = assess_fibre_flat(corr, [out])
    assert not any('superflat' in w for w in warns) and 'no superflat (off)' in report


# --- reduce.py wiring -------------------------------------------------------------------

def _science_pairs(tmp_path, monkeypatch, n_a=3, n_b=3):
    """(pkl, science FITS) pairs whose headers give the frame's pointing and exposure, with
    reduce.correct_wavelengths returning the synthetic extraction of each pickle."""
    import llamas_pyjamas.reduce as reduce_mod
    pairs, by_pkl = [], {}
    for i, f in enumerate(frames(n_a, n_b)):
        orig = str(tmp_path / f'LLAMAS_frame{i}.fits')
        hdr = fits.Header({'RA': f['pointing'][0], 'DEC': f['pointing'][1], 'EXPTIME': 1800.0})
        fits.PrimaryHDU(header=hdr).writeto(orig)
        pkl = str(tmp_path / f'LLAMAS_frame{i}_extract.pkl')
        by_pkl[pkl] = f['load']
        pairs.append((pkl, orig))
    monkeypatch.setattr(reduce_mod, 'correct_wavelengths',
                        lambda pkl, soln=None: (by_pkl[pkl](), fits.Header()))
    return pairs


def test_reduce_stage_builds_the_superflat_from_the_science_frames(tmp_path, monkeypatch):
    from llamas_pyjamas.reduce import recipe_matrix, stale_products, superflat_stage
    corr = write_twilight(tmp_path)
    msg = superflat_stage({}, corr, _science_pairs(tmp_path, monkeypatch))
    assert 'built from 6 frames in 2 fields' in msg
    assert sf.superflat_state(corr) == 'run'
    rows = {name: why for name, _, why in recipe_matrix(str(tmp_path), str(tmp_path),
                                                        str(tmp_path))}
    assert sf.SCALE_FILE in rows and rows[sf.SCALE_FILE] is None
    assert not [p for p, _ in stale_products(str(tmp_path), str(tmp_path))
                if p.endswith(sf.SCALE_FILE)]
    with fits.open(tmp_path / sf.SCALE_FILE, mode='update') as h:
        h[0].header['FFVER'] = FFVER - 1
    assert [why for p, why in stale_products(str(tmp_path), str(tmp_path))
            if p.endswith(sf.SCALE_FILE)] == [f"superflat for FFVER {FFVER - 1}, now {FFVER}"]


def test_resumed_run_reuses_the_superflat_and_never_adds_one_silently(tmp_path, monkeypatch):
    from llamas_pyjamas.reduce import superflat_stage
    pairs = _science_pairs(tmp_path, monkeypatch)
    corr = write_twilight(tmp_path)
    # base RSS of 2 frames exist, made with the twilight-only flat: no superflat is added
    msg = superflat_stage({}, corr, pairs[2:], n_done=2)
    assert 'clobber' in msg and sf.superflat_state(corr) is None
    # base RSS exist and the flat already holds the superflat: reused untouched
    superflat_stage({}, corr, pairs)
    with open(corr, 'rb') as fh:
        before = fh.read()
    msg = superflat_stage({}, corr, pairs[2:], n_done=2)
    assert msg.startswith('RESUME') and sf.superflat_state(corr) == 'run'
    with open(corr, 'rb') as fh:
        assert fh.read() == before


def test_reduce_stage_failure_keeps_the_twilight_levels(tmp_path, monkeypatch):
    import llamas_pyjamas.reduce as reduce_mod
    corr = write_twilight(tmp_path)
    _, twi = corrections(corr)
    pairs = _science_pairs(tmp_path, monkeypatch)

    def broken(*a, **k):
        raise RuntimeError('boom')
    monkeypatch.setattr(sf, 'build_superflat', broken)
    msg = reduce_mod.superflat_stage({}, corr, pairs)
    assert 'failed' in msg
    h, now = corrections(corr)
    assert h['SFLAT'] == 'none' and 'boom' in h['SFLATWHY']
    for k in twi:
        np.testing.assert_array_equal(now[k], twi[k])


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        sf.superflat_settings({'superflat': 'sometimes'})
    with pytest.raises(ValueError):
        sf.superflat_settings({'superflat_min_exptime': 'long'})
    assert sf.superflat_settings({}) == ('auto', sf.MIN_EXPTIME)
    assert sf.superflat_settings({'superflat': False})[0] == 'off'
