"""Tests for the fixed bad-fibre table (File/llamasRSS.py: bad_fibre_table, apply_bad_fibre_table)."""
import os
import tempfile

import numpy as np
import pytest
from astropy.io import fits

from llamas_pyjamas.File.llamasRSS import (MASK_BAD_FIBRE, MASK_INFO_BITS, apply_bad_fibre_table,
                                           bad_fibre_table, bad_pixel_mask_arrays)


def _rss(path, channel='green'):
    bench = np.array(['1A'] * 5 + ['2B'] * 5)
    fid = np.r_[np.arange(5), np.arange(5)]
    mask = np.zeros((10, 8), np.int16)
    mask[7, :] = 1                                    # an informational bit already set
    cols = [fits.Column('FIBER_ID', 'J', array=fid), fits.Column('BENCHSIDE', '10A', array=bench)]
    hl = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((10, 8), np.float32), name='SKYSUB'),
                       fits.ImageHDU(mask, name='MASK'),
                       fits.BinTableHDU.from_columns(cols, name='FIBERMAP')])
    hl[0].header['CHANNEL'] = channel
    hl.writeto(path)


def test_table_parsing():
    assert bad_fibre_table({})[('green', '2B')][:3] == (0, 1, 11)
    assert len(bad_fibre_table({})[('green', '2B')]) == 15
    assert bad_fibre_table({'bad_fibres': 'none'}) == {}
    t = bad_fibre_table({'bad_fibres': 'green:2b:3,1; red:1A:4'})
    assert t == {('green', '2B'): (1, 3), ('red', '1A'): (4,)}
    # reduce.py's config parser hands comma-separated values over as lists
    assert bad_fibre_table({'bad_fibres': ['green:2B:3', '1']}) == {('green', '2B'): (1, 3)}
    assert bad_fibre_table({'bad_fibres': False}) == {}
    with pytest.raises(ValueError):
        bad_fibre_table({'bad_fibres': 'green:3,1'})


def test_apply_masks_only_matching_rows_and_channel():
    with tempfile.TemporaryDirectory() as d:
        g, r = os.path.join(d, 'g.fits'), os.path.join(d, 'r.fits')
        _rss(g, 'green')
        _rss(r, 'red')
        table = {('green', '2B'): (1, 2)}
        assert apply_bad_fibre_table(g, table) == 2
        assert apply_bad_fibre_table(r, table) == 0
        with fits.open(g) as h:
            m = h['MASK'].data
            assert np.all(m[[6, 7]] & MASK_BAD_FIBRE)
            assert np.all(m[7] & 1)                    # existing bits kept
            assert not np.any(np.delete(m, [6, 7], axis=0) & MASK_BAD_FIBRE)
            assert h[0].header['BADFIBN'] == 2
            bad = bad_pixel_mask_arrays(mask=m)
            assert bad[[6, 7]].all() and not bad[[0, 5, 8]].any()
        assert not (int(MASK_BAD_FIBRE) & int(MASK_INFO_BITS))
