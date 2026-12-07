"""
llamas_pyjamas.Utils.instrumentRegister
=======================================
Read LUT/instrument_register.yaml and pick the calibration product valid for a
given observation date.

    entry = select_product('reference_arc', '2026-10-01T03:25:08')
    path = product_path(entry)          # absolute path under LUT/

An entry is valid for DATE-OBS t when valid_from <= t < valid_to (UT dates;
null = open-ended). Entries whose status is 'planned' or whose file is missing
are skipped, so the pipeline never selects a product that has not been built.
"""

import os
from datetime import date, datetime

import yaml

from llamas_pyjamas.config import LUT_DIR

REGISTER_FILE = os.path.join(LUT_DIR, 'instrument_register.yaml')


def load_register(path=REGISTER_FILE):
    with open(path) as f:
        return yaml.safe_load(f)


def _as_date(value):
    """'YYYY-MM-DD', a DATE-OBS 'YYYY-MM-DDThh:mm:ss[.s]', a date/datetime, or None."""
    if value is None or value == '':
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value).strip()[:10], '%Y-%m-%d').date()


def product_path(entry):
    """Absolute path of a register entry's git file (relative paths are under LUT/)."""
    f = entry['file']
    return f if os.path.isabs(f) else os.path.join(LUT_DIR, f)


def select_product(kind, date_obs, register=None, require_file=True):
    """The register entry of `kind` valid on `date_obs`, or None.

    Args:
        kind: products key, e.g. 'reference_arc'.
        date_obs: DATE-OBS string, 'YYYY-MM-DD', or a date.
        register: an already-loaded register (default: read REGISTER_FILE).
        require_file: skip entries whose git file does not exist (and 'planned' ones).
    Raises:
        ValueError if more than one usable entry is valid on that date (a register error).
    """
    reg = register or load_register()
    t = _as_date(date_obs)
    hits = []
    for e in (reg.get('products') or {}).get(kind) or []:
        if require_file and (e.get('status') == 'planned'
                             or not os.path.exists(product_path(e))):
            continue
        lo, hi = _as_date(e.get('valid_from')), _as_date(e.get('valid_to'))
        if (lo is None or t >= lo) and (hi is None or t < hi):
            hits.append(e)
    if len(hits) > 1:
        raise ValueError(f"instrument register: {len(hits)} '{kind}' entries valid on {t}: "
                         f"{[h.get('id', h['file']) for h in hits]}")
    return hits[0] if hits else None
