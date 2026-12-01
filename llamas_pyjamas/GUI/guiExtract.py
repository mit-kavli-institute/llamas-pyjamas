from   astropy.io import fits
import scipy
import numpy as np
import os
from datetime import datetime
from   matplotlib import pyplot as plt
from   pypeit.core.arc import detect_peaks
from   pypeit.core import pydl
import pickle, cloudpickle
import logging
import argparse, glob
import ray, multiprocessing, psutil
from llamas_pyjamas.Utils.rayManager import init_ray
import traceback

from pathlib import Path

import llamas_pyjamas
from llamas_pyjamas.config import BASE_DIR, OUTPUT_DIR, DATA_DIR, CALIB_DIR, BIAS_DIR
from llamas_pyjamas.Trace.traceLlamasMaster import _grab_bias_hdu, TraceRay
import llamas_pyjamas.Trace.traceLlamasMaster as traceLlamasMaster
import sys
sys.modules['traceLlamasMaster'] = traceLlamasMaster

from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas, save_extractions, load_extractions
from llamas_pyjamas.Image.WhiteLightModule import WhiteLight, WhiteLightFits, WhiteLightQuickLook
import time

from llamas_pyjamas.File.llamasIO import process_fits_by_color
from llamas_pyjamas.File.llamasRSS import MASK_CR_MISSING, MASK_CR_PARTIAL
from llamas_pyjamas.DataModel.validate import get_placeholder_extension_indices, validate_for_gui
from llamas_pyjamas.Bias import (BiasNotFoundError, BiasReadModeError, generate_fallback_bias_hdu,
                                 camera_of_header, verify_camera_hdu)
from llamas_pyjamas.Bias.biasChecking import (EDGE_BLOCK_COLUMNS, build_interfibre_mask,
                                              build_topbottom_stripe_mask,
                                              edge_block_curvature, edge_linear_model,
                                              measure_edge_dc_offset,
                                              measure_edge_linear)
from llamas_pyjamas.Masking.cosmicLlamas import (clean_cosmic_rays, cosmic_ray_enabled,
                                                 save_cosmic_ray_masks, stamp_cosmic_rays)
from llamas_pyjamas.Masking.cosmicLlamas import default_settings as default_cr_settings
from llamas_pyjamas.Bias.darkLlamas import (cosmic_ray_inputs, load_master_dark_camera,
                                            noise_factor)
from llamas_pyjamas.Utils.recipes import (EXTRACT_METHODS, cosmic_rays_for, normalise_method,
                                          stamp_recipe, write_recipe_sidecar)

# Set up logging
logger = logging.getLogger(__name__)



####################################################################################

def ExtractLlamasCube(infits, tracefits, optimal=True):

    assert infits.endswith('.fits'), 'File must be a .fits file'
    # hdu = fits.open(infits)
    hdu, _ = process_fits_by_color(infits)

    # Find the trace files
    basefile = os.path.basename(tracefits).split('.fits')[0]
    trace_files = glob.glob(os.path.join(OUTPUT_DIR, f'{basefile}*traces.pkl'))
    extraction_file = os.path.splitext(os.path.basename(infits))[0] + '_extract.pkl'

    if len(trace_files) == 0:
        logger.error("No trace files found for the indicated file root!")
        return None
    
    hdu_trace_pairs = match_hdu_to_traces(hdu, trace_files)
    logger.debug(f"HDU trace pairs: {hdu_trace_pairs}")

    extraction_list = []

    logger.info(f"Saving extractions to {extraction_file}")

    counter = 1
    for hdu_index, file in hdu_trace_pairs:

        logger.debug(f"Extracting extension number {counter} of 24")
        hdr = hdu[hdu_index].header 
        bias = np.nanmedian(hdu[hdu_index].data.astype(float))  
        
        try:
            with open(file, mode='rb') as f:
                tracer = pickle.load(f)
    
            extraction = ExtractLlamas(tracer, hdu[hdu_index].data.astype(float)-bias, hdu[hdu_index].header)
            extraction_list.append(extraction)
            
        except Exception as e:
            logger.error(f"Error extracting trace from {file}")
            logger.error(traceback.format_exc())
        counter += 1
        
    logger.debug(f'Extraction list = {extraction_list}')        
    filename = save_extractions(extraction_list, savefile=extraction_file)
    logger.info(f'extraction saved filename = {filename}')

    return None


def get_trace_file(channel, bench, side, trace_dir):
    """
    Find trace file for specific camera configuration.

    Args:
        channel: Color channel (red/green/blue)
        bench: Bench number
        side: Side letter (A/B)
        trace_dir: Directory containing trace files

    Returns:
        str: Path to trace file

    Raises:
        FileNotFoundError: If trace file not found
    """
    # Standard trace file naming: LLAMAS_master_{channel}_{bench}_{side}_traces.pkl
    trace_filename = f'LLAMAS_master_{channel.lower()}_{bench}_{side}_traces.pkl'
    trace_path = os.path.join(trace_dir, trace_filename)

    if os.path.exists(trace_path):
        return trace_path

    # Try alternate naming without "master"
    alt_filename = f'LLAMAS_{channel.lower()}_{bench}_{side}_traces.pkl'
    alt_path = os.path.join(trace_dir, alt_filename)

    if os.path.exists(alt_path):
        return alt_path

    raise FileNotFoundError(
        f"Trace file not found for {channel}{bench}{side} in {trace_dir}\n"
        f"  Tried: {trace_filename}, {alt_filename}"
    )


def match_hdu_to_traces(hdu_list, trace_files, start_idx=1):
    """Match HDU extensions to their corresponding trace files"""
    matches = []

    # Skip primary HDU (index 0)
    #### need to be super careful with this starting index
    for idx in range(start_idx, len(hdu_list)):

        header = hdu_list[idx].header

        # Get color and benchside from header
        if 'COLOR' in header:
            color = header['COLOR'].lower()
            bench = header['BENCH']
            side = header['SIDE']
        else:
            camname = header['CAM_NAME']
            color = camname.split('_')[1].lower()
            bench = camname.split('_')[0][0]
            side = camname.split('_')[0][1]

        benchside = f"{bench}{side}"
        pattern = f"{color}_{bench}_{side}_traces"

        # Find matching trace file
        matching_trace = next(
            (tf for tf in trace_files
             if pattern in os.path.basename(tf)),
            None
        )
        print(f'HDU {idx}: Looking for pattern "{pattern}" -> {os.path.basename(matching_trace) if matching_trace else "NOT FOUND"}')
        if matching_trace:
            matches.append((idx, matching_trace))
        else:
            logger.warning(f"No matching trace found for HDU {idx}: {color} {benchside}, pattern: {pattern}")
            print(f"  Available trace files: {[os.path.basename(tf) for tf in trace_files]}")

    return matches

def _load_unillum_mask(mask_dir, bench, side, color, shape):
    """Load the per-camera flat-derived unilluminated mask extension, or None.

    Looks for ``unillum_mask.fits`` in ``mask_dir`` (written by the flat stage)
    and returns the boolean 2-D mask whose BENCH/SIDE/COLOR match this detector.
    """
    if not mask_dir:
        return None
    path = os.path.join(mask_dir, 'unillum_mask.fits')
    if not os.path.exists(path):
        return None
    try:
        with fits.open(path) as hml:
            for h in hml[1:]:
                hh = h.header
                if (str(hh.get('BENCH', '')).strip() == str(bench)
                        and str(hh.get('SIDE', '')).strip().upper() == str(side).upper()
                        and str(hh.get('COLOR', '')).strip().lower() == str(color).lower()):
                    if h.data is None:
                        return None
                    m = np.asarray(h.data).astype(bool)
                    return m if m.shape == tuple(shape) else None
    except Exception as exc:
        logger.warning(f"_load_unillum_mask: failed to read {path}: {exc}")
    return None


def _edge_block_columns(header, bench, side, color, edge_bias):
    """Unlit columns to use for the edge-bias curvature on this extension, or None.

    The block (``biasChecking.EDGE_BLOCK_COLUMNS``; green only so far) is used when
    ``edge_bias['block']`` is on and either

    * a master dark was subtracted (``DARKSUB``), so the block holds only bias; or
    * the camera is listed in ``edge_bias['block_nodark']`` (default green 1A, whose bias
      structure is purely row-wise) and the frame is not a calibration frame.

    Without a dark the other cameras' blocks also carry dark glow that varies in x, which
    must not be removed as bias. Calibration frames (flats, twilights, arcs) are never
    used: the dichroic roll-off puts light in the block.
    """
    eb = edge_bias or {}
    color = str(color).lower()
    if not eb.get('block', True) or color not in EDGE_BLOCK_COLUMNS:
        return None
    if header.get('DARKSUB', False) is True:
        return EDGE_BLOCK_COLUMNS[color]
    why = str(header.get('DARKWHY', '')).strip().lower()
    nodark = {str(c).strip().lower() for c in eb.get('block_nodark', ('green1A',))}
    if f'{color}{bench}{str(side).upper()}'.lower() in nodark and why and why != 'calibration frame':
        return EDGE_BLOCK_COLUMNS[color]
    return None


def _apply_edge_bias(data, tracer, header, bench, side, color, edge_bias):
    """Measure and subtract a per-extension DC offset from unilluminated pixels.

    Runs *after* master-bias subtraction so it captures the residual nightly DC
    drift the static master bias misses. The mask is the top/bottom stripes
    outside the fibre stack (always), optionally unioned with a flat-derived
    per-pixel dark mask (Tier 2). Writes EDGE* header keywords and returns
    ``(corrected_data, stats_dict)``. The ``stats_dict`` also carries the
    stripes-only and stripes+flat candidate levels for QA comparison.
    """
    eb = edge_bias or {}
    dmin = float(eb.get('min_distance', 20.0))
    min_px = int(eb.get('min_pixels', 500))
    stats = {'edge_dc': 0.0, 'edge_npix': 0, 'edge_dmin': dmin, 'edge_src': 'disabled',
             'level_stripes': float('nan'), 'level_combined': float('nan'),
             'edge_bottom': float('nan'), 'edge_top': float('nan'),
             'edge_slope': float('nan'),
             'bench': bench, 'side': side, 'color': color}

    # Guard against double application: bias-first preprocessing (biasFirst.py)
    # already measured and subtracted the edge DC and stamped EDGEDC/EDGESRC.
    if 'EDGEDC' in header and str(header.get('EDGESRC', '')) not in ('', 'disabled'):
        stats.update(edge_dc=float(header.get('EDGEDC', 0.0)),
                     edge_npix=int(header.get('EDGENPIX', 0)),
                     edge_src='pre-applied',
                     edge_bottom=float(header.get('EDGEBOT', float('nan'))),
                     edge_top=float(header.get('EDGETOP', float('nan'))),
                     edge_slope=float(header.get('EDGESLP', float('nan'))))
        logger.info(f"Edge-bias {bench}{side} {color}: already applied upstream "
                    f"(EDGEDC={header.get('EDGEDC', 0.0):.2f} DN) — skipping")
        return data, stats

    if not eb.get('enabled', True):
        header['EDGEDC']   = (0.0, 'Edge-bias DC offset subtracted (DN)')
        header['EDGENPIX'] = (0, 'Edge-bias mask pixel count')
        header['EDGEDMIN'] = (dmin, 'Edge-bias min distance from fibre (px)')
        header['EDGESRC']  = ('disabled', 'Edge-bias mask source')
        return data, stats

    stripe_mask = build_topbottom_stripe_mask(tracer, data.shape, min_distance=dmin)
    lvl_s, n_s, st_s = measure_edge_dc_offset(data, stripe_mask, min_pixels=min_px)
    stats['level_stripes'] = lvl_s if st_s == 'ok' else float('nan')

    # Linear mode (default): bottom and top stripes measured separately and the bias
    # removed as a ramp in y. Falls back to the single DC level when either stripe is
    # too small.
    if str(eb.get('mode', 'linear')).lower() == 'linear' and st_s == 'ok':
        fit = measure_edge_linear(data, stripe_mask, min_pixels=min_px)
        if fit['status'] == 'ok':
            ramp = edge_linear_model(fit, data.shape[0])
            src = 'stripes-linear'
            curv_pp = 0.0
            block = _edge_block_columns(header, bench, side, color, eb)
            if block is not None:
                curv = edge_block_curvature(data, fit, block)
                ramp = ramp + curv
                curv_pp = float(np.ptp(curv))
                src = 'stripes+block'
            corrected = data - ramp[:, None]
            edge_dc = float(ramp.mean())
            slope = float(fit['top'] - fit['bottom'])
            stats.update(edge_dc=edge_dc, edge_npix=int(n_s), edge_src=src,
                         edge_bottom=fit['bottom'], edge_top=fit['top'], edge_slope=slope)
            header['EDGEDC']   = (edge_dc, 'Edge-bias mean level subtracted (DN)')
            header['EDGENPIX'] = (int(n_s), 'Edge-bias mask pixel count')
            header['EDGEDMIN'] = (dmin, 'Edge-bias min distance from fibre (px)')
            header['EDGESRC']  = (src, 'Edge-bias mask source')
            if block is not None:
                header['EDGEBLK']  = (f'{block[0]}-{block[1]}',
                                      'Edge-bias unlit block columns (pipeline x)')
                header['EDGECURV'] = (curv_pp, 'Edge-bias block curvature peak-to-peak (DN)')
            header['EDGEBOT']  = (fit['bottom'], 'Edge-bias bottom-stripe level (DN)')
            header['EDGETOP']  = (fit['top'], 'Edge-bias top-stripe level (DN)')
            header['EDGEYB']   = (fit['y_bottom'], 'Edge-bias bottom-stripe row')
            header['EDGEYT']   = (fit['y_top'], 'Edge-bias top-stripe row')
            header['EDGESLP']  = (slope, 'Edge-bias top minus bottom (DN)')
            logger.info(f"Edge-bias {bench}{side} {color}: subtracted linear ramp "
                        f"{fit['bottom']:.2f} -> {fit['top']:.2f} DN (rows "
                        f"{fit['y_bottom']:.0f} -> {fit['y_top']:.0f})"
                        + (f" + block curvature {curv_pp:.2f} DN p-p" if block else ""))
            return corrected, stats
        logger.info(f"Edge-bias {bench}{side} {color}: linear fit unavailable "
                    f"(bottom n={fit['n_bottom']}, top n={fit['n_top']}); using single DC")

    chosen_lvl, chosen_n, chosen_st, src = lvl_s, n_s, st_s, 'stripes'

    # Tier 2: optionally union with the flat-derived L/R dark zones.
    if eb.get('use_flat_mask', False):
        flat_mask = _load_unillum_mask(eb.get('flat_mask_dir'), bench, side, color, data.shape)
        if (flat_mask is not None and hasattr(tracer, 'fiberimg')
                and tracer.fiberimg is not None):
            onfib = tracer.fiberimg >= 0
            combined = stripe_mask | (onfib & flat_mask)
            lvl_c, n_c, st_c = measure_edge_dc_offset(data, combined, min_pixels=min_px)
            stats['level_combined'] = lvl_c if st_c == 'ok' else float('nan')
            chosen_lvl, chosen_n, chosen_st, src = lvl_c, n_c, st_c, 'stripes+flat'
        else:
            logger.info(
                f"Edge-bias: flat mask requested but unavailable for "
                f"{bench}{side} {color}; using stripes only")

    if chosen_st == 'ok':
        corrected = data - chosen_lvl
        edge_dc, edge_src = float(chosen_lvl), src
    else:
        corrected = data
        edge_dc, edge_src = 0.0, ('skipped_placeholder' if chosen_n > 0 else 'skipped')

    stats.update(edge_dc=edge_dc, edge_npix=int(chosen_n), edge_src=edge_src)
    header['EDGEDC']   = (edge_dc, 'Edge-bias DC offset subtracted (DN)')
    header['EDGENPIX'] = (int(chosen_n), 'Edge-bias mask pixel count')
    header['EDGEDMIN'] = (dmin, 'Edge-bias min distance from fibre (px)')
    header['EDGESRC']  = (edge_src, 'Edge-bias mask source')
    logger.info(f"Edge-bias {bench}{side} {color}: subtracted {edge_dc:.2f} DN "
                f"(src={edge_src}, n={chosen_n})")
    return corrected, stats


def _write_edge_qa_rows(qa_csv, science_file, primary_hdr, results):
    """Append one edge-bias QA row per extension to ``qa_csv`` (driver-side).

    Writing here (after ray.get) rather than inside the Ray workers avoids
    concurrent-append races on the shared CSV. Logs both the stripes-only and
    stripes+flat candidate levels so the two can be compared during refinement.
    """
    import csv
    def _fmt(v):
        return '' if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    ts = primary_hdr.get('DATE-OBS', primary_hdr.get('DATE', ''))
    wth = primary_hdr.get('WTH-TEMP', '')
    columns = ['timestamp', 'science_file', 'camera', 'bench', 'side', 'color',
               'edge_dc', 'edge_npix', 'level_stripes', 'level_stripes_plus_flat',
               'edge_src', 'wth_temp', 'edge_bottom', 'edge_top', 'edge_slope']
    os.makedirs(os.path.dirname(qa_csv) or '.', exist_ok=True)
    is_new = not os.path.exists(qa_csv)
    if not is_new:
        # A file from an older pipeline has fewer columns; appending wider rows under its
        # header would make it unreadable, so set it aside and start a new one.
        with open(qa_csv, newline='') as fh:
            existing = next(csv.reader(fh), [])
        if existing != columns:
            os.replace(qa_csv, qa_csv + '.prev')
            logger.info(f"Edge-bias QA: {os.path.basename(qa_csv)} had an older column "
                        f"layout; moved to {os.path.basename(qa_csv)}.prev")
            is_new = True
    with open(qa_csv, 'a', newline='') as fh:
        w = csv.writer(fh)
        if is_new:
            w.writerow(columns)
        for r in results:
            if not r:
                continue
            st = r.get('edge_stats')
            if not st:
                continue
            cam = f"{st['color']}{st['bench']}{st['side']}"
            w.writerow([ts, os.path.basename(str(science_file)), cam,
                        st['bench'], st['side'], st['color'],
                        _fmt(st['edge_dc']), st['edge_npix'],
                        _fmt(st['level_stripes']), _fmt(st['level_combined']),
                        st['edge_src'], wth, _fmt(st.get('edge_bottom')),
                        _fmt(st.get('edge_top')), _fmt(st.get('edge_slope'))])


def select_bias_for_extension(hdu_data, header, tracer, use_bias, bench, side, color):
    """Resolve the master-bias HDU for one extension, with verification + fallback.

    Selection logic (shared by process_trace and Bias.biasFirst so the two can
    never drift apart):
    1. Try to load the master bias extension from ``use_bias`` (mode-checked
       against the frame's READ-MDE).
    2. Verify bench/side/color match; discard on mismatch.
    3. If no valid master bias remains, build an inter-fibre/test-region
       fallback bias from the frame itself.

    Returns the chosen bias HDU (never None).
    """
    _BIAS_INTERFIBRE_LOG_THRESHOLD = 10.0  # DN — divergence above which a diagnostic warning is logged

    frame_mode = header.get('READ-MDE', None)
    bias = None

    if use_bias is not None:
        bias_file = os.fspath(use_bias)
        print(f'Bias file: {bias_file}')
        try:
            bias = _grab_bias_hdu(bench=bench, side=side, color=color,
                                  dir=bias_file, required_readmode=frame_mode)
            logger.info(f"Loaded master bias for {bench}{side} {color}")
        except (BiasNotFoundError, BiasReadModeError) as e:
            logger.warning(f"Master bias failed for {bench}{side} {color}: {e}")
            bias = None
    else:
        logger.info(f"No bias file path received for {bench}{side} {color}; using inter-fibre fallback")

    if bias is not None:
        # --- Bench/side/color verification before subtraction (shared with the dark) ---
        if not verify_camera_hdu(bias.header, bench, side, color):
            got = camera_of_header(bias.header)
            logger.error(
                f"Bias BSC mismatch: expected {bench}{side} {color}, "
                f"got {got[0]}{got[1]} {got[2]} — using inter-fibre fallback"
            )
            bias = None

    if bias is not None:
        # --- Inter-fibre diagnostic (informational only) ---
        # Frame vs master-bias inter-fibre median. On science frames sky in the gaps
        # can make this hundreds of DN without a bad bias, so the bias is never
        # discarded here and every outcome is logged at INFO, not WARNING.
        try:
            gap_mask = build_interfibre_mask(tracer, hdu_data.shape, image_type='science')
            # Raw frames may carry an extra row (2049 vs the 2048 mask); index on
            # the common overlap so the diagnostic doesn't spuriously fail.
            gny, gnx = gap_mask.shape
            fr = hdu_data.astype(float)
            bd = np.asarray(bias.data, dtype=float)
            ny = min(gny, fr.shape[0], bd.shape[0]); nx = min(gnx, fr.shape[1], bd.shape[1])
            gm = gap_mask[:ny, :nx]
            n_gap = int(gm.sum())
            if n_gap >= 100:
                frame_if_level = float(np.nanmedian(fr[:ny, :nx][gm]))
                bias_if_level  = float(np.nanmedian(bd[:ny, :nx][gm]))
                divergence = abs(frame_if_level - bias_if_level)
                if divergence > _BIAS_INTERFIBRE_LOG_THRESHOLD:
                    logger.info(
                        f"Master bias inter-fibre divergence for {bench}{side} {color}: "
                        f"|frame_if={frame_if_level:.2f} - bias_if={bias_if_level:.2f}| = "
                        f"{divergence:.2f} DN "
                        f"(expected for sky-illuminated frames; master bias retained)"
                    )
                else:
                    logger.info(
                        f"Master bias inter-fibre check OK for {bench}{side} {color}: "
                        f"divergence={divergence:.2f} DN"
                    )
            else:
                logger.info(
                    f"Inter-fibre diagnostic skipped for {bench}{side} {color}: "
                    f"only {n_gap} gap pixels (< 100)"
                )
        except Exception as exc:
            logger.info(
                f"Inter-fibre bias diagnostic failed for {bench}{side} {color} "
                f"({exc}); continuing with master bias"
            )

    if bias is None:
        logger.warning(
            f"No valid master bias for {bench}{side} {color} — "
            f"using inter-fibre/test-region fallback."
        )
        bias = generate_fallback_bias_hdu(hdu_data, tracer=tracer)
        logger.info(f"Fallback bias source: {bias.header['BIASSRC']}")

    return bias


# No hard `memory=` reservation: when Ray's logical memory pool (~free RAM - object
# store) drops below a fixed reservation the task is never scheduled. Concurrency is
# governed by `num_cpus`; opt in with `ray_task_memory_mb` (applied at dispatch).
@ray.remote
def process_trace(hdu_data, header, trace_file, hdu_index, method='optimal', use_bias=None,
                  remove_cosmic_rays=None, edge_bias=None, cosmic_rays=None, recipe=None):
    """
    Process a single HDU: subtract bias, load the trace from a trace file, and create an ExtractLlamas object.

    ``recipe`` (Utils/recipes.py) names the frame type and is required: it decides whether
    cosmic rays may be cleaned. ``remove_cosmic_rays`` can only turn cleaning off.

    The tracer is loaded first so its fiberimg can be used for the inter-fibre
    bias diagnostic and fallback bias. Bias selection is
    :func:`select_bias_for_extension`.

    Returns a dict containing:
        'extraction': ExtractLlamas object (or None if error)
        'detector_background': median background after bias subtraction
        'hdu_index': the HDU index for this extraction
    """
    _BIAS_INTERFIBRE_LOG_THRESHOLD = 10.0  # DN — divergence above which a diagnostic warning is logged
    remove_cosmic_rays = cosmic_rays_for(recipe, remove_cosmic_rays)

    try:
        # Parse camera identifiers
        if 'COLOR' in header:
            color = header['COLOR'].lower()
            bench = header['BENCH']
            side = header['SIDE']
        else:
            camname = header['CAM_NAME']
            color = camname.split('_')[1].lower()
            bench = camname.split('_')[0][0]
            side = camname.split('_')[0][1]

        # Load the trace object first — needed for inter-fibre bias quality check
        with open(trace_file, mode='rb') as f:
            tracer = cloudpickle.load(f)

        # Guard against double-subtraction (bias-first preprocessing stamps BIASSUB)
        if header.get('BIASSUB', False):
            logger.info(
                f"BIASSUB already set for {bench}{side} {color} — skipping bias subtraction"
            )
            bias_subtracted_data = hdu_data.astype(float)
        else:
            # use_bias is the resolved bias file path from GUI_extract (may be None)
            bias = select_bias_for_extension(hdu_data, header, tracer, use_bias,
                                             bench, side, color)
            bias_data = bias.data

            # Compute bias-subtracted data
            bias_subtracted_data = hdu_data.astype(float) - bias_data

            # Record bias subtraction in the header
            header['BIASSUB'] = (True, 'True = bias was subtracted')
            header['BIASSRC'] = (bias.header.get('BIASSRC', 'master_bias'), 'Source of bias subtracted')
            header['BIASLVL'] = (float(np.nanmedian(bias_data)), 'Median bias level subtracted (DN)')

        # --- Per-frame edge-bias (DC offset) correction, on top of master bias ---
        # Measures the residual DC level from unilluminated pixels of THIS frame and
        # subtracts it, tracking the nightly temperature drift the static master bias
        # cannot. No-op (records EDGESRC) when disabled or on placeholder extensions.
        bias_subtracted_data, edge_stats = _apply_edge_bias(
            bias_subtracted_data, tracer, header, bench, side, color, edge_bias)

        # A master dark subtracted at bias-first is no longer in the counts, but its
        # noise is: load it (matched and confirmed by header, like the bias) for the
        # cosmic-ray noise model and the per-fibre errors.
        dark_img, dark_noise = None, 0.0
        if header.get('DARKSUB', False):
            dark_data, info = load_master_dark_camera(header.get('DARKFILE'), header,
                                                      darkid=header.get('DARKID'))
            if dark_data is not None and dark_data.shape == bias_subtracted_data.shape:
                dark_img = float(header.get('DARKSCL', 1.0)) * dark_data
                dark_noise = noise_factor(info['ncombine'], info['method'])
                header['DARKVAR'] = (True, 'Master dark noise added to the errors')
            else:
                reason = info['reason'] if dark_data is None else f'shape {dark_data.shape}'
                logger.warning(f"{bench}{side} {color}: master dark unavailable at extraction "
                               f"({reason}); its noise is not in the errors")
                header['DARKVAR'] = (False, 'Master dark noise NOT in the errors')
        # No dark subtracted: the edge DC took out the dark's level, not its shot noise.
        # A master dark of the read mode scaled to this exposure gives its size (noise
        # only, so the master's own noise does not enter: dark_noise stays 0). With the
        # edge DC off the dark is still in the counts and their photon term covers it.
        var_dark = None
        if not header.get('DARKSUB', False) and header.get('DVARFILE'):
            if str(header.get('EDGESRC', '')) in ('', 'disabled'):
                header['DARKVAR'] = (False, 'Dark left in the counts (no edge DC)')
            else:
                vd, info = load_master_dark_camera(header.get('DVARFILE'), header,
                                                   darkid=header.get('DVARID'))
                if vd is not None and vd.shape == bias_subtracted_data.shape:
                    var_dark = float(header.get('DVARSCL', 1.0)) * vd
                    header['DARKVAR'] = (True, 'Dark shot noise (master rate) in the errors')
                else:
                    reason = info['reason'] if vd is None else f'shape {vd.shape}'
                    logger.warning(f"{bench}{side} {color}: dark for the error model "
                                   f"unavailable ({reason}); dark noise not in the errors")
                    header['DARKVAR'] = (False, 'Dark noise NOT in the errors')

        # Cosmic ray removal (after bias subtraction, before extraction), for the
        # channels and thresholds in ``cosmic_rays`` (package defaults when None).
        cr_mask = None
        if not remove_cosmic_rays:
            header['CRCLEAN'] = (False, 'No cosmic-ray cleaning (see CRWHY)')
            header['CRWHY'] = ('remove_cosmic_rays false', 'Why no cosmic-ray cleaning')
        elif not cosmic_ray_enabled(color, cosmic_rays):
            header['CRCLEAN'] = (False, 'No cosmic-ray cleaning (see CRWHY)')
            header['CRWHY'] = ('channel off', 'Why no cosmic-ray cleaning')
        else:
            cr_background, cr_ignore = (cosmic_ray_inputs(dark_img) if dark_img is not None
                                        else (None, None))
            bias_subtracted_data, cr_mask = clean_cosmic_rays(
                bias_subtracted_data,
                color=color, bench=bench, side=side, header=header,
                background=cr_background, mask=cr_ignore, settings=cosmic_rays
            )
            entry = (cosmic_rays or default_cr_settings())[color]
            header['CRCLEAN'] = (True, 'Cosmic rays flagged with L.A.Cosmic')
            header['CRNPIX'] = (int(cr_mask.sum()), 'CR pixels flagged (missing data)')
            header['CRTHRESH'] = (entry['cr_threshold'], 'L.A.Cosmic cr_threshold (sigma)')
            header['CRCONTR'] = (entry['contrast'], 'L.A.Cosmic contrast')
            header['CRNEIGH'] = (entry['neighbor_threshold'], 'L.A.Cosmic neighbor_threshold')

        # Compute detector background AFTER bias subtraction
        detector_background = compute_detector_background(bias_subtracted_data, rows=(30, 50))
        print(f"{bench}{side} {color}: Detector bg after bias = {detector_background:.2f}")

        # Create an ExtractLlamas object with bias-subtracted data. Outside cr_mask the
        # cleaned image equals the original; inside it the pixels are missing data, so
        # L.A.Cosmic's replacement values never enter a measurement.
        extraction = ExtractLlamas(tracer, bias_subtracted_data, header, method=method,
                                   dark=dark_img if dark_img is not None else var_dark,
                                   dark_noise=dark_noise, cr_mask=cr_mask)
        if cr_mask is not None:
            dq = extraction.dq
            header['CRNMISS'] = (int(((dq & MASK_CR_MISSING) != 0).sum()),
                                 'samples lost to cosmic rays (MASK 256)')
            header['CRNPART'] = (int(((dq & MASK_CR_PARTIAL) != 0).sum()),
                                 'samples measured around cosmic rays (MASK 128)')

        return {
            'extraction': extraction,
            'detector_background': detector_background,
            'hdu_index': hdu_index,
            'cr_mask': cr_mask,
            'edge_stats': edge_stats
        }
    except Exception as e:
        logger.error(f"Error extracting trace from {trace_file}")
        logger.error(traceback.format_exc())
        return {'extraction': None, 'detector_background': None, 'hdu_index': hdu_index,
                'cr_mask': None, 'edge_stats': None}


def make_writable(extraction_obj):
    """Convert a Ray-returned extraction object to a writable version."""
    import copy
    
    # First approach: Fix class references for TraceRay objects
    try:
        if hasattr(extraction_obj, 'tracer') and hasattr(extraction_obj.tracer, '__class__'):
            tracer_class = extraction_obj.tracer.__class__
            if tracer_class.__name__ == 'TraceRay' and tracer_class.__module__ == 'traceLlamasMaster':
                # Replace the tracer with a corrected class reference
                correct_class = sys.modules['traceLlamasMaster'].TraceRay
                if tracer_class is not correct_class:
                    # Create a new object with the correct class
                    extraction_obj.tracer.__class__ = correct_class
    except Exception as e:
        logger.warning(f"Could not fix tracer class reference: {e}")
    
    # Second approach: Deep copy
    try:
        return copy.deepcopy(extraction_obj)
    except:
        pass
    
    # Third approach: Cloudpickle and unpickle for better compatibility
    try:
        # This forces a complete serialization and deserialization
        pickled = cloudpickle.dumps(extraction_obj)
        return cloudpickle.loads(pickled)
    except:
        pass
    
    # Fourth approach: If the object has a to_dict method, use it
    if hasattr(extraction_obj, 'to_dict') and callable(extraction_obj.to_dict):
        try:
            obj_dict = extraction_obj.to_dict()
            # Assuming there's a from_dict or similar constructor
            if hasattr(type(extraction_obj), 'from_dict') and callable(type(extraction_obj).from_dict):
                return type(extraction_obj).from_dict(obj_dict)
        except:
            pass
    
    # If all else fails, return the original object and log a warning
    logger.warning(f"Could not make object of type {type(extraction_obj)} writable")
    return extraction_obj

def is_placeholder_camera(data):
    """
    Check if HDU data represents a non-functional camera (filled with 1.0).
    
    Args:
        data: numpy array of HDU data
        
    Returns:
        bool: True if this is a placeholder camera
    """
    if data is None:
        return True
    
    # Check if all values are 1.0 (or very close due to floating point)
    return np.allclose(data, 1.0, rtol=1e-5)

def compute_detector_background(data, rows=(30, 50)):
    """
    Compute median background from specified detector rows.
    
    Args:
        data: numpy array of detector data
        rows: tuple of (start_row, end_row) for background region
        
    Returns:
        float: median background value
    """
    upper_det = data[rows[0]:rows[1], :]
    upper_background_value = np.median(upper_det)
    return upper_background_value

##Main function currently used by the Quicklook for full extraction


def GUI_extract(file: fits.BinTableHDU, flatfiles: str = None, output_dir: str = None,
                slow_bias: str = None, fast_bias: str = None,
                method=None, trace_dir=None, mastercalib_trace_dir=None,
                remove_cosmic_rays=None, mask_output_dir=None, force_refresh=False, cosmic_rays=None,
                edge_bias=None, whitelight_hex=True, recipe=None) -> tuple:

    """
    Extracts data from a FITS file using calibration files and saves the extracted data.

    Supports hybrid trace selection: uses user traces for real camera data and
    mastercalib traces for placeholder extensions (missing cameras).

    The correct bias file is selected per-file based on the READ-MDE primary header keyword.
    If slow_bias and/or fast_bias are provided they take priority over the package defaults.
    If neither is provided the function falls back to package-default paths in BIAS_DIR.
    If no bias files exist at all, process_trace() applies a test-region (rows 30-50) fallback.

    Parameters:
    file (str): Path to the FITS file to be processed. Must have a .fits extension.
    flatfiles (str, optional): Path to the flat files for generating new traces. Defaults to None.
    output_dir (str, optional): Output directory for extraction files. Defaults to None.
    slow_bias (str, optional): Path to the SLOW-mode master bias FITS file. Defaults to None.
    fast_bias (str, optional): Path to the FAST-mode master bias FITS file. Defaults to None.
    method (str, optional): Extraction method ('optimal' or 'boxcar'). None (default)
                            resolves from LLAMAS_EXTRACT_METHOD (set by reduce.py),
                            else 'optimal'. Every extraction in a run must use the
                            same method, or the per-fibre throughput calibration breaks.
    trace_dir (str, optional): User trace directory for real extensions. Defaults to None.
    mastercalib_trace_dir (str, optional): Mastercalib trace directory for placeholder extensions.
                                           Defaults to CALIB_DIR if None.
    cosmic_rays (dict, optional): Per-channel cosmic-ray settings
                                  (``Masking.cosmicLlamas.cosmic_ray_settings``); None uses
                                  the package defaults. Stamped as CRID/CRCHAN.
    recipe (str): The frame's processing recipe (Utils/recipes.py), required. It decides
                  whether cosmic rays may be cleaned (remove_cosmic_rays can only turn
                  cleaning off), is stamped on the extraction and recorded beside the
                  pickle in ``<pickle>.recipe.json``.

    Returns:
    tuple: (extraction_file, white_light_file): the extraction pickle's file name (in
    ``output_dir``) and the white-light image written next to it.

    Raises:
    Any error from the extraction, after logging it. A full disk surfaces as Ray's
    ``OutOfDiskError`` / ``ObjectStoreFullError`` (see ``Utils/diskSpace.is_disk_full``);
    it used to be swallowed into a ``None`` return, which callers then failed to unpack.
    """
    start_time = time.perf_counter()  # Start timer
    remove_cosmic_rays = cosmic_rays_for(recipe, remove_cosmic_rays)

    if method is None:
        method = os.environ.get('LLAMAS_EXTRACT_METHOD', 'horne')
    method = normalise_method(method)
    if method not in EXTRACT_METHODS:
        logger.warning(f"Unknown extraction method '{method}'; using 'horne'")
        method = 'horne'
    print(f'Extraction method: {method}')
    
    try:
        print(f'file is {file}')
        assert file.endswith('.fits'), 'File must be a .fits file'
        
        master_pkls = glob.glob(os.path.join(CALIB_DIR, '*.pkl'))
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        if not master_pkls:
            raise ValueError("No master calibration files found in CALIB_DIR")
        
        # Per-task memory reservation for extraction (0 ⇒ schedule purely on CPUs).
        task_mem_mb = int(os.environ.get('LLAMAS_RAY_TASK_MEMORY_MB', 0))

        # Attach to (or start) the shared Ray session (see Utils/rayManager.py). The GUI
        # passes force_refresh=True so each click re-bundles edited source.
        init_ray(force_refresh=force_refresh)

        # Import placeholder detection utilities
        from llamas_pyjamas.DataModel.validate import get_placeholder_extension_indices, validate_for_gui

        # Validate and create GUI version if needed (preserves original file)
        file = validate_for_gui(file)

        #opening the fitsfile
        hdu, _ = process_fits_by_color(file)

        primary_hdr = hdu[0].header

        # Determine bias file based on READ-MDE header keyword
        read_mode = primary_hdr.get('READ-MDE', None)
        if read_mode is not None:
            read_mode = read_mode.strip().upper()
            logger.info(f"Detected READ-MDE: {read_mode}")

        extraction_file = os.path.splitext(os.path.basename(file))[0] + '_extract.pkl'

        #Defining the base filename
        basefile = os.path.basename(file).split('.fits')[0]
        masterfile = 'LLAMAS_master'

        if slow_bias is not None or fast_bias is not None:
            # Caller supplied explicit paths — use READ-MDE to pick the right one per file
            if read_mode == 'FAST' and fast_bias is not None:
                masterbiasfile = fast_bias
                logger.info(f"READ-MDE=FAST: using caller-supplied fast bias: {masterbiasfile}")
            elif slow_bias is not None:
                masterbiasfile = slow_bias
                logger.info(f"READ-MDE={read_mode}: using caller-supplied slow bias: {masterbiasfile}")
            else:
                # FAST data but no fast_bias supplied by caller
                logger.warning(
                    f"READ-MDE=FAST but no fast_bias supplied; "
                    f"process_trace() will use test-region fallback if no bias can be loaded"
                )
                masterbiasfile = None  # process_trace() handles the fallback
        else:
            # No caller paths supplied — check package-default locations in BIAS_DIR
            slow_default = os.path.join(BIAS_DIR, 'slow_master_bias.fits')
            fast_default = os.path.join(BIAS_DIR, 'fast_master_bias.fits')
            if read_mode == 'FAST' and os.path.isfile(fast_default):
                masterbiasfile = fast_default
                logger.info(f"READ-MDE=FAST: auto-selected fast bias from BIAS_DIR: {masterbiasfile}")
            elif os.path.isfile(slow_default):
                masterbiasfile = slow_default
                logger.info(f"READ-MDE={read_mode}: auto-selected slow bias from BIAS_DIR: {masterbiasfile}")
            else:
                # Neither package default exists — process_trace() will use test-region fallback
                masterbiasfile = None
                logger.warning(
                    "No master bias files found in BIAS_DIR; "
                    "process_trace() will use test-region fallback bias per extension"
                )

        # Validate bias file structure (add placeholders for missing cameras)
        if masterbiasfile is not None:
            masterbiasfile = validate_for_gui(masterbiasfile)

        #Debug statements
        print(f'basefile = {basefile}')
        print(f'masterfile = {masterfile}')
        print(f'Bias file is {masterbiasfile}')

        # Default mastercalib location
        if mastercalib_trace_dir is None:
            mastercalib_trace_dir = CALIB_DIR

        # Set default user trace directory
        if not trace_dir:
            trace_dir = CALIB_DIR
            print(f'No trace_dir specified, using CALIB_DIR: {CALIB_DIR}')
        else:
            print(f'Using specified trace_dir: {trace_dir}')

        # Identify placeholder extensions
        placeholder_indices = get_placeholder_extension_indices(file)

        if placeholder_indices:
            print(f"\n{'='*60}")
            print(f"HYBRID TRACE EXTRACTION")
            print(f"{'='*60}")
            print(f"Detected {len(placeholder_indices)} placeholder extensions (missing cameras)")
            print(f"  Real extensions: Will use traces from {trace_dir}")
            print(f"  Placeholder extensions: Will use mastercalib traces from {mastercalib_trace_dir}")
            print(f"{'='*60}\n")

        #Running the extract routine with hybrid trace selection
        extraction_list = []

        # Build HDU-trace pairs with per-extension trace directory selection
        hdu_trace_pairs = []
        for idx in range(1, len(hdu)):
            header = hdu[idx].header

            # Get camera configuration
            if 'COLOR' in header:
                channel = header['COLOR'].lower()
                bench = header['BENCH']
                side = header['SIDE']
            else:
                camname = header['CAM_NAME']
                channel = camname.split('_')[1].lower()
                bench = camname.split('_')[0][0]
                side = camname.split('_')[0][1]

            # Select trace directory based on placeholder status
            if idx in placeholder_indices:
                active_trace_dir = mastercalib_trace_dir
                trace_source = "mastercalib"
            else:
                active_trace_dir = trace_dir
                trace_source = "user"

            # Find trace file
            try:
                trace_file = get_trace_file(channel, bench, side, active_trace_dir)
                hdu_trace_pairs.append((idx, trace_file))
                print(f"  Extension {idx:2d} ({channel:5s}{bench}{side}): Using {trace_source:12s} trace")
            except FileNotFoundError as e:
                logger.error(f"  Extension {idx:2d} ({channel:5s}{bench}{side}): Trace file not found - {e}")
                # Don't add to pairs - will skip this extension
        #print(hdu_trace_pairs)

        ### Process each HDU-trace pair in parallel using Ray

        # Optional per-task memory reservation (opt-in via `ray_task_memory_mb`).
        # Default 0 ⇒ schedule on CPU only, so concurrency = num_cpus.
        extract_fn = (process_trace.options(memory=task_mem_mb * 1024 * 1024)
                      if task_mem_mb > 0 else process_trace)

        futures = []
        for hdu_index, trace_file in hdu_trace_pairs:
            hdu_data = hdu[hdu_index].data.copy()
            hdr = hdu[hdu_index].header

            future = extract_fn.remote(hdu_data, hdr, trace_file, hdu_index, method=method, use_bias=masterbiasfile, remove_cosmic_rays=remove_cosmic_rays, edge_bias=edge_bias, cosmic_rays=cosmic_rays, recipe=recipe)
            futures.append(future)

        # Wait for all remote tasks to complete
        results = ray.get(futures)

        # Edge-bias QA CSV (driver-side, race-free). Logged whenever a qa_csv path
        # is supplied, regardless of whether Tier 2 is on, so both candidate levels
        # can be compared over the night.
        try:
            _eb = edge_bias or {}
            if _eb.get('qa_csv') and _eb.get('enabled', True):
                _write_edge_qa_rows(_eb['qa_csv'], file, primary_hdr, results)
        except Exception as _qa_exc:
            logger.warning(f"Edge-bias QA logging failed: {_qa_exc}")

        # First, make all extraction objects writable (Ray returns read-only objects)
        writable_results = []
        for result in results:
            if result is not None and result.get('extraction') is not None:
                writable_ex = make_writable(result['extraction'])
                writable_results.append({
                    'extraction': writable_ex,
                    'detector_background': result['detector_background'],
                    'hdu_index': result['hdu_index'],
                    'cr_mask': result.get('cr_mask')
                })

        # Set placeholder cameras to zero (no real data)
        for result in writable_results:
            hdu_idx = result['hdu_index']
            hdu_data = hdu[hdu_idx].data
            if is_placeholder_camera(hdu_data):
                result['extraction'].counts[:] = 0.0
                if getattr(result['extraction'], 'dq', None) is not None:
                    result['extraction'].dq[:] = 0
                logger.info(f"Extension {hdu_idx}: Placeholder camera set to 0 (no real data)")

        # Record the cosmic-ray cleaning applied (CRID is what a resumed run compares)
        # before the masks, the extraction pickle and the white light are written.
        stamp_cosmic_rays(primary_hdr, cosmic_rays or default_cr_settings(), remove_cosmic_rays)
        # ... and the extraction method this pickle was made with (EXTMETH/EXTHW).
        stamp_recipe(primary_hdr, recipe, method=method)
        primary_hdr['CRCLEAN'] = (bool(remove_cosmic_rays), 'Cosmic-ray cleaning allowed')

        # Save cosmic ray masks if CR removal was enabled
        if remove_cosmic_rays:
            cr_masks, cr_headers = {}, {}
            for result in writable_results:
                if result.get('cr_mask') is not None:
                    cr_masks[result['hdu_index']] = result['cr_mask']
                    cr_headers[result['hdu_index']] = result['extraction'].hdr
            if cr_masks:
                mask_dir = mask_output_dir if mask_output_dir else (output_dir or OUTPUT_DIR)
                save_cosmic_ray_masks(cr_masks, primary_hdr, file, mask_dir, headers=cr_headers)

        # Build extraction list from writable results
        extraction_list = [result['extraction'] for result in writable_results]


        print(f'Extraction list = {extraction_list}')
        if output_dir:
            if os.path.exists(output_dir):        
                filename = save_extractions(extraction_list, primary_header=primary_hdr, savefile=extraction_file, save_dir=output_dir)
        else:
            filename = save_extractions(extraction_list, primary_header=primary_hdr, savefile=extraction_file, save_dir=OUTPUT_DIR)
        _saved = os.path.join(output_dir or OUTPUT_DIR, extraction_file)
        if os.path.exists(_saved):
            write_recipe_sidecar(_saved, primary_hdr)
        #print(f'extraction saved filename = {filename}')
        print(f'extraction saved filename = {extraction_file}')
        # if output_dir:
        #     if os.path.exists(output_dir):
                
        
        # else:
        if output_dir:
            obj, metadata = load_extractions(os.path.join(output_dir, extraction_file))
        else:
            obj, metadata = load_extractions(os.path.join(OUTPUT_DIR, extraction_file))
        print(f'obj = {obj}')
        outfile = basefile+'_whitelight.fits'
        
        if output_dir and os.path.exists(output_dir):
            outfile = os.path.join(output_dir, outfile)
        else:
            outfile = os.path.join(OUTPUT_DIR, outfile)
                
        white_light_file = WhiteLightFits(obj, metadata, outfile=outfile,
                                          hex_tiles=whitelight_hex,
                                          primary_header=primary_hdr)
        print(f'white_light_file = {white_light_file}')

        # Summary statistics
        if placeholder_indices:
            real_count = len(hdu_trace_pairs) - len(placeholder_indices)
            print(f"\n{'='*60}")
            print(f"EXTRACTION SUMMARY")
            print(f"{'='*60}")
            print(f"Total extracted: {len(extraction_list)} spectra")
            print(f"  Real camera data: {real_count} spectra (user traces)")
            print(f"  Placeholder data: {len(placeholder_indices)} spectra (mastercalib traces)")
            print(f"{'='*60}\n")

    except Exception as e:
        logger.error(f"Extraction of {os.path.basename(str(file))} failed: "
                     f"{type(e).__name__}: {e}")
        raise

    end_time = time.perf_counter()  # End timer
    elapsed = end_time - start_time
    # Log or print out the elapsed time
    print(f"Full GUI extraction process completed in {elapsed:.2f} seconds.")

    return extraction_file, white_light_file

def make_ifuimage(extraction_file, flat=False):
    obj, metadata = load_extractions(os.path.join(OUTPUT_DIR, extraction_file))
    outfile = 'test_whitelight.fits'
    white_light_file = WhiteLightFits(obj, outfile=outfile)
    print(f'white_light_file = {white_light_file}')


def box_extract(file, flat=False, remove_cosmic_rays=True, mask_output_dir=None):
    try:
    
        assert file.endswith('.fits'), 'File must be a .fits file'
        
        master_pkls = glob.glob(os.path.join(CALIB_DIR, '*.pkl'))
        
        if not master_pkls:
            raise ValueError("No master calibration files found in CALIB_DIR")
        
        # Attach to (or start) the one consolidated Ray session (see Utils/rayManager.py).
        init_ray()

        #opening the fitsfile
        hdu, _ = process_fits_by_color(file)

        #Defining the base filename
        basefile = os.path.basename(file).split('.fits')[0]

        #Debug statements
        print(f'basefile = {basefile}')

        if flat:
            print(f'Running trace routine with flat fielding')
            ##Running the trace routine
            main(file)
            trace_files = glob.glob(os.path.join(OUTPUT_DIR, f'{basefile}*traces.pkl'))
        else:
            print('Using master traces')
            trace_files = glob.glob(os.path.join(CALIB_DIR, f'*traces.pkl'))

        #print(os.path.join(CALIB_DIR, f'{basefile}*traces.pkl'))

        #Running the extract routine
        #This code should isolate to only the traces for the given fitsfile

        print(f'trace_files = {trace_files}')
        extraction_list = []
        original_file = file  # preserve before loop variable shadows it
        
        hdu_trace_pairs = match_hdu_to_traces(hdu, trace_files)
        #print(hdu_trace_pairs)

        cr_masks = {}
        #for file in trace_files:
        for hdu_index, file in hdu_trace_pairs:
            hdr = hdu[hdu_index].header

            data = hdu[hdu_index].data.astype(float)

            bias = np.nanmedian(data)
            bias_subtracted = data - bias

            if remove_cosmic_rays:
                color = hdr.get('COLOR', '').lower()
                bench = hdr.get('BENCH', '')
                side = hdr.get('SIDE', '')
                bias_subtracted, cr_mask = clean_cosmic_rays(
                    bias_subtracted, color=color, bench=bench, side=side, header=hdr
                )
                cr_masks[hdu_index] = cr_mask
                hdr['CRCLEAN'] = (True, 'Cosmic rays cleaned with L.A.Cosmic')
                hdr['CRNPIX'] = (int(cr_mask.sum()), 'Number of CR pixels cleaned')

            #print(f'hdu_index {hdu_index}, file {file}, {hdr['CAM_NAME']}')

            try:
                with open(file, mode='rb') as f:
                    tracer = pickle.load(f)

                extraction = ExtractLlamas(tracer, bias_subtracted, hdu[hdu_index].header,
                                           optimal=False, cr_mask=cr_masks.get(hdu_index))
                extraction_list.append(extraction)
                
            except Exception as e:
                print(f"Error extracting trace from {file}")
                print(traceback.format_exc())
        
        # Save cosmic ray masks
        if remove_cosmic_rays and cr_masks:
            primary_hdr = hdu[0].header
            mask_dir = mask_output_dir if mask_output_dir else OUTPUT_DIR
            save_cosmic_ray_masks(cr_masks, primary_hdr, original_file, mask_dir)

        print(f'Extraction list = {extraction_list}')
        filename = save_extractions(extraction_list)
        print(f'extraction saved filename = {filename}')

        obj, metadata = load_extractions(os.path.join(OUTPUT_DIR, filename))
        print(f'obj = {obj}')
        outfile = basefile + '_whitelight.fits'
        white_light_file = WhiteLightFits(obj, outfile=outfile)
        print(f'white_light_file = {white_light_file}')
    
    except Exception as e:
        traceback.print_exc()
        return
    
    
    return 
