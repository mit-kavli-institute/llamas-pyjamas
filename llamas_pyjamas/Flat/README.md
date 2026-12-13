# Flat Module

This module handles flat field calibration and processing for the LLAMAS instrument.

## Core Functionality

The flat module performs:
- Processing of twilight and dome flats
- Creation of master flat frames
- Flat field correction of science data
- Fiber response calibration
- Illumination correction

## Key Files

### `flatLlamas.py`
Main flat processing class containing:
- `FlatLlamas` class: Core flat handling
- Master flat creation routines
- Fiber throughput calculations
- Illumination correction methods
- Pixel-to-pixel response normalization

## Usage

```python
from llamas_pyjamas.Flat.flatLlamas import FlatLlamas

# Create flat object
flat = FlatLlamas(flat_files)

# Generate master flat
master_flat = flat.create_master_flat()

# Apply flat field correction
corrected_data = flat.apply_flat(science_data)

# Calculate fiber throughputs
throughputs = flat.calculate_throughputs()
```

The flat module is typically run after bias correction and before spectral extraction to normalize the pixel-to-pixel variations and fibre-to-fibre throughput differences.

## Fibre-to-fibre flat (`fibreFlat.py`)

`compute_fibre_flat_twilight` (or `compute_fibre_flat_lamp_only` without a twilight) writes
`fibre_flat_corrections.fits`, and `apply_fibre_flat_to_rss` divides each RSS by it to make the
`_FF` files.

### One twilight reduction

**Each twilight flat is reduced once** (`reduce_twilights`), right after the flat stage:
1. the pixel flat is applied;
2. the frame is extracted with the `twilight` recipe (no cosmic-ray cleaning);
3. it is wavelength-calibrated;
4. it is saved as `<flat dir>/twilight/<stem>_twilight.pkl`.

A sidecar `.json` records the recipe hash, the frame and the pixel flat. The pickle is reused
while they all match, so a resumed run does not reduce the twilights again.

**Both throughputs come from that one pickle.** Each colour uses the twilight configured for it
(`{red,green,blue}_twilight_flat`, else `twilight_flat`):
- the per-fibre throughput the RSS is divided by (`reduce.twilight_throughputs`);
- the fibre flat's T_i (`load_twilights` → `compute_fibre_flat_twilight`).

Before 2026-11-14 the twilights were reduced twice, by two code paths. The RSS throughput came
from whichever twilight pickle was newest, for every colour.

### Throughput is applied once

The RSS writer already divides each fibre by its throughput: the `relative_throughput` from the
twilight (`twilight_throughput = true`) or carried from the arc. It records that divisor in the
FIBERMAP column `THRUPUT`, and its source in the primary card `TPSRC`. The sky model uses the
same throughput.

`C_i = T_i × W_i` holds the same fibre throughput again (`T_i`), so `apply_fibre_flat_to_rss`
divides by `C_i / THRUPUT`. Before 2026-11-14 it divided by `C_i`, which applied the throughput
twice: the sky scatter within each benchside went from about 2% to 9–19%.

This change is `FFVER = 2`. An RSS without `THRUPUT` is refused. A sensfunc must come from a
standard at the same `FFVER` as the science (`Flux/fluxCalibrate.py`).

### Colour shape from the twilight (FFVER 3)

**`W_i` comes from the same-night twilight by default** (`fibre_flat_shape = twilight`;
`_twilight_shapes`):
1. each twilight fibre is divided by the benchside median twilight, which removes the solar
   and telluric spectrum;
2. pixels are dropped where that reference is below 5% of its peak, and inside the deep
   telluric/solar bands of `TWILIGHT_SHAPE_MASK` (O2 A and B, H2O, Ca II H&K);
3. a 51-pixel running median is taken;
4. across the dropped bands and past the measured range, the twilight's ratio to the lamp shape
   is carried over, so the lamp supplies only the structure there, joined continuously;
5. the shape is normalised to mean 1.

A fibre with under half its pixels measured keeps the lamp `W_i`, as does a camera without a
twilight (`WSHAPE`, `NWLAMP`). `fibre_flat_shape = lamp` restores the lamp shape.

Why: on oct26 night 1 the green LDLS flat (0.5 s, taken in the red-lamp sequence) gave every
green camera a wrong colour per fibre, with a tilt of ±8–14% along the slit. The test was each
fibre's moonlit-sky colour before the flat. Against it the twilight matched to 0.7–2.6% and the
lamp to 1.9–5.2% (blue, green and red, both nights where the sky was bright enough). Per-fibre
throughput and twilight colour agree night to night to about 1%; the lamp colour moved 3–8.5%.

### Night-sky superflat (FFVER 4)

`T_i` is each fibre's twilight integral over the central 80% of its range, relative to the
channel's median of bench-side medians. It is used as measured: FFVER 4 dropped the 2-D gradient
fit and the lamp bench-side offsets (`fibre_flat_poly_order` is now ignored). Those left ±15%
bench-side steps on oct26 night 2; the plain twilight is about 4x flatter on the night sky. A
bench side with no twilight still takes its lamp offset (`LAMPONLY`).

The twilight gives each fibre's colour `W_i` well, but its level `T_i` is off by a few percent:
steps between bench sides, a left-right tilt, and slit-end fibres such as 4A 291-299.
`Flat/superFlat.py` measures a per-fibre scale `s_i` from the night sky of the run's own science
frames, and the flat becomes `C_i * s_i`. `s_i = 1` is the twilight flat exactly.

The measurement, per channel:
1. **Levels.** Each fibre's raw counts are divided by its twilight `C_i`. The level is then
   measured in the channel's clean window (`CLEAN_WINDOWS`: blue 3840-4630 Å, green
   5550-6160 Å, red 7150-9600 Å). Sky lines are masked by wavelength: the channel's median sky
   on a 0.25 Å grid, more than 15% above an 801-point running median, grown by ±3 Å. Masking
   by detector column instead would leave row streaks. The level is the median of what remains.
2. **Normalising.** Each frame's levels are divided by their median.
3. **Object seeds.** Each frame's levels are divided by their bench side's median. A fibre more
   than 3 robust sigma above 1 is a seed.
4. **Cross-field test.** Frames are grouped into fields by header pointing. Frames more than
   10″ apart are different fields. A seed whose median excess agrees between all fields within
   5%, in every channel that measures it, is flat structure, not an object, and is released.
   A released fibre is never masked, not even as a neighbour.
5. **Mask.** The unreleased seeds, grown by 1.5 fibre spacings on the IFU.
6. **Scale.** `s_i` is the median over frames of the unmasked levels. A fibre with fewer than
   min(3, frames - 1) unmasked frames (at least 1) takes its bench side's median. `s` is
   normalised to median 1 per channel, so the channel's sensitivity does not move.

**When it is built.** It is built from the run only when at least 3 frames of at least
`superflat_min_exptime` (default 900 s) lie in at least 2 fields. Otherwise the twilight levels
are kept (`s_i = 1`, `SFLAT = 'none'`), with a warning in the run report. The superflat is never
carried from one run to another. `superflat = off` also keeps the twilight levels, without the
warning; use it for extended sources that fill the IFU in every field.

**In `reduce.py`.** `superflat_stage` runs once every science frame is extracted, and before any
base RSS is written. Each eligible frame is wavelength-calibrated in memory
(`correct_wavelengths`), measured, and dropped. The base sky model (`skyModel_1d(fibre_flat=)`)
and the fibre-flat stage then both read `C_i * s_i`.
- The stage is never fatal: a failure leaves `s_i = 1` and records why in `SFLATWHY`.
- On a resumed run, a superflat already in the flat is reused. If base RSS exist but the flat
  holds no superflat, none is added: the stage tells the user to re-run with `clobber = true`.
- A flat built only at the fibre-flat stage (`sky_vector_throughput = false`) gets
  `SFLAT = 'none'`.

**Products** (in the flat directory):
- `superflat_scale.fits` has one table per channel, with columns `BENCHSIDE`, `FIBER_ID`,
  `SCALE`, `SCALE_BENCH`, `SCALE_FIBRE`, `NOISE`, `NFRAMES`, `RELEASED` and `FILLED`.
  - `SCALE = SCALE_BENCH * SCALE_FIBRE`: the bench-side median and the part within the bench
    side are kept separate. A per-frame bench-side level could then be added later without
    changing the fibre part.
  - The header records the frames, their fields, the field pointings, the constants, `FFVER`
    and the `science` recipe stamp.
- `fibre_flat_corrections.fits` holds `C_i * s_i`.
- `fibre_flat_corrections_twilight.fits` is the twilight-only flat. The superflat is always
  rebuilt from this copy, so applying the stage twice gives the same file.

**Known limits.**
- Everything that scales with the sky is treated as throughput. Additive light that varies
  between fields is not removed: blue bench-side stripes of 2-3%, and the green 2B red end.
- A frame contributes to its own flat, so continuum sources below the 3-sigma cut are slightly
  suppressed, by roughly 1/N for N frames.
- With only two fields, a faint source wing that happens to agree between them can be released.
- The slit-end fibres vary by 3-4% during a night, and no single flat does better.
- Some bench-side levels jump between states from frame to frame: green 2B by 6-10%, green 1A by
  4-7% in a few frames, blue by ±2%. A single superflat averages over these states.

### Provenance of the flat products

`pixel_maps.fits`, `flat_smooth_models.fits` and `unillum_mask.fits` carry the following in
their primary header:
- the `lamp_flat` recipe stamp (`RECIPE`, `RCPHASH`, `PIPEVER`, `FIBIDS`; see
  `Utils/recipes.py`);
- `CRCLEAN = False`: lamp flats are never cosmic-ray cleaned;
- `FLATFILR`/`FLATFILG`/`FLATFILB`: the flat used for each colour.

`fibre_flat_corrections.fits` carries:
- the `twilight` recipe stamp, or `lamp_flat` for the lamp-only fallback;
- `TWIFILR`/`TWIFILG`/`TWIFILB`: the twilight used for each colour;
- `SMRCPHS`: the recipe hash of the smooth models it was made from.

### Fibre ids

**Every per-fibre table is keyed by physical fibre id.** This covers `FIBER_ID` in
`flat_smooth_models.fits`, in `fibre_flat_corrections.fits` and in the RSS FIBERMAP. The physical
id is the fibre's fibremap position.

**Extractions are indexed by live row.** Dead fibres are absent, so above a dead fibre the row
number and the physical id differ. The two are converted with `Utils/deadfibers.py`:
`live_fibre_ids` gives row → id, and `live_row_index` gives id → row.

Both flat products record the convention as `FIBIDS = 'physical'`. Files made before
2026-11-14 labelled fibres by row, so above the dead fibre on 2A (fibre 270) and 2B (fibre 49)
each fibre got its neighbour's correction. Those files are refused; rebuild them with
`clobber = true`.

### Checks reported after the fibre flat

`assess_fibre_flat` reads the header cards below and prints a summary under the wavelength and
sky stage's line, plus one line in the end-of-run report. The table shows the **sky scatter left
within each benchside after the flat**, measured on the science frames:
- per fibre, the median COUNTS over the central 80% of its wavelength range;
- per benchside, the robust scatter (1.4826 × MAD) of those levels, in %.

A frame counts only if the noise on one fibre's level is below 1%, so it can resolve the ceiling.
The table also gives the range of two other scatters: *raw* (no throughput correction) and
*tp only* (the RSS throughput alone), which is what a flat has to beat.

Two checks look at the lamp shape `W_i` itself, because a narrow dip in `W_i` becomes an
emission-like bump in every science spectrum divided by it:
- **narrow structure:** each fibre's `W_i` is divided by its 25-pixel running median, on the
  central 80% of its range. The robust rms of that ratio is reported, and dips deeper than 5%
  are counted;
- **twilight cross-check:** each twilight fibre, on a common wavelength grid, is divided by the
  median of its ±4 neighbours, which removes the solar spectrum. A `W_i` dip deeper than 2%
  that this ratio does not show at no less than half depth was put in by the lamp flat, not
  the fibre.

The pixel flat is checked too (`Flat.flatLlamas.assess_pixel_flat`): the share of corrected
pixels that sit at the clip floor, per detector. A detector, or a whole colour, far above the
rest means the lamp flat's fibre cores were lowered (cosmic-ray cleaning) or saturated. On
20261015_16 this share was 1.8% for green, against 0.01% for red.

The checks, from categorical to per-fibre:

| Check | Fires when |
|---|---|
| Fallback | a benchside used lamp-only throughput, fibres took the benchside-median T_i, or fibres were left uncorrected (`MASK_NOT_FLAT_FIELDED`) |
| Relative outlier | a benchside's T_i scatter is more than `TI_RELATIVE_OUTLIER` (1.5) × the median of the other benchsides of its colour |
| Relative: worse than the throughput | the sky scatter after the flat exceeds the scatter with the RSS throughput alone (`FFSA` > `FFST`) |
| Relative: clip floor | a pixel-flat detector, or a colour's median, has more than 5× the floor-clipped share of the others (above 0.1%) |
| Absolute ceiling | the sky scatter after the flat exceeds `FF_RESIDUAL_CEILING_PCT` (3%). This is **provisional**: it is set from what a working flat should leave (twilight-to-twilight repeatability is 0.3–1%), not tuned to current data. If it fails everywhere, the summary says so |
| Absolute: narrow structure | a benchside's `WINRMS` exceeds `NARROW_CEILING_PCT` (1%, provisional, set from twilight repeatability) |
| Twilight cross-check | more than `TWILIGHT_UNCONFIRMED_MAX` (20%, provisional) of a benchside's `W_i` dips deeper than 2% are missing from the twilight |
| Fibre outliers | a fibre's T_i is more than `TI_OUTLIER_SIGMA` (5) robust sigma from its benchside median |

### Header cards

| Where | Card | Meaning |
|---|---|---|
| each benchside extension of `fibre_flat_corrections.fits` | `TIMED`, `TIRMS`, `TIMAD` | median T_i; RMS and robust scatter about it, % (raw throughput, before flattening) |
| | `TINOUT`, `TINFALL` | fibres > 5 robust sigma from the median; fibres given the benchside-median T_i |
| | `WINRMS`, `WINDIP` | median narrow rms of `W_i`, %; dips deeper than 5% |
| | `WIDIPN`, `WIDIPTW` | `W_i` dips deeper than 2% tested against the twilight; the fraction it does not show |
| each extension of `pixel_maps.fits` | `NCORPIX`, `FCLIPLO`, `FCLIPHI` | pixels the flat corrects; % of them at the clip floor and ceiling |
| primary header of each `_FF` RSS | `FFSB<bs>`, `FFST<bs>`, `FFSA<bs>` | sky scatter within benchside `<bs>`: raw, with the RSS throughput only, and after the flat, % |
| | `FFSN<bs>` | noise on one fibre's sky level, % |
| | `FFNSKIP` | fibres without a correction |
| | `FFVER` | fibre-flat version; 2 = divides by `C_i / THRUPUT`; 3 = twilight colour shape; 4 = night-sky superflat |
| | `SFLAT`, `SFLATN`, `SFLATNF`, `SFLATWHY` | superflat source (`run` or `none`); frames and fields it was built from; why there is none |
| | `FFWSHAPE` | colour shape the flat used: `twilight`, `lamp` or `mixed` |
| primary header of `fibre_flat_corrections.fits` | `FFSHAPE`, `WSHAPE`, `NWLAMP`, `FFVER` | requested and used colour-shape source; fibres on the lamp shape; version |
| each benchside extension of `fibre_flat_corrections.fits` | `WSHAPE`, `NWLAMP` | the same, per camera |
| primary header of `fibre_flat_corrections.fits` | `SFLAT`, `SFLATN`, `SFLATNF`, `SFLATWHY`, `SFLATFIL` | as on the `_FF` products; the scale file |
| each benchside extension of `fibre_flat_corrections.fits` | `SFBENCH`, `SFRMS` | median superflat scale; robust scatter of `s_i` about it, % |
| FIBERMAP of each RSS | `THRUPUT` | the throughput the row was divided by when the RSS was written |
| primary header of each RSS | `TPSRC` | where `THRUPUT` came from: a twilight extraction, or `arc` |
