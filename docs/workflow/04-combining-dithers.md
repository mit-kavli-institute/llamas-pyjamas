# Stage 4 — Combining the dithers

⟵ [Registration](03-registration.md) · Next: [Science products ⟶](05-science-products.md)

This is where the registered dithers of one field become a **single deep product** — a cube, a mosaic
image, and depth maps. The combine is built around an in-memory **super-RSS**.

Source: [`llamas_pyjamas/Combine/`](../../llamas_pyjamas/Combine/) —
[`superRSS.py`](../../llamas_pyjamas/Combine/superRSS.py),
[`coadd.py`](../../llamas_pyjamas/Combine/coadd.py),
[`cube.py`](../../llamas_pyjamas/Combine/cube.py),
[`combineField.py`](../../llamas_pyjamas/Combine/combineField.py)

## The idea: build the super-RSS, then take views of it

Rather than resample each exposure and stack images, the pipeline gathers **every fibre from every
dither** into one table — the *super-RSS* — tagged with its native wavelength, its inverse-variance
weight, its exposure, and its plate-solved RA/DEC. All the deliverables are then *views* of that one
table, and the (single) spatial/spectral resample happens only at the very end.

![Super-RSS: every fibre from every dither on the sky](images/fig_superrss_fibres.png)

*Every green fibre from the four J2151 dithers, plotted at its registered sky position and coloured by
dither. The small telescope offsets between dithers interleave the fibres and fill the
inter-lenslet gaps — this denser, irregular sampling is what the co-add resamples onto a grid.*

## Handling variable transparency

Weather changes between dithers, so each exposure has a different throughput. Before co-adding, the
combine can **scale every exposure to a common photometric system** using an in-field reference
source (the bright quasar/star): it measures that source's flux in each exposure and scales the
fainter (cloudier) ones up, adjusting the variance so inverse-variance weighting still down-weights
the noisier frames correctly.

![Per-exposure transparency scales](images/fig_transparency.png)

*Relative transparency scale per J2151 dither. On this field the corrections are small (±10 %) — but on
a night with passing cloud they matter, and they are always the right first step for relative
photometry.*

## Doing it in the CubeViewer (recommended)

```bash
python -m llamas_pyjamas.CubeViewer
```

**Combine ▸ Combine field into cube…** → pick the dithers from the observation log, and a small
options dialog appears:

![The combine options dialog](images/fig_gui_combine_options.png)

| Option | Meaning | Default |
|--------|---------|---------|
| **Kernel** | spatial gridding kernel shape (`gaussian` / `tophat`) | gaussian |
| **Kernel width** | the gridding scale (see box below): per channel, or one width for all | per channel (blue 0.75″, green and red 0.65″) |
| **Pixel scale** | output spaxel size | 0.5″ |
| **Units** | `sb` (surface brightness, for diffuse emission) or `flux` (per spaxel) | sb |
| **Weighting** | `ivar` (inverse-variance), `uniform`, or `exptime` | ivar |
| **Min coverage** | white-light floor, as a fraction of the deepest coverage (the cube keeps the full field) | 0 |
| **Outliers** | mask pixels bright in one exposure and absent from the others | on |
| **Dichroic crossover** | mask green redward and red blueward of 6950 Å | on |
| **Atmospheric refraction** | measure and correct the refraction of each exposure (data without a working ADC) | off |
| **Down-weight cameras** | e.g. `green:2B`: kept, but only fills where no other camera covers | none |
| **Exclude cameras** | e.g. `green:2B`: left out altogether | none |

It then builds a cube for **every** channel on one shared grid, opens it, and saves the cubes to
`reduced/combined/`. From there the whole spectrum is available at each spaxel, and the
[Extraction](05-science-products.md) and narrowband tools work directly. The lower options are
the same steps the command line takes ([below](#what-the-command-does-to-a-stack-by-default)).

Two things follow on a combined cube. The **1/variance** box beside the channel boxes weights the
white-light image along wavelength by the inverse of each plane's typical variance, which
down-weights sky lines; the effective wavelength is shown in the status bar. And the spectrum of
a circular aperture (Radius > 0) is drawn with a gray 1σ error curve, computed from the fibres in
the aperture (see [below](#errors-of-aperture-spectra-from-a-cube)); it needs the exposures'
RSS files, so a cube opened without them shows no error.

> **About the kernel FWHM.** The gridding kernel fills the inter-lenslet gaps and lands the irregular
> dithered fibres on a regular grid — but it also *softens the rendered image* (effective image PSF ≈
> √(source² + kernel²)). The per-channel defaults are the widths at which the noise of neighbouring
> pixels stayed uncorrelated in dithered data. Untick the box to set one width: ~0.9″ for faint
> **diffuse** emission (it acts as a near-matched filter), or ~0.5″ for a **sharper** view of compact
> structure, at the cost of more holes/noise in shallow-coverage regions. This kernel affects only the rendered cube/image — the point-source
> [optimal extraction](05-science-products.md) works in fibre space and is **not** softened by it.

## Doing it from the command line

[`combineField`](../../llamas_pyjamas/Combine/combineField.py) produces the same products headlessly:

```bash
# a deep cube for one field, transparency-scaled, all channels
python -m llamas_pyjamas.Combine.combineField \
    --dir /path/to/reduced/extractions --object J2151 --cube --scale-transparency

# a broadband (or narrowband) co-added IMAGE instead of a cube
python -m llamas_pyjamas.Combine.combineField \
    --dir /path/to/reduced/extractions --object J2151 --band 5000 6000 --units sb --png
```

Useful options: `--channels`, `--band LO HI`, `--units sb|flux`, `--weight ivar|uniform|exptime`,
`--kernel`, `--fwhm`, `--pixscale`, `--scale-transparency`, `--keep-bad-fibres`, `--stage`,
`--plane`, `-o out.fits`, `--png`. Outputs default to `reduced/combined/`. See
[Reference](07-reference.md#combinefield) for the full list.

### What the command does to a stack by default

- **Calibrated, registered input.** The command combines the flux-calibrated plane and
  refuses exposures that are not flux-calibrated or not registered (see
  [below](#which-file-of-each-exposure-is-combined) for the overrides). Calibrate and
  register first, then combine.
- **Outlier rejection across exposures.** A pixel of a spectrum is masked when it exceeds
  twice the brightest spectrum within 1″ in the other exposures by more than 6σ (cosmic rays
  the per-frame rejection missed). It needs at least four exposures; `--no-reject` turns it off.
- **Dichroic crossover.** Green redward and red blueward of 6950 Å are masked: a channel
  carries little light past the crossover and its flux calibration does not match the other
  channel's there. `--keep-crossover` keeps them.
- **Kernel width.** Without `--fwhm` the Gaussian kernel is 0.75″ in blue and 0.65″ in green
  and red (the widest of the channels combined): the widest kernel at which the noise of
  neighbouring 0.5″ pixels stayed uncorrelated in our dithered data. The best value depends
  on the seeing and the dither pattern, so check it on your own field.
- **Transparency scales** (`--scale-transparency`) use the brightest source alone, in a 3″
  aperture, and scale every exposure to the clearest one.

### Options for difficult data

- `--dar` corrects **differential atmospheric refraction**, for data taken without a working
  ADC. The walk of the reference source(s) with wavelength is measured in every exposure
  across all three channels, and each fibre is moved back by it when the image or cube is
  built. The correction is zero at 5700 Å, so the astrometry does not change.
- `--downweight-camera green:2B` keeps a poor camera but multiplies its variance by 10⁴, so it
  only fills the pixels that no other camera covers. Use it for a broadband image;
  `--exclude-camera` removes the camera altogether, which is safer for narrowband work.
- `--wave-weight` weights a band image along wavelength by the inverse of the typical variance
  at each wavelength, which down-weights sky lines. The weight is the same curve for every
  fibre, so the bandpass is the same across the image; its effective wavelength is written to
  the header as `LAMEFF`.

### Errors of aperture spectra from a cube

Neighbouring cube pixels are built from the same fibres, so their errors are correlated and the
cube's variance summed over an aperture is too small (about 2.3× for a 2″ aperture).
[`aperture_error`](../../llamas_pyjamas/Combine/spectrum.py) gives the error of such a spectrum
from the fibres that fall in the aperture instead. The fibre-space extractions (optimal
extraction, the standard-star aperture) are not affected.

### Which file of each exposure is combined

A reduction run with `keep_intermediate_rss = true` keeps three RSS files per exposure and
channel: the base `..._RSS_<ch>.fits`, the fibre-flat-fielded `..._RSS_<ch>_FF.fits` and the
residual-sky-cleaned `..._RSS_<ch>_FF_SKYSUB.fits`. (A default run keeps only the most-corrected
one, renamed `<exposure>_RSS_<ch>.fits`; its stage is recorded in the header.) Whichever of an
exposure's files you name or the viewer lists, the combine uses its **final** stage, each channel
separately; `--stage base|ff|ff_skysub` picks one explicitly. The cube header records `PLANE`
(`flam` or `skysub`), `RSSSTAGE` and the contributing files.

Registration and flux calibration write to that same final file, and the combine refuses inputs
it would otherwise combine wrongly:

- no `FLAM` in an exposure (pass `--plane skysub` to combine the instrumental plane on purpose);
- a registered solution sitting in another stage of the exposure;
- channels or exposures at different stages (`--allow-mixed-stage` overrides, recorded as `OVR_MIX`);
- a primary header that differs between an exposure's stages (`--allow-header-mismatch`, `OVR_HDR`);
- several exposures of which any has no registered astrometry (`--allow-unregistered`,
  `OVR_UREG`). Unregistered fibres sit at the rough header positions, which can be arcseconds
  off, so the exposures do not line up: sources are smeared or doubled, and the transparency
  scaling and outlier rejection cannot be trusted. Register the exposures first (CubeViewer,
  WCS menu). The refraction correction (`--dar`) is never run on unregistered exposures. In
  the CubeViewer the same case raises a warning that has to be confirmed.

A reduction registered and flux-calibrated before this (FLAM and FIBERWCS in the base files only)
is brought across with
`python -m llamas_pyjamas.Postprocessing.promote_final_rss /path/to/reduced/extractions --sensfunc STD_sensfunc.fits`
(`--dry-run` first). The sensfunc must be built from the standard at the same fibre-flat stage
as the science (CubeViewer records it; `--sensfunc-stage` declares it for an older sensfunc).

## What you get

- **Cube(s)** `reduced/combined/<field>_cube_{blue,green,red}.fits` — (RA, DEC, wavelength), with
  `VAR`, `COVERAGE`, `NEXP` extensions and a wavelength table. The cube header records the
  contributing RSS paths, so re-opening it rebuilds the super-RSS on the fly (no giant file needed).
- **Co-add image** (image mode) — a DS9-ready FITS with the same `VAR`/`COVERAGE`/`NEXP` maps.
- **Depth maps** — `COVERAGE` (fibres per pixel) and `NEXP` (distinct dithers), the deep-core /
  shallow-halo record shown on the [overview page](README.md#what-stacking-a-dithered-field-means-here).
  The co-add image shows the **full field of view** by default (every spaxel any exposure covers).
  The shallow halo is noisier and can be biased right at partial-coverage edges; pass
  `--min-coverage-frac 0.7` to mask spaxels shallower than 70 % of the peak `NEXP` (deep core only).
  The cube always keeps every spaxel.

Broken fibres (a couple per exposure that read strongly negative) are masked as *no-data* by default so
they don't punch holes in the co-add; pass `--keep-bad-fibres` to disable that.

## A caveat: sky-subtraction striping

The faint **diagonal striping** you may see in a deep co-add is an *additive* per-detector
sky-subtraction residual, not a transparency effect — so transparency scaling correctly does not
remove it. Because it is coherent across dithers, it does not average down with more exposures either.
It is an upstream sky-subtraction issue; the combine is faithfully co-adding the input residuals.
Clean diffuse work at the faintest levels is gated by that (separate, ongoing) sky work.

⟵ [Registration](03-registration.md) · Next: [Science products ⟶](05-science-products.md)
