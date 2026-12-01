# Sky-line LSF templates

Static per-camera templates of the residual left at bright OH lines after the per-line sky refine
(`Sky/skyLineRefine.py`). Each file holds, for one colour, one extension per camera (`1A` … `4B`)
with 8 slit-position bins × 41 offsets (−6 to +6 xshift px from the line peak). The refine fits
the template's amplitude line by line, so only the shape is fixed.

## Using them

In the reduction config:

```
sky_line_refine = true
sky_line_template = auto
```

`auto` picks, per colour, the file here with the same extraction method as the frame (header
`EXTMETH`) whose date range is nearest the frame's `DATE-OBS`. It warns if no file matches the
extraction method, or if the nearest file is more than 183 days from the frame. The file applied
is written to the RSS header as `SKYLTMPG` / `SKYLTMPR` / `SKYLTMPB`.

A path also works, e.g. `sky_line_template = /my/run/line_template_{channel}.fits`.

## Building one for your own run

Reduce the run once with `save_extraction_pkl = true`, then

```
python -m llamas_pyjamas.Sky.skyLineTemplate build <output_dir>/extractions --out <dir>
```

It uses frames of at least 900 s (at least 4 of them), builds from alternate frames and tests on
the others, and keeps a camera only if the held-out at-line residual drops by at least 3%. Point
`sky_line_template` at the files it writes. Profiles come from the sky fibres the sky model used
(`SKYONLY = T`) for pkls written by pipeline versions that record them; older pkls use all fibres.

## Provenance (primary header)

| key | meaning |
|---|---|
| `TNFRAME`, `TDATE0`, `TDATE1` | frames used and their first / last `DATE-OBS` |
| `EXTMETH` | extraction method of those frames |
| `PIPEVER` | pipeline commit that built the file |
| `SKYONLY` | profiles from sky fibres only |
| `NLINES` | calibration lines (listed in `HISTORY`, with the frame names) |
| `HOGAIN` | median held-out change of the at-line residual (per camera in each extension) |

## Files

| file | built from | EXTMETH | held-out change |
|---|---|---|---|
| `line_template_green_2026-10.fits` | 8 × 1800–2700 s, 2026-10-01/02 (ut20261001_02) | horne | −24% (cameras −16 … −32%) |
| `line_template_red_2026-10.fits` | same frames, 21 OH lines | horne | −14% (cameras −11 … −21%) |

Both were built from all fibres (`SKYONLY = F`; the pkls predate the sky-fibre record). There is
no blue template yet.

The LSF can change when the instrument is serviced or refocused. Rebuild after such a change, and
add the new files here with a new `YYYY-MM` tag; `auto` then chooses by date.
