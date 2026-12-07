# The Llamas Pipeline

This repository contains Data Reduction Pipeline tools for the LLAMAS Integral Field Spectrometer

**Users of this pipeline are requested to cite Hughes et al. (in prep)**.

<details>
<summary>Citation</summary>

```bibtex
@unpublished{Hughes2026,
  author       = {Hughes, S. and Simcoe, R. and Furesz, G. and {the LLAMAS collaboration}},
  title        = {{The LLAMAS data reduction pipeline}},
  note         = {in preparation},
  year         = {2026}}
```

</details>

For instructions on installation, compilation, and runtime, please see below and the files in the Tutorials directory. Instructions will be kept as up to date as possible as the pipeline develops.

## 📖 Documentation

Full documentation for the pipeline — installation, the reduction workflow, the CubeViewer,
flux calibration, and dither stacking — is now available at:

**https://mit-kavli-institute.github.io/llamas-pyjamas/**

Tutorial videos for how to reduce your data can be found here:

**https://mit-kavli.box.com/s/75ffu9mx6d03wnf791hop71y6tl9g0bf**

## Version 1.1.0 release
The current release is **v1.1.0** (December 2026). It improves sky subtraction, mainly through a better fibre flat, and fixes several calibration problems:

- **Fibre flat colour from the twilight (FFVER 3).** Each fibre's colour response now comes from the same-night twilight instead of the lamp flat. On the October 2026 data this matched the night sky 2-4 times better and roughly halved the sky residual in the worst cameras. Cameras or fibres the twilight cannot measure keep the lamp shape. To keep the previous behaviour, set `fibre_flat_shape = lamp`.
- **Cut-short darks are left out.** A dark whose shutter closed early (more than 2% under the requested time) is no longer combined into the master dark; the pipeline warns and names the file.
- **Separate trace frames.** `red_trace_file`, `green_trace_file` and `blue_trace_file` let you trace a channel from a different frame than its flat, e.g. the night's twilight when the lamp flat saturates. The fibres move by 0.2-1 px between nights, so trace each night from its own frames.
- **Replaced blue cameras.** The arc bootstrap follows the slightly rotated blue 4A camera installed in September 2026, and small reference arcs for 2026-07-10 and 2026-09-23 ship with the pipeline.
- **macOS.** The GUIs no longer crash on macOS 26 with Qt 6.11.

To update an existing installation:

```bash
git checkout main
git pull
```

<details>
  <summary>Notes for v1.0.x users</summary>

  - Re-reduce with `clobber = true` (or a new output folder) to get the new fibre flat. Products from the two versions are never mixed.
  - Rebuild your sensitivity functions from standards reduced with v1.1.0, as the fibre flat changes the flux scale slightly.
</details>

<details>
  <summary>Version 1.0.1 (November 2026)</summary>

  v1.0.1 improved flat fielding, extraction and cosmic-ray handling, and added several new features. **Use the new mastercalib traces:** **https://mit-kavli.box.com/s/bl4hlknci5rvhfbiyzqmsidowwwfsoqf**
</details>

<details>
  <summary>Notes for v1.0.0 users</summary>

  - When you re-run a night that was reduced with v1.0.0, the pipeline will ask you to set `clobber = true` (or choose a new output folder), so that products from the two versions are never mixed.
  - Rebuild sensitivity functions from standards reduced with v1.0.1. The pipeline checks this for you.
  - Horne optimal extraction is now the default. To keep the previous behaviour, set `extraction_method = boxcar` in your config.
</details>

**If you are reducing data from the Nov/Dec 2024 commissioning run, please contact me directly at slhughes@mit.edu for additional support to reduce your observations**
<details>
  <summary>Commissioning files</summary>
  A different set of master traces and wavelength solutions are required to reduce the 2024 data due to changes made to the LLAMAS camera positions. They should be in the same locations of the repository described at the end of the README.
  
  The master traces required to run your framework are here: https://mit-kavli.box.com/s/sawx4silf56uh00fziilygx7uppaaqz0
  
  The wavelength solution required is here: https://mit-kavli.box.com/s/5d1eaz073ilrnwviaw9b2ufusgzqfqub
  
</details>

**If your data was observed following the 15th of Sept 2025 Blue camera failures please note that the pipeline handles this accordingly**

If your data has missing header information, you can run the `Postprocessing/fix_exposure_info.py` script to produce copies of your files with modified headers. Your observing log file can be fed into this script to aid the process.

Information regarding updates will be sent via email to those interested in using the mailing list below.

To join the mailing list:
https://mailman.mit.edu/mailman/listinfo/llamas-pipeline

or send a blank email to llamas-pipeline-join@mit.edu

You will then receive an email asking you to confirm your subscription request. Once completed, you will be subscribed to our mailing list.

## Installation instructions

To install the pipeline, first clone the repository and `cd` into the llamas-pyjamas directory that contains the README.md and poetry files

**This pipeline runs on python 3.12. we recommend making a new virtual environment prior to installation:** `conda create -n myenv python=3.12`

Run the command `pip install -e .` to begin the installation process. **Some additional packages may need to be pip-installed as development continues**

### Auxiliary Files

To run the current pipeline, two steps are required. First, **please download the mastercalib files from this location and have them in a folder named 'mastercalib' located within the llamas_pyjamas subfolder**: https://mit-kavli.box.com/s/bath5hhtjqsn3m89l7579u1ev4rk2xjo

**You will also need to download the slow_master_bias.fits and fast_master_bias.fits files** and keep a copy **within the Bias subfolder** to run the pipeline. They can be downloaded here: https://mit-kavli.box.com/s/sn4b27et5i3xvys1nazy6alv4ijwep1a 

Secondly, **download the wavelength solution file and place it in the LUT subfolder**, which can be downloaded from here: https://mit-kavli.box.com/s/v4kwlsx02nevnv5nw3p1i58lsxxoowe6

The final structure of your repo should look like this to run both the reduction script and the Quick Look GUI:

```
llamas-pyjamas/
└── llamas_pyjamas/
    ├── Arc/
    ├── Bias/
    │   └── slow_master_bias.fits
    │   └── fast_master_bias.fits
    ├── Cube/
    ├── Docs/
    ├── Extract/
    ├── File/
    ├── Flat/
    ├── Flux/
    ├── GUI/
    ├── Image/
    ├── LUT/
    │   └── LLAMAS_reference_arc.pkl
    ├── mastercalib/
    │   └── slow_master_bias.fits
    │   └── fast_master_bias.fits
    │   └── LLAMAS*trace.pkl files
    ├── Postprocessing/
    ├── QA/
    ├── example_config.txt
    ├── Trace/
    ├── Tutorials/
    └── Utils/
```
### Reduction script

To perform an end-to-end reduction of your data, use the example_config.txt file as guidance to construct your own configuration file. 

This config file uses paths to specify which calibration images should be used and which science files should be reduced. **List the file paths but do not put them in quotations**

**Science files to be reduced can be done as a batch process but will all use the same calibration files listed**

To run the script, first `cd llamas-pyjamas/llamas_pyjamas` and activate your Python environment where the pipeline is installed. Then run the command `python reduce.py 'path/to/your/config.txt'` to initiate the data reduction process.

The speed of reduction will vary depending on your machine specifications. If errors occur, there are log files produced within the Utils folder that can be helpful for diagnosing issues.

