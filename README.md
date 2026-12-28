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

## Version 1.2.0 release
The current release is **v1.2.0** (December 2026). It improves the error model, the fibre flat and the sky subtraction, and adds tools for stacking dithered fields:

- **Errors from the extraction's own weights.** The `ERROR` of optimally extracted spectra now uses the weights of the extraction for the read, dark and shot noise, instead of a fixed aperture.
- **Night-sky superflat (FFVER 4).** Each fibre's level in the fibre flat is set from the night's own science frames when there are enough of them (`superflat = auto`).
- **Sky subtraction.** The continuum floor is removed with a per-camera template and a per-fibre offset by default, and bright sky lines are refined in a wider window with inverse-variance weights.
- **Multi-exposure sky for the red channel (optional).** For dithered observations of one field, `sky_empirical_2d = true` builds the sky of each fibre from the other exposures of the same fibre. It removes most of the OH residuals in red, but needs at least five exposures and dithers larger than your sources: a fibre that holds a source in most exposures loses part of it.
- **Stacking.** `combineField` now rejects single-exposure outliers across the exposures, masks each channel past the dichroic crossover, and has per-channel kernel defaults. New options correct differential atmospheric refraction per exposure (`--dar`), down-weight a poor camera (`--downweight-camera`) and weight a band image along wavelength (`--wave-weight`). See [Combining dithers](docs/workflow/04-combining-dithers.md).
- **CubeViewer.** The combine dialog offers the same stacking options, with the same defaults. The white-light image of a cube can be weighted by inverse variance, and the spectrum of a circular aperture on a cube is drawn with its error.
- **Unregistered exposures are not combined.** Combining several exposures stops if any of them has no registered astrometry, since they would not line up. Register them first, or override with `--allow-unregistered` (in the CubeViewer, by confirming a warning).
- **Sensitivity functions.** Standards are summed in an aperture that follows the star with wavelength, and the fit runs straight across the stellar lines it leaves out.
- **Narrowband images.** A new module builds PSF-subtracted narrowband images from a combined cube.
- **Provenance.** Every product records the git commit of the code that made it (`GITVER`).

To update an existing installation:

```bash
git checkout main
git pull
```

<details>
  <summary>Notes for v1.1.0 users</summary>

  - Re-reduce your nights with `clobber = true` (or a new output folder): the errors, the fibre flat and the sky subtraction all change.
  - Rebuild your sensitivity functions from standards reduced with v1.2.0.
  - v1.1.0 improved sky subtraction, mainly through a fibre flat whose colour comes from the twilight (FFVER 3), left cut-short darks out of the master darks, added the `{channel}_trace_file` keys, followed the replaced blue cameras in the arc bootstrap, and fixed a GUI crash on macOS 26.
</details>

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

