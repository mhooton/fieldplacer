# goibniu

![Alt text](goibniu.png)

## Overview

`predict_target_precision.py` predicts the photometric precision achievable for a target and optimizes detector positioning to maximize precision while accounting for bad pixels. It was written for SPIRIT on SPECULOOS-South, which is still the default, and works with [any other imaging instrument](#other-instruments) once you have described it with `setup_instrument.py`.

## What It Does

1. **Queries Gaia** for the target star and potential comparison stars in the field
2. **Applies proper motion corrections** to propagate star positions to the current epoch
3. **Optimizes target placement** on the detector by:
   - Testing positions across the detector at configurable grid spacing using parallel processing
   - Filtering comparison stars by magnitude range and detector boundaries
   - Checking for bad pixel contamination in apertures
   - Computing predicted precision with [mphot](https://github.com/ppp-one/mphot)
   - Selecting the position that maximizes precision while staying far from bad pixels and edges
4. **Generates visualizations and reports** showing optimal positioning strategy

## Installation

```bash
conda env create -f environment.yml
conda activate goibniu-mphot
```

This needs Python 3.11 or later, because of mphot. `requirements.txt` describes the older environment, which does not have mphot and so only works with `--precision ranking` or `--precision spirit_tree`. Photutils and twirl are only needed to describe an instrument from an image.

To run the tests, which need mphot but no network or server access:

```bash
python -m unittest discover tests
```

## Directory Structure

```
goibniu/
├── src/
│   ├── predict_target_precision.py      # Main entry point
│   ├── setup_instrument.py              # Describes a new instrument
│   ├── instrument_profile.py            # Instrument settings, their limits and checks
│   ├── fits_reader.py                   # Reads instrument settings from FITS headers
│   ├── image_analysis.py                # Plate solving, star widths and throughput from an image
│   ├── precision_models.py              # Choice of precision model
│   ├── noise_model.py                   # Precision from mphot
│   ├── paths.py                         # Directory path definitions
│   ├── config.py                        # Configuration loading
│   ├── credentials.py                   # Server credentials (add to .gitignore)
│   ├── gaia_queries.py                  # Gaia DR2 catalogue queries
│   ├── coordinate_utils.py              # Coordinate transformations and WCS
│   ├── bad_pixel_handling.py            # Bad pixel map management
│   ├── comparison_star_selection.py     # Comparison star filtering logic
│   ├── precision_prediction.py          # Model inference and magnitude conversions
│   ├── optimization.py                  # Position optimization with parallelization
│   ├── visualization.py                 # Plot generation
│   ├── batch_processing.py              # Batch mode and resume functionality
│   └── utils.py                         # Utility functions
├── configs/
│   ├── config.json
│   └── precision_prediction_model.joblib
├── ref_images/
│   └── spirit.fits                      # Reference FITS for detector WCS
├── BPMs/
│   └── 1_BadPixelMap_YYYYMMDD.fits     # Downloaded bad pixel maps
├── target_lists/
│   └── targets.txt                      # Target lists for batch processing
└── runs/
    ├── {gaia_id}_{YYYYMMDD}/            # Single target runs
    └── batch_{YYYYMMDD}/                # Batch runs
```

Also:

- `instruments/`: one JSON profile per instrument, and throughput curves in `instruments/curves/`
- `tools/check_noise_model.py`: compares mphot's predictions with real light curves

## Code Structure

The codebase is modularized into functional components:

- **paths.py**: Centralizes all directory path definitions (configs, BPMs, reference images, output runs)
- **config.py**: Loads JSON configuration and extracts detector parameters from reference FITS
- **credentials.py**: Stores server credentials (excluded from git)
- **gaia_queries.py**: Handles Gaia DR2 queries with proper motion propagation and 2MASS crossmatching
- **coordinate_utils.py**: WCS creation, sky-to-pixel transformations, proper motion propagation
- **bad_pixel_handling.py**: Downloads latest BPM from server via SSH, loads BPM, checks aperture contamination
- **comparison_star_selection.py**: Filters comparison stars by magnitude, position, and bad pixel contamination
- **precision_prediction.py**: Handles magnitude conversions, and runs the old Decision Tree model
- **optimization.py**: Parallelized grid search across detector positions
- **visualization.py**: Creates sky survey visualizations and precision maps
- **batch_processing.py**: Manages batch runs, CSV summaries, and resume functionality
- **utils.py**: Helper functions (type conversions, directory creation)

## Usage

### Single Target Mode

```bash
# Basic optimization
python src/predict_target_precision.py --target 1234567890 --optimize

# With all outputs
python src/predict_target_precision.py --target 1234567890 --optimize --save --viz --map

# Centered prediction (non-optimized), using the same comparison star selection as the optimizer
python src/predict_target_precision.py --target 1234567890 --centered
```

### Batch Processing Mode

```bash
# Process multiple targets from a list
python src/predict_target_precision.py --batch targets.txt --optimize --save --viz --map

# Resume an interrupted batch from a specific date
python src/predict_target_precision.py --batch targets.txt --resume 20250120 --optimize --save --viz

# Resume and skip failed targets (don't retry them)
python src/predict_target_precision.py --batch targets.txt --resume 20250120 --skip-failed --optimize
```

**Target list format** (space or comma-separated, Gaia ID in 3rd column):
```
Sp0000-1245  00002867-1245153 2421137424841635840  0.1193751 -12.7542112 ...
Sp0000-0533  00003477-0533070 2443091236074493824  0.1449558  -5.5520516 ...
```

### Command-Line Arguments

**Target Selection (required, mutually exclusive):**
- `--target GAIA_ID` - Process single target by Gaia DR2 source ID
- `--batch FILENAME` - Process multiple targets from file in `target_lists/`

**Operation Modes:**
- `--optimize` - Run position optimization (recommended)
- `--centered` - Run centered prediction without optimization
- `--save` - Save results to JSON file
- `--viz` - Create sky survey visualization with optimal positioning
- `--map` - Create precision map showing precision across detector

**Batch Resume Options:**
- `--resume YYYYMMDD` - Resume batch from specified date (e.g., `--resume 20250120`)
- `--skip-failed` - Skip retrying failed targets when resuming (default: retry failed targets)
- `--force-config` - Override configuration validation errors when resuming (not recommended)

**Instrument:**
- `--instrument NAME` - Use a profile from `instruments/` (or a path to one). Default: SPIRIT
- `--precision {mphot,ranking,spirit_tree}` - Use a different precision model from the profile's
- `--rotate DEGREES` - Turn the detector from its usual orientation, from north through east

## Other Instruments

Describe your instrument once, with `setup_instrument.py`. This saves a profile in `instruments/`, which you then use by name. `instruments/speculoos_Iz.json` (the SPECULOOS-South CCD cameras with the I+z filter) is an example.

```bash
# From an image taken with the instrument
python src/setup_instrument.py mycamera --fits image.fits

# By hand
python src/setup_instrument.py mycamera --manual

# Then
python src/predict_target_precision.py --instrument mycamera --target 1234567890 --optimize --save --viz
```

Both ways ask about anything missing or doubtful. For scripts, `--yes` asks nothing, and `--set NAME=VALUE` gives a setting (`--help` lists them all).

### From an image

| The image has | What happens |
|---|---|
| Everything in its header | The settings are shown for you to confirm |
| Keywords under other names or in other units | Common alternatives are recognised |
| No plate solution, or one that disagrees with the optics | It is plate-solved with Gaia, if the position and pixel scale are known |
| No seeing | It is measured from the stars, and used to suggest an aperture |
| No throughput calibration | The brightness of stars is compared with predictions, to correct a guessed throughput or reveal a wrong gain |

Use a dark-subtracted image with plenty of unsaturated stars, taken with the binning and windowing you will observe with. Some things are never in a header: give the bad pixel map with `--bad-pixel-map`.

Each value's origin is saved in the profile under `sources`, with any that nobody has confirmed.

### Orientation

For manual entry, the rotation is the direction of the top of the image, from north through east: 0 if north is up, 90 if east is up. The image is mirrored if east is on the right when north is up.

Goibniu assumes that the detector always has the same orientation. If your mount turns the image by 180° at the meridian, say so when asked, and use `--rotate 180` for the other side. If your camera can be turned, `--rotate` gives any other angle.

### Precision models

| Model | Needs | Gives |
|---|---|---|
| `mphot` | Telescope, camera and throughput | Precision, exposure time and sources of noise |
| `ranking` | Only the detector, band and aperture | The position with the brightest comparison stars, but no precision |
| `spirit_tree` | SPIRIT | Precision, from a Decision Tree trained on SPIRIT data. Only kept to compare with `mphot` |

`mphot` calculates the noise of the target and of each comparison star, and leaves out comparison stars that would saturate. `mphot` and `ranking` treat positions within 1% (or 0.01 mag) of the best as equally good, and choose the one furthest from bad pixels and edges.

`mphot` is used for SPIRIT too. `--precision spirit_tree` gives the Decision Tree's results, as in versions before December 2026.

mphot predicts random noise only. Slow systematic errors are not included, so real light curves are usually noisier. `tools/check_noise_model.py` compares the predictions with SPECULOOS light curves.

### Precision Prediction

mphot calculates the photon noise, scintillation, sky, dark current and read noise of the target and of each comparison star, which are then combined. See [Precision models](#precision-models).

`--precision spirit_tree` uses a trained Decision Tree regressor instead, with features:
- Number of comparison stars
- Target zYJ magnitude
- Combined magnitude of comparison stars
- Target effective temperature

Model file: `configs/precision_prediction_model.joblib`

## Troubleshooting

**"No comparison stars found in magnitude range"**
- Target may be isolated or in sparse field
- Adjust `comparison_star_limits` in config to widen magnitude range

**"The mphot precision model needs the mphot package"**
- Use the environment in `environment.yml`. In a Docker image, add `mphot==2.0.0` to its requirements

**"No valid positions found"**
- Detector may be too contaminated with bad pixels
- Try reducing `aperture.radius_pixels` or `edge_padding_pixels`
- Check that bad pixel map is correct

**"Bad pixel map ... but the detector is ..."**
- The map is for a different instrument, or for images with different binning or windowing

**"None of the stars found in the image could be matched"**
- Check that the header's position and pixel scale are right, or give them with `--position` and `--set detector.pixel_scale_arcsec=`
- Use a dark-subtracted image, as hot pixels can be mistaken for stars

**"Stars in the image are ... times as bright as predicted"**
- The usual cause is a `GAIN` that is not in electrons per ADU. `ref_images/spirit.fits` is an example: it gives 1.1, but the true value is about 5.1, and its read noise and dark current are too low by the same factor

**"Target star not found in query results"**
- Gaia DR2 ID may be incorrect
- Target may not have 2MASS crossmatch (required for J-band magnitude)

**SSH connection fails for BPM download**
- Verify SSH key authentication is set up for the server
- Check `credentials.py` has correct hostname and username
- Set `use_latest_BPM: false` and use local bad pixel map

**"Object of type PosixPath is not JSON serializable"**
- Path objects need converting to strings before JSON serialization
- This has been fixed in the modularized version

**Visualization shows wrong orientation**
- Survey image orientation may differ from detector
- This is cosmetic only; optimal positioning calculations are correct

**"Batch metadata not found" when resuming**
- The batch directory may be from an older version before metadata was saved
- Cannot safely resume - start a new batch

**"Configuration mismatch detected" when resuming**
- Current config differs from original batch parameters
- Either restore original config or use `--force-config` (not recommended)
- Mixing different parameters in one batch invalidates scientific consistency

**Resume completed but some targets still FAILED**
- Transient failures (network issues) may succeed on retry
- Persistent failures (no comparison stars, bad Gaia ID) will fail again
- Check `error_message` column in CSV for details
- Use `--skip-failed` on subsequent resumes to stop retrying persistent failures

**Gaia password warnings appearing multiple times**
- This is harmless - one warning per parallel worker
- Suppress with `warnings.filterwarnings('ignore', message='.*passwords.*inactivated.*')` at top of `gaia_queries.py`

## Performance Notes

- **Parallelization**: Grid search uses all CPU cores via `joblib`. Typical speedup: 4-8× on modern multi-core systems
- **Grid spacing**: Smaller values (1-2 pixels) are more thorough but slower. Values of 3-5 pixels provide good balance
- **Detector size**: Processing time scales with detector area and grid density. Typical 1024×1280 detector with spacing=3 takes ~30-60 seconds per target on modern hardware
- **Batch processing**: Processes targets sequentially. Use batch mode for unattended overnight runs
- **Gaia queries**: Can be slow (several minutes per target) due to complex joins with 2MASS. This is the main bottleneck, not the grid search

## Citation

If you use this tool in published research, please cite:
- Gaia DR2 catalog (Gaia Collaboration et al. 2018)
- 2MASS catalog (Skrutskie et al. 2006)
- mphot (Pedersen et al. 2024), if you used the `mphot` model
- SPECULOOS project (Delrez et al. 2018)