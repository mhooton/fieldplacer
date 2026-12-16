# fieldplacer

![Goibniu, the smith god of Irish myth, at his anvil](goibniu.png)

Fieldplacer finds the best place on your detector for a target and its comparison stars, for precise differential photometry.

It was called goibniu until December 2026, after the smith god in the picture.

## Overview

`predict_target_precision.py` predicts the photometric precision achievable for a target and optimizes detector positioning to maximize precision while accounting for bad pixels. It was written for SPIRIT on SPECULOOS-South, which is still the default, and works with [any other imaging instrument](#other-instruments) once you have described it with `setup_instrument.py`.

## What It Does

1. **Queries Gaia** for the target star and potential comparison stars in the field
2. **Applies proper motion corrections** to propagate star positions to the current epoch
3. **Optimizes target placement** on the detector by:
   - Testing positions across the detector at configurable grid spacing using parallel processing
   - Filtering comparison stars by magnitude range and detector boundaries
   - Checking for bad pixel contamination in apertures
   - Leaving out comparison stars whose apertures overlap the target's, or each other's
   - Computing predicted precision with [mphot](https://github.com/ppp-one/mphot)
   - Selecting the position that maximizes precision while staying far from bad pixels and edges
4. **Warns about other stars** that put light in the target's aperture
5. **Generates visualizations and reports** showing optimal positioning strategy

## Installation

```bash
conda env create -f environment.yml
conda activate fieldplacer
```

This needs Python 3.11 or later, because of mphot. Photutils and twirl are only needed to describe an instrument from an image.

Stars come from the online Gaia archive, so nothing else needs to be set up. See [Star catalogue](#star-catalogue) if you want to work offline.

To run the tests, which need mphot but no network or server access:

```bash
python -m unittest discover tests
```

## Directory Structure

```
fieldplacer/
├── src/
│   ├── predict_target_precision.py      # Main entry point
│   ├── setup_instrument.py              # Describes a new instrument
│   ├── instrument_profile.py            # Instrument settings, their limits and checks
│   ├── fits_reader.py                   # Reads instrument settings from FITS headers
│   ├── observatories.py                 # Recognises telescopes and sites from their headers
│   ├── image_analysis.py                # Plate solving, star widths and throughput from an image
│   ├── precision_models.py              # Choice of precision model
│   ├── noise_model.py                   # Precision from mphot
│   ├── paths.py                         # Directory path definitions
│   ├── config.py                        # Configuration loading
│   ├── gaia_queries.py                  # Star catalogue queries
│   ├── blends.py                        # Finds stars that put light in the target's aperture
│   ├── coordinate_utils.py              # Coordinate transformations and WCS
│   ├── bad_pixel_handling.py            # Bad pixel maps
│   ├── comparison_star_selection.py     # Comparison star filtering logic
│   ├── optimization.py                  # Position optimization with parallelization
│   ├── visualization.py                 # Plot generation
│   ├── batch_processing.py              # Batch mode and resume functionality
│   └── utils.py                         # Utility functions
├── configs/
│   └── config.json
├── ref_images/
│   └── spirit.fits                      # Reference FITS for detector WCS
├── BPMs/
│   └── 1_BadPixelMap_20251217.fits     # Bad pixel maps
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
- **gaia_queries.py**: Handles Gaia queries with proper motion propagation and 2MASS crossmatching
- **blends.py**: Finds stars that put light in the target's aperture
- **coordinate_utils.py**: WCS creation, sky-to-pixel transformations, proper motion propagation
- **bad_pixel_handling.py**: Loads bad pixel maps, checks apertures for bad pixels
- **comparison_star_selection.py**: Filters comparison stars by magnitude, position, overlap and bad pixels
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
- `--precision {mphot,ranking}` - Use a different precision model from the profile's
- `--bad-pixel-map FILE` - Use this bad pixel map instead of the instrument's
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
| Keywords under other names or in other units | Common alternatives are recognised, including units given in a keyword's comment |
| No telescope size or altitude | They are filled in for Las Cumbres and ESO telescopes, or any site that astropy knows |
| No plate solution, or one that disagrees with the optics | It is plate-solved with Gaia, if the position and pixel scale are known |
| No seeing | It is measured from the stars, and used to suggest an aperture |
| No throughput calibration | The brightness of stars is compared with predictions, to correct a guessed throughput or reveal a wrong gain |

Use a dark-subtracted image with plenty of unsaturated stars, taken with the binning and windowing you will observe with. Some things are never in a header: give the bad pixel map with `--bad-pixel-map`.

Each value's origin is saved in the profile under `sources`, with any that nobody has confirmed.

Real headers from these are part of the tests:

| Source | Usually still missing for `mphot` |
|---|---|
| Las Cumbres 0.35 m, 0.4 m, 1 m and 2 m, raw and processed (BANZAI) | Obstruction (except 0.35 m), dark current. Raw 1 m images also have no gain |
| ESO: EFOSC2, FORS2, HAWK-I, OmegaCAM, SOFI, VIMOS, VIRCAM, WFI, SPECULOOS | Saturation level, dark current |
| CTIO DECam, CFHT MegaCam, Subaru HSC | Obstruction, and the exact filter curve |
| MaxIm DL, ACP, Astra and Voyager | Read noise, dark current and saturation level |

N.I.N.A. and INDI (KStars) headers are supported from their documentation, but have not been tested with real files. No header gives the throughput or the time between exposures.

Images from cameras with several chips need `--extension`, as each chip is a separate instrument to fieldplacer. Filters are not always what their names suggest: `R` and `r` are different filters, and `zs` is narrower than `z`. If fieldplacer does not know yours, give a CSV file, or its name in the [SVO Filter Profile Service](http://svo2.cab.inta-csic.es/theory/fps), e.g. `--set throughput.filter=Paranal/HAWKI.Ks`. Use a curve for the filter alone, as some there include the detector.

### Orientation

For manual entry, the rotation is the direction of the top of the image, from north through east: 0 if north is up, 90 if east is up. The image is mirrored if east is on the right when north is up.

Fieldplacer assumes that the detector always has the same orientation. If your mount turns the image by 180° at the meridian, say so when asked, and use `--rotate 180` for the other side. If your camera can be turned, `--rotate` gives any other angle.

### Precision models

| Model | Needs | Gives |
|---|---|---|
| `mphot` | Telescope, camera and throughput | Precision, exposure time and sources of noise |
| `ranking` | Only the detector, band and aperture | The position with the brightest comparison stars, but no precision |

`mphot` calculates the noise of the target and of each comparison star, and leaves out comparison stars that would saturate. `mphot` and `ranking` treat positions within 1% (or 0.01 mag) of the best as equally good, and choose the one furthest from bad pixels and edges.

### Using the predicted precision

Fieldplacer does not decide whether a precision is good enough. That depends on what you are observing, so judge it yourself, and compare some predictions with your own light curves.

**Trust comparisons more than absolute values:**

- **One position with another** is the most reliable comparison, as it is the same star on the same night with different comparison stars.
- **One field with another** is reliable if the predictions differ clearly. Conditions change from night to night, so small differences mean little.
- **The precision itself** depends on how well the profile matches your instrument. Expect real noise to be higher than predicted.

The comparisons hardly depend on the details of the instrument. In predictions for 45 fields, halving or doubling the throughput or read noise changed the precision by up to 40%, but the position chosen was never more than 3% worse than the best one. So a profile with approximate values is still useful for choosing positions and fields.

Absolute values need a profile that matches your instrument. They also leave out slow trends from the atmosphere, the detector and the star itself. To check them, compare with real light curves (`tools/check_noise_model.py` does this for SPECULOOS pipeline files), and adjust `throughput.scale` if stars are fainter than predicted. The `setup_instrument.py` program offers to do this from an image.

### Other stars in the target's aperture

Fieldplacer warns you about any star that adds at least 1% to the light in the target's aperture. Moving the target on the detector does not help, but you may want a smaller aperture or better seeing, and such a star makes transits look shallower. Its light is not included in the predicted precision.

The fraction is an estimate. It compares the stars in the Gaia G band, not in your filter, and assumes the typical seeing in the instrument's profile. Pairs too close for Gaia to separate are not found.

### Throughput

Give the throughput of the mirrors, lenses and detector as the name of a supplied curve, a CSV file (wavelength in microns, fraction), or a single number. A single number is a poor approximation for filters that let through light beyond 1 micron, where CCD and CMOS detectors see little. The supplied curves are from mphot (MIT licence).

## Configuration File

`configs/config.json` controls detector parameters, bad pixel map source, and analysis settings for SPIRIT. Its settings replace those in `instruments/spirit.json`, which also has the telescope, camera and throughput that mphot needs. Any of those can be changed here too, e.g. `"conditions": {"seeing_arcsec": 1.5}`.

With `--instrument`, or `"instrument": "NAME"` in this file, only `runs_dir`, `use_local_db` and `teff_fallback` are used, and everything else comes from the profile.

Results go in `runs/`. To put them somewhere else, set `runs_dir` here or the environment variable `FIELDPLACER_RUNS_DIR`.

```json
{
  "teff_fallback": 3000.0,
  "reference_image": "spirit.fits",
  "detector": {
    "bad_pixel_map_path": "1_BadPixelMap_20251217.fits",
    "edge_padding_pixels": 10
  },
  "comparison_star_limits": {
    "fainter_limit": 4.2,
    "brighter_limit": -0.6
  },
  "aperture": {
    "radius_pixels": 6
  },
  "optimization": {
    "grid_spacing_pixels": 3
  }
}
```

**Note:** `reference_image` and `bad_pixel_map_path` should be filenames only (not full paths). The code automatically looks in `ref_images/` and `BPMs/` directories.

## Star Catalogue

Fieldplacer uses the online Gaia archive, unless you have a local database. The archive can be slow, and at times it fails. Fieldplacer then tries again, waiting longer each time.

For a few targets, the archive is all you need. For long target lists, a local database saves a lot of time.

With a local database, fieldplacer needs no network to choose positions. Set the environment variable `GAIADATABASEPATH` to where it is. `"use_local_db": false` in `config.json` goes back to the archive. The database must be in SQLite, with one table for each degree of declination (named `-61_-60`, for example), and these columns:

| Column | Meaning |
|---|---|
| `source_id`, `dr2_source_id` | Gaia DR3 and DR2 IDs. Targets are looked up by their DR2 ID |
| `ra`, `dec`, `pmra`, `pmdec` | Position at epoch 2016.0 (degrees) and proper motion (mas/year) |
| `phot_g_mean_mag`, `g_rp`, `bp_rp` | Gaia G magnitude, and G−RP and BP−RP colours |
| `teff_gspphot` | Temperature (K) |
| `j_m` | 2MASS J magnitude |

Give targets by their Gaia DR2 ID. Some stars have a different ID in DR3 or DR4.

## Outputs

### Single Target Mode
Creates directory: `runs/{gaia_id}_{YYYYMMDD}/`

**1. Optimization Results JSON** (`optimization_{gaia_id}.json`)
```json
{
  "gaia_id": 1234567890,
  "status": "SUCCESS",
  "timestamp": "2025-01-20T14:30:45.123456",
  "optimal_x": 512.0,
  "optimal_y": 640.0,
  "detector_center_ra": 123.456789,
  "detector_center_dec": -45.678901,
  "target_ra": 123.456000,
  "target_dec": -45.677000,
  "target_offset_x": 14.0,
  "target_offset_y": -20.0,
  "target_offset_ra_arcsec": -4.81,
  "target_offset_dec_arcsec": 6.45,
  "precision": 0.001234,
  "n_comparison_stars": 5,
  "combined_mag": 12.34,
  "target_jmag": 10.5,
  "target_teff": 3500.0,
  "distance_to_hazard": 25.3,
  "reference_image": "spirit.fits",
  "bad_pixel_map": "1_BadPixelMap_20251020.fits",
  "processing_time_seconds": 45.2,
  "error_message": ""
}
```

**2. Precision Map FITS** (`precision_map_{gaia_id}_{ref}_{bpm}.fits`)
- 2D FITS image showing predicted precision at each detector position
- Grid spacing matches `grid_spacing_pixels` setting
- NaN values indicate invalid positions (bad pixels, no comparison stars, edge violations)

**3. Precision Map PNG** (`precision_map_{gaia_id}_{ref}_{bpm}.png`)
- Colormap visualization of precision across detector
- Red regions: invalid positions
- Colorbar: valid precision values (lower = better)
- Black dashed box: edge padding boundary
- Black X: optimal position

**4. Optimization Visualization PNG** (`optimization_viz_{gaia_id}_{ref}_{bpm}.png`)
- DSS2 Red sky survey background image
- Red star + circle: target with aperture
- Blue stars + circles: comparison stars with apertures and Gaia IDs
- Green dashed box: detector field of view at optimal position
- Green X: detector center position
- RA/Dec axes for absolute positioning

The directory name also has any `--instrument`, `--precision` and `--rotate` options. The JSON file also has the instrument, precision model, catalogue band, target magnitude in that band, the comparison stars' Gaia IDs and any stars that put light in the target's aperture, plus the exposure time and sources of noise for `mphot`. `precision` is `null` for `ranking`.

### Batch Processing Mode
Creates directory: `runs/batch_{YYYYMMDD}/`

**1. Batch Metadata JSON** (`batch_metadata.json`)

Records batch configuration for consistency when resuming:
```json
{
  "batch_date": "20250120",
  "created_timestamp": "2025-01-20T14:30:45.123456",
  "target_list": "targets.txt",
  "bad_pixel_map": "1_BadPixelMap_20250119.fits",
  "reference_image": "spirit.fits",
  "aperture_radius": 6,
  "grid_spacing": 3,
  "edge_padding": 10,
  "detector_width": 1024,
  "detector_height": 1280
}
```

**2. Batch Summary CSV** (`batch_summary_{YYYYMMDD}.csv`)

Consolidated results for all targets with columns:
- `gaia_id` - Gaia DR2 source ID
- `status` - SUCCESS or FAILED
- `timestamp` - ISO format timestamp
- `target_ra`, `target_dec` - Target sky coordinates (degrees)
- `optimal_x`, `optimal_y` - Optimal detector position (pixels)
- `detector_center_ra`, `detector_center_dec` - Detector center coordinates (degrees)
- `target_offset_x`, `target_offset_y` - Offset from detector center (pixels)
- `target_offset_ra_arcsec`, `target_offset_dec_arcsec` - Offset of the target from the detector center, east and north (arcseconds on the sky, not a difference in RA coordinate)
- `precision` - Predicted photometric precision
- `n_comparison_stars` - Number of usable comparison stars
- `combined_mag` - Combined magnitude of comparison stars
- `target_jmag` - Target J-band magnitude
- `target_teff` - Target effective temperature (K)
- `distance_to_hazard` - Distance to nearest bad pixel or edge (pixels)
- `reference_image` - Reference FITS file used
- `bad_pixel_map` - Bad pixel map file used
- `processing_time_seconds` - Processing time per target
- `error_message` - Error description (if failed)
- `instrument`, `precision_model`, `band`, `target_mag`, `exposure_time_s`, `bin_minutes`, `rotate_deg` - Settings used, and the exposure time that mphot chose
- `blended_light` - Light from other stars in the target's aperture, as a fraction of the target's (empty if it could not be checked)

**3. Individual Target Directories** (`{gaia_id}_{YYYYMMDD}/`)

Same outputs as single target mode for each successfully processed target.

## Resuming Interrupted Batches

Batch processing can be interrupted by network failures, connection drops, or other issues. The resume feature allows you to continue where you left off without reprocessing successful targets.

### How Resume Works

1. **Automatic State Tracking**: Each batch creates a `batch_metadata.json` file recording:
   - Bad pixel map used
   - Reference image
   - Critical parameters (aperture, grid spacing, edge padding, detector size)

2. **Consistency Validation**: When resuming, the code verifies that current parameters match the original batch. This prevents mixing results from different configurations.

3. **Progress Detection**: Reads `batch_summary_{YYYYMMDD}.csv` to identify:
   - `SUCCESS` targets (skip by default)
   - `FAILED` targets (retry by default)

4. **Appends Results**: New results are appended to the existing CSV, maintaining a complete record.

### Resume Examples

**Basic resume (retry failed targets):**
```bash
# Original batch started on Jan 20, interrupted
python src/predict_target_precision.py --batch targets.txt --optimize --save --viz

# Resume on Jan 21 or later
python src/predict_target_precision.py --batch targets.txt --resume 20250120 --optimize --save --viz
```

**Skip failed targets:**
```bash
# Don't retry targets that failed previously
python src/predict_target_precision.py --batch targets.txt --resume 20250120 --skip-failed --optimize
```

**Override configuration validation:**
```bash
# Force resume even if parameters changed (not recommended)
python src/predict_target_precision.py --batch targets.txt --resume 20250120 --force-config --optimize
```

### Resume Validation

The code validates that critical parameters match between original and resumed runs:
- Aperture radius
- Grid spacing
- Edge padding
- Detector dimensions
- Instrument settings and precision model

Batches from before December 2026 have precisions from an older model, so they cannot be resumed. Start a new batch instead.

**If parameters differ**, the code will error with a message like:
```
ERROR: Configuration mismatch detected:
  - Aperture radius: 8 vs 6
  - Grid spacing: 5 vs 3

Cannot resume batch with different parameters.
Use --force-config to override (not recommended).
```

**Why this matters:** Mixing results from different grid spacings or aperture sizes would make the batch summary CSV inconsistent and scientifically invalid.

### Bad Pixel Map Consistency

When resuming, the code **always uses the original bad pixel map** from the initial run, even if `config.json` or `--bad-pixel-map` gives another. This ensures all targets in a batch use identical bad pixel maps.

## Bad Pixel Maps

A bad pixel map is a FITS image of the same size as the detector, with 0 for good pixels and anything else for bad. Relative paths are in `BPMs/`. These are used, in this order:

1. `--bad-pixel-map FILE`
2. `detector.bad_pixel_map_path` in `config.json` (SPIRIT only)
3. `detector.bad_pixel_map` in the instrument's profile

Without one, every pixel is assumed to be good. Bad pixels change with time, so use a recent map. The SPIRIT map supplied here is an example, from December 2025.

## Algorithm Details

### Position Optimization

1. **Query Expansion**: Queries Gaia for a field ~2× detector size to ensure all potential comparison stars are captured regardless of target placement

2. **Parallel Grid Search**: Tests target positions at regular intervals (`grid_spacing_pixels`) across the detector within valid bounds (accounting for `edge_padding_pixels` and `aperture.radius_pixels`)
   - Uses all available CPU cores via `joblib` parallelization
   - Each worker independently tests one detector position
   - Typical speedup: 4-8× on multi-core systems

3. **Position Validation**: For each tested position:
   - Checks target aperture for bad pixel contamination
   - Projects comparison stars to detector coordinates
   - Filters comparison stars by:
     - Magnitude range relative to target
     - Position on detector (fully within bounds)
     - Clean apertures (no bad pixels)
     - Apertures that do not overlap the target's, or that of a brighter comparison star
   - Calculates precision using mphot

4. **Selection**: Chooses position with:
   - Best (minimum) predicted precision
   - If tied (within 1%): maximum distance to nearest hazard (bad pixels or edges)

### Pointing

To put the target on the optimal pixel, point the detector center at `detector_center_ra`, `detector_center_dec`. This works at any declination. The calculation assumes the detector keeps the same angle to north, wherever the telescope points, as in the reference image.

`target_offset_ra_arcsec` is an angle on the sky. The difference in RA coordinate is larger by about 1/cos(Dec), and that approximation fails close to the poles, so use the detector center there. Within about a detector's width of a pole, some detector positions cannot be reached at all and are skipped.

### Precision Prediction

mphot calculates the photon noise, scintillation, sky, dark current and read noise of the target and of each comparison star, which are then combined. See [Precision models](#precision-models).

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
- Gaia DR2 ID may be incorrect. Some stars have a different ID in DR3 or DR4
- Target may not have 2MASS crossmatch (required for J-band magnitude)

**"The local Gaia database was not found"**
- `GAIADATABASEPATH` is set, or `use_local_db` is true, but there is no file there. Correct it, or set `use_local_db` to false

**"Gaia archive returned transient error"**
- The archive is having problems. Fieldplacer tries again by itself, but you may need to wait, or use a [local database](#star-catalogue)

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

## Performance Notes

- **Parallelization**: Grid search uses all CPU cores via `joblib`. Typical speedup: 4-8× on modern multi-core systems
- **Grid spacing**: Smaller values (1-2 pixels) are more thorough but slower. Values of 3-5 pixels provide good balance
- **Detector size**: Processing time scales with detector area and grid density. Typical 1024×1280 detector with spacing=3 takes ~30-60 seconds per target on modern hardware
- **Batch processing**: Processes targets sequentially. Use batch mode for unattended overnight runs
- **Gaia queries**: The online archive can take from seconds to several minutes per target, mainly due to matching with 2MASS. A [local database](#star-catalogue) avoids this

## Citation

If you use this tool in published research, please cite:
- Gaia DR2 catalog (Gaia Collaboration et al. 2018)
- 2MASS catalog (Skrutskie et al. 2006)
- mphot (Pedersen et al. 2024), if you used the `mphot` model
- SPECULOOS project (Delrez et al. 2018)

## Licence

BSD 3-clause (see `LICENSE`). The throughput curves in `instruments/curves/` come from mphot, and are under its MIT licence.
