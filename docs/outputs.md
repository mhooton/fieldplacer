# Results

## Single Target Mode
Creates directory: `fieldplacer_runs/{target}_{YYYYMMDD}/`

In the names of files and folders, `{target}` is the name that you gave, with `_` in place of spaces. If you gave a Gaia ID, it is that number, after `Gaia_DR3_` or `Gaia_DR4_` if it is not from DR2.

**1. Optimization Results JSON** (`optimization_{target}.json`)
```json
{
  "name": "TRAPPIST-1",
  "gaia_id": 2635476908753563008,
  "gaia_release": 2,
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
  "reference_image": "",
  "bad_pixel_map": "1_BadPixelMap_20251217.fits",
  "processing_time_seconds": 45.2,
  "error_message": ""
}
```

**2. Precision Map FITS** (`precision_map_{target}_{ref}_{bpm}.fits`)
- 2D FITS image showing predicted precision at each detector position
- Grid spacing matches `grid_spacing_pixels` setting
- NaN values indicate invalid positions (bad pixels, no comparison stars, edge violations)

**3. Precision Map PNG** (`precision_map_{target}_{ref}_{bpm}.png`)
- Colormap visualization of precision across detector
- Red regions: invalid positions
- Colorbar: valid precision values (lower = better)
- Black dashed box: edge padding boundary
- Black X: optimal position

**4. Optimization Visualization PNG** (`optimization_viz_{target}_{ref}_{bpm}.png`)
- DSS2 Red sky survey background image
- Red star + circle: target with aperture
- Blue stars + circles: comparison stars with apertures and Gaia IDs
- Green dashed box: detector field of view at optimal position
- Green X: detector center position
- RA/Dec axes for absolute positioning

The directory name also has any `--instrument`, `--precision` and `--rotate` options. The JSON file also has the instrument, precision model, catalogue band, target magnitude in that band, the catalogue that was used (such as `Gaia DR4`), the comparison stars' IDs in it and any stars that put light in the target's aperture, plus the exposure time and sources of noise for `mphot`. `precision` is `null` for `ranking`, and `name` is `null` if you gave a Gaia ID.

## Several Targets in One Field
Creates directory: `fieldplacer_runs/group_{name}_{YYYYMMDD}/`, where the name is that of the target list, or the first target. `_absolute` is added for absolute photometry, and `_dither5` for a dither of 5 positions.

**1. Results JSON** (`group_{name}.json`)
- `detector_center_ra`, `detector_center_dec` - Where to point the detector center (degrees)
- `n_clean`, `n_on_detector`, `n_targets` - How many targets are observed cleanly, are on the detector, and were asked for
- `exposure_time_s`, `exposure_set_by` - Exposure time, and the target that it suits
- `exposure_choices` - The SNR of each target at every exposure time that was considered
- `distance_to_hazard` - From the closest target to a bad pixel or edge (pixels)
- `targets` - For each target:
  - `name`, `gaia_id`, `gaia_release` - `name` is `null` if you gave a Gaia ID
  - `status` - `clean`, `bad pixels`, `SNR too low`, `too bright` or `off the detector`
  - `x`, `y` - Position on the detector (pixels)
  - `snr` - Signal-to-noise ratio of the target alone, in `bin_minutes`, or `null` if it is too bright
  - `fill` - Level of its brightest pixel, as a fraction of where it saturates
  - `light_on_bad_pixels` - Estimated fraction of its light that falls on bad pixels
  - `precision`, `comparison_star_ids` - As for a single target. Not given for absolute photometry
  - `blended_stars` - Other stars that put light in its aperture
- `dither` - Only with `--dither`:
  - `n_clean_observations`, `n_observations` - Counting each target at each position
  - `step_arcsec` - Smallest distance between two positions
  - `target_followed` - The target whose pixels are shown on screen
  - `positions` - For each position, where to point the detector center, `telescope_east_arcsec` and `telescope_north_arcsec` from the first position, and the `x`, `y` and `status` of every target

With `--dither`, the detector center, `x` and `y` outside `dither` are for the first position. `n_clean` and `n_on_detector` only count targets that are clean, or on the detector, at every position. A target that is only clean at some of them has the status `partly clean`. `distance_to_hazard` is the smallest at any position, and `light_on_bad_pixels` is the largest.

**2. Picture** (`group_{name}.png`)
- Where each target falls on the detector, with its bad pixels. Targets far from the detector are not shown
- With `--dither`, every position of each target, and a closer look at those of one target

## Batch Processing Mode
Creates directory: `fieldplacer_runs/batch_{YYYYMMDD}/`

**1. Batch Metadata JSON** (`batch_metadata.json`)

Records batch configuration for consistency when resuming:
```json
{
  "batch_date": "20250120",
  "created_timestamp": "2025-01-20T14:30:45.123456",
  "target_list": "targets.txt",
  "bad_pixel_map": "1_BadPixelMap_20251217.fits",
  "reference_image": "",
  "aperture_radius": 6,
  "grid_spacing": 3,
  "edge_padding": 10,
  "detector_width": 1024,
  "detector_height": 1280
}
```

**2. Batch Summary CSV** (`batch_summary_{YYYYMMDD}.csv`)

Consolidated results for all targets with columns:
- `gaia_id` - Gaia ID (empty if the target's name was not found)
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
- `reference_image` - Reference FITS file, if one was used
- `bad_pixel_map` - Bad pixel map file used
- `processing_time_seconds` - Processing time per target
- `error_message` - Error description (if failed)
- `instrument`, `precision_model`, `band`, `target_mag`, `exposure_time_s`, `bin_minutes`, `rotate_deg` - Settings used, and the exposure time that mphot chose
- `blended_light` - Light from other stars in the target's aperture, as a fraction of the target's (empty if it could not be checked)
- `name` - Name that you gave, if it was not a Gaia ID
- `gaia_release` - Number of the [Gaia release](star_catalogue.md#gaia-ids) that `gaia_id` is from

**3. Individual Target Directories** (`{target}_{YYYYMMDD}/`)

Same outputs as single target mode for each successfully processed target.
