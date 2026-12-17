import os
import numpy as np
from astropy.io import fits
from joblib import Parallel, delayed
import logging

# Get logger for this module
logger = logging.getLogger(__name__)

from .blends import find_blended_stars, total_light
from .bad_pixel_handling import aperture_contains_bad_pixels, distance_to_bad_pixels, distance_to_nearest_hazard
from .comparison_star_selection import (aperture_on_detector, calculate_expansion_factor, magnitude_limits,
                                       select_comparison_stars, stars_in_magnitude_range)
from .coordinate_utils import (UnreachablePositionError, create_wcs, pixel_offset_to_sky, pixel_to_sky,
                              propagate_to_now, sky_to_pixel)
from .gaia_queries import catalogue_name, get_field_jmag, get_target_properties
from .precision_models import prepare_model
from .paths import short_path
from .utils import create_run_directory, file_name, gaia_release, output_suffix, target_name, to_float

# Number of grid positions each worker tests at a time
POSITIONS_PER_BATCH = 500

import warnings
warnings.filterwarnings('ignore', message="Warning: 'partition' will ignore the 'mask' of the MaskedArray.*", category=UserWarning)


def test_single_position(target_x, target_y, target_ra, target_dec,
                         comp_stars, config, bad_pixel_map,
                         det_width, det_height, aperture_radius, edge_padding, model):
    """
    Test a single grid position for photometric precision.

    Designed to be called in parallel via joblib.

    Args:
        target_x: Target X position on detector (pixels)
        target_y: Target Y position on detector (pixels)
        target_ra: Target right ascension (degrees)
        target_dec: Target declination (degrees)
        comp_stars: Table of comparison stars with ra, dec, mag columns
        config: Configuration dictionary
        bad_pixel_map: 2D boolean array where True = bad pixel
        det_width: Detector width (pixels)
        det_height: Detector height (pixels)
        aperture_radius: Aperture radius (pixels)
        edge_padding: Edge padding (pixels)
        model: Precision model from precision_models.prepare_model, prepared with comp_stars

    Returns:
        Dictionary with position results, or None if position is invalid.
        Returns a dict with 'failure_reason' key if position fails validation.
    """
    # Check if target aperture is on detector
    if not aperture_on_detector(target_x, target_y, aperture_radius, det_width, det_height, edge_padding):
        return {'failure_reason': 'target_off_detector'}

    # Check if target aperture is clean
    if aperture_contains_bad_pixels(target_x, target_y, aperture_radius, bad_pixel_map):
        return {'failure_reason': 'target_bad_pixels'}

    # Create WCS for this target position
    try:
        wcs_obj = create_wcs(target_ra, target_dec, target_x, target_y, config)
    except UnreachablePositionError:
        return {'failure_reason': 'unreachable'}

    # Transform all comparison stars to pixel coordinates
    comp_x, comp_y = sky_to_pixel(comp_stars['ra'], comp_stars['dec'], wcs_obj)

    # Select comparison stars for this position
    comp_selection = select_comparison_stars(
        target_x, target_y,
        comp_x, comp_y, comp_stars['mag'],
        bad_pixel_map, config
    )

    # Skip if no valid comparison stars
    if comp_selection['n_valid'] == 0:
        return {'failure_reason': 'no_valid_comps'}

    # Return successful result
    return {
        'x': target_x,
        'y': target_y,
        **model.score(comp_selection),
        'n_comp': comp_selection['n_valid'],
        'combined_mag': to_float(comp_selection['combined_mag']),
        'selected_stars': comp_selection['selected_stars']
    }

def test_positions(positions, *args, **kwargs):
    """Test several grid positions. Takes a list of (x, y), then the same arguments as test_single_position."""
    return [test_single_position(x, y, *args, **kwargs) for x, y in positions]


def optimize_target_position(gaia_id, config, bad_pixel_map, save_precision_map=False, n_jobs=-1,
                             output_dir=None):
    """
    Find optimal detector position for target star to maximize photometric precision.

    Args:
        gaia_id: Gaia source_id of target star
        config: Configuration dictionary
        bad_pixel_map: 2D boolean array where True = bad pixel (passed in, not loaded)
        save_precision_map: If True, save 2D precision map as FITS file
        n_jobs: Number of parallel jobs for grid search (default: -1, use all cores)
        output_dir: Directory for the precision map (if None, creates default run dir)

    Returns:
        dict containing:
            - 'optimal_x': Best X pixel position
            - 'optimal_y': Best Y pixel position
            - 'precision': Predicted precision at optimal position (None if not predicted)
            - 'n_comparison_stars': Number of usable comparison stars
            - 'target_ra': Target RA at the current epoch (degrees)
            - 'target_dec': Target Dec at the current epoch (degrees)
            - 'precision_map': 2D array of precision values (if save_precision_map=True)
    """
    logger.info("\n=== Starting Position Optimization ===")

    # Show BPM information
    bpm_path = config['detector']['bad_pixel_map_path']
    bpm_filename = os.path.basename(bpm_path) or 'none'
    n_bad_pixels = np.sum(bad_pixel_map)
    logger.info(f"Bad pixel map: {bpm_filename}")
    logger.info(f"Using bad pixel map: {n_bad_pixels} bad pixels ({n_bad_pixels / bad_pixel_map.size * 100:.2f}%)")

    # Query expanded field
    logger.info("Querying Gaia for expanded field...")
    expansion = calculate_expansion_factor(config)
    logger.info(f"Expansion factor: {expansion:.3f}")

    # Get target properties independently — handles missing 2MASS via G+Teff fallback
    target = get_target_properties(gaia_id, config=config, use_local_db=config.get('use_local_db', True))
    # Move the target to the current epoch, as get_field_jmag does for the comparison stars
    target_ra, target_dec = propagate_to_now(target)
    band = config.get('band', 'J')
    target_mag = target['mag']
    target_teff = target['teff_val']
    if target['j_estimated']:
        logger.warning(f"Target J magnitude was estimated from G+Teff — precision prediction will be approximate")
    blended = find_blended_stars(gaia_id, target, config)

    # Get comparison stars for the expanded field
    brightest, faintest = magnitude_limits(target_mag, config)
    field_stars = get_field_jmag(gaia_id, config, expansion_factor=expansion,
                                 use_local_db=config.get('use_local_db', True),
                                 max_mag=faintest)
    logger.info(f"Gaia query returned {len(field_stars)} comparison stars")

    teff_str = f"{target_teff:.0f}K" if target_teff is not None else "unknown"
    logger.info(f"Target: RA={target_ra:.6f}, Dec={target_dec:.6f}, {band}={target_mag:.3f}, Teff={teff_str}")

    # Get detector parameters
    det_width = config['detector']['width_pixels']
    det_height = config['detector']['height_pixels']
    aperture_radius = config['aperture']['radius_pixels']
    edge_padding = config['detector']['edge_padding_pixels']
    grid_spacing = config['optimization']['grid_spacing_pixels']

    logger.info(f"Detector: {det_width}×{det_height} px, aperture={aperture_radius} px, padding={edge_padding} px")
    logger.info(f"Grid spacing: {grid_spacing} px")

    # Filter comparison stars by magnitude (relative to target)
    logger.info(f"Magnitude limits: target {band}={target_mag:.3f}, range=[{brightest:.3f},{faintest:.3f}]")
    comp_stars = stars_in_magnitude_range(field_stars, target_mag, config)

    logger.info(f"Potential comparison stars in magnitude range: {len(comp_stars)}")

    if len(comp_stars) == 0:
        logger.info("No comparison stars found in magnitude range!")
        logger.info("Cannot create precision map without comparison stars.")
        raise ValueError("Cannot optimize without comparison stars")

    model, comp_stars = prepare_model(target, comp_stars, config)
    if len(comp_stars) == 0:
        raise ValueError("Cannot optimize without comparison stars: all of them would saturate")

    # Create grid of target positions
    x_positions = np.arange(aperture_radius + edge_padding,
                            det_width - aperture_radius - edge_padding,
                            grid_spacing)
    y_positions = np.arange(aperture_radius + edge_padding,
                            det_height - aperture_radius - edge_padding,
                            grid_spacing)

    total_positions = len(x_positions) * len(y_positions)
    logger.info(f"Testing {total_positions} grid positions (spacing={grid_spacing} pixels)...")

    # Store results
    results = []

    # Run parallel grid search
    logger.info(f"Running parallel grid search using {n_jobs if n_jobs != -1 else 'all available'} CPU cores...")

    parallel_verbose = 10 if logging.getLogger().getEffectiveLevel() <= logging.DEBUG else 0

    # Send positions to the workers in batches, as sending the star table with each one is slow
    positions = [(x, y) for x in x_positions for y in y_positions]
    batch_results = Parallel(n_jobs=n_jobs, verbose=parallel_verbose)(
        delayed(test_positions)(
            positions[start:start + POSITIONS_PER_BATCH], target_ra, target_dec,
            comp_stars, config, bad_pixel_map,
            det_width, det_height, aperture_radius, edge_padding, model
        )
        for start in range(0, len(positions), POSITIONS_PER_BATCH)
    )
    all_results = [result for batch in batch_results for result in batch]

    # Process results and collect diagnostics
    results = []
    n_tested = len(all_results)
    n_target_bad_pix = sum(1 for r in all_results if r is not None and r.get('failure_reason') == 'target_bad_pixels')
    n_target_off_detector = sum(
        1 for r in all_results if r is not None and r.get('failure_reason') == 'target_off_detector')
    n_unreachable = sum(1 for r in all_results if r is not None and r.get('failure_reason') == 'unreachable')
    n_no_valid_comps = sum(1 for r in all_results if r is not None and r.get('failure_reason') == 'no_valid_comps')

    # Filter out failed positions (those with 'failure_reason' key)
    results = [r for r in all_results if r is not None and 'failure_reason' not in r]

    logger.info(f"\n=== Optimization Statistics ===")
    logger.info(f"Total positions tested: {n_tested}")
    logger.info(
        f"Target aperture off detector: {n_target_off_detector} ({n_target_off_detector / n_tested * 100:.1f}%)")
    logger.info(f"Target aperture contains bad pixels: {n_target_bad_pix} ({n_target_bad_pix / n_tested * 100:.1f}%)")
    if n_unreachable > 0:
        logger.info(f"Too close to the pole to reach: {n_unreachable} ({n_unreachable / n_tested * 100:.1f}%)")
    logger.info(f"No valid comparison stars: {n_no_valid_comps} ({n_no_valid_comps / n_tested * 100:.1f}%)")
    logger.info(f"Successful positions: {len(results)} ({len(results) / n_tested * 100:.1f}%)")

    if len(results) == 0:
        logger.info("\nNo valid positions found!")
        logger.info("\nPossible issues:")
        logger.info(f"  - Detector too small ({det_width}×{det_height} px)")
        logger.info(f"  - Aperture + padding too large ({aperture_radius + edge_padding} px from edges)")
        logger.info(f"  - All comparison stars fall outside detector at all positions")
        logger.info(f"  - Bad pixel contamination too high")
        raise ValueError("No valid positions found - detector may be too contaminated with bad pixels")

    # Find best precision (or score, if the model does not predict precision)
    scores = np.array([r['score'] for r in results])
    best_score = np.min(scores)
    score_name = 'precision' if model.predicts_precision else 'combined magnitude'

    # Get all positions as good as the best
    optimal_positions = [r for r in results if r['score'] <= best_score + model.tolerance]

    logger.info(f"\nBest {score_name}: {best_score:.6f}")
    within = f" (to within {model.tolerance:.2g})" if model.tolerance else ''
    logger.info(f"Number of positions with best {score_name}{within}: {len(optimal_positions)}")
    logger.info(f"{score_name.capitalize()} range: [{np.min(scores):.6f}, {np.max(scores):.6f}]")
    logger.info(f"Mean {score_name}: {np.mean(scores):.6f}")

    # Break ties by maximizing distance to nearest hazard (bad pixel or edge)
    if len(optimal_positions) > 1:
        distances = distance_to_bad_pixels(bad_pixel_map)
        best_distance = -np.inf
        best_result = None

        for result in optimal_positions:
            dist = distance_to_nearest_hazard(result['x'], result['y'],
                                              bad_pixel_map, det_width, det_height, edge_padding, distances)
            if dist > best_distance:
                best_distance = dist
                best_result = result
    else:
        best_result = optimal_positions[0]
        best_distance = distance_to_nearest_hazard(best_result['x'], best_result['y'],
                                                   bad_pixel_map, det_width, det_height, edge_padding)

    logger.info(f"\nOptimal position: X={best_result['x']:.1f}, Y={best_result['y']:.1f}")
    logger.info(f"Distance to nearest hazard (bad pixel or edge): {best_distance:.2f} pixels")
    logger.info(f"Number of comparison stars: {best_result['n_comp']}")
    if config['detector'].get('flips_at_meridian'):
        other_side = 'without --rotate' if config.get('rotate_deg') else 'with --rotate 180'
        logger.warning(f"This mount turns the image by 180 degrees at the meridian, so this position is only right "
                       f"on one side of it. Run again {other_side} for the other side.")

    # Calculate additional positioning information
    # Center of detector in detector coordinates
    center_x = det_width / 2.0
    center_y = det_height / 2.0

    # Offset of target from center in detector coordinates
    offset_x = best_result['x'] - center_x
    offset_y = best_result['y'] - center_y

    # Convert detector center to RA/Dec using optimal WCS
    wcs_optimal = create_wcs(target_ra, target_dec, best_result['x'], best_result['y'], config)
    center_ra, center_dec = pixel_to_sky(center_x, center_y, wcs_optimal)

    # Offset of the target from the detector centre on the sky, east and north.
    # The RA offset is an angle on the sky, not a difference in RA, so it works at any declination.
    offset_ra, offset_dec = pixel_offset_to_sky(offset_x, offset_y, config)  # degrees

    # Convert to arcseconds for readability
    offset_ra_arcsec = offset_ra * 3600.0
    offset_dec_arcsec = offset_dec * 3600.0

    logger.info(f"\n--- Detector Center Information ---")
    logger.info(f"Detector center (optimized): RA={center_ra:.6f}°, Dec={center_dec:.6f}°")
    logger.info(f"Target offset from center: ΔX={offset_x:.1f} px, ΔY={offset_y:.1f} px")
    logger.info(f"Target offset from center: ΔRA={offset_ra_arcsec:.2f}\", ΔDec={offset_dec_arcsec:.2f}\"")

    # Create precision map if requested
    precision_map = None
    if save_precision_map:
        from .visualization import save_precision_map_png
        logger.info("\n=== Creating Precision Map ===")

        # Calculate coarse grid dimensions
        coarse_height = len(y_positions)
        coarse_width = len(x_positions)

        logger.info(f"Coarse grid dimensions: {coarse_width} × {coarse_height}")
        logger.info(f"Each pixel represents {grid_spacing} × {grid_spacing} detector pixels")

        # Initialize coarse map with NaN
        precision_map = np.full((coarse_height, coarse_width), np.nan)

        # Fill in computed values at coarse grid positions
        # Map from detector coordinates to coarse grid indices
        x_pos_to_idx = {int(x): i for i, x in enumerate(x_positions)}
        y_pos_to_idx = {int(y): i for i, y in enumerate(y_positions)}

        for result in results:
            coarse_x_idx = x_pos_to_idx[int(result['x'])]
            coarse_y_idx = y_pos_to_idx[int(result['y'])]
            precision_map[coarse_y_idx, coarse_x_idx] = result['score']

        n_filled = np.sum(np.isfinite(precision_map))
        logger.info(f"Precision map contains {n_filled} valid positions")

        # Generate output filename
        run_dir = create_run_directory(file_name(gaia_id, config), output_dir=output_dir, config=config)
        map_output_path = run_dir / f'precision_map_{file_name(gaia_id, config)}_{output_suffix(config)}.fits'

        logger.info(f"Saving precision map FITS to: {map_output_path}")

        # Save to FITS with coarse grid parameters
        hdu = fits.PrimaryHDU(precision_map)
        hdu.header['BUNIT'] = model.score_unit
        hdu.header['GAIA_ID'] = str(gaia_id)
        hdu.header['GAIA_DR'] = (gaia_release(gaia_id, config), 'Gaia release that this ID is from')
        if target_name(gaia_id, config):
            # Only ASCII is allowed here
            hdu.header['OBJECT'] = target_name(gaia_id, config).encode('ascii', 'replace').decode()
        hdu.header['TARG_RA'] = (target_ra, 'Target RA (deg)')
        hdu.header['TARG_DEC'] = (target_dec, 'Target Dec (deg)')
        if target['j_m'] is not None:
            hdu.header['TARG_J'] = (float(target['j_m']), 'Target J magnitude')
        hdu.header['TARG_TEFF'] = (target_teff, 'Target Teff (K)')
        hdu.header['OPT_X'] = (best_result['x'], 'Optimal X position (detector coords)')
        hdu.header['OPT_Y'] = (best_result['y'], 'Optimal Y position (detector coords)')
        hdu.header['OPT_PREC'] = (best_result['score'], f'Optimal {score_name}')

        if 'reference_image' in config:
            hdu.header['REFIMAGE'] = (short_path(config['reference_image']), 'Reference FITS image')
        hdu.header['INSTRUME'] = (config['instrument'], 'Instrument profile')
        hdu.header['PRECMODL'] = (model.name, 'Precision model')
        hdu.header['BAND'] = (band, 'Catalogue band')
        hdu.header['TARG_MAG'] = (float(target_mag), 'Target magnitude in this band')
        hdu.header['ROTATE'] = (config['rotate_deg'], 'Detector rotation added (deg)')
        hdu.header['BADPXMAP'] = (short_path(config['detector']['bad_pixel_map_path']), 'Bad pixel map file')

        # Coarse grid parameters
        hdu.header['APERTURE'] = (aperture_radius, 'Aperture radius (detector pixels)')
        hdu.header['EDGEPAD'] = (edge_padding, 'Edge padding (detector pixels)')
        hdu.header['GRIDSPAC'] = (grid_spacing, 'Grid spacing (detector pixels)')
        hdu.header['PIXSCALE'] = (config['detector']['pixel_scale_arcsec'] * grid_spacing,
                                  'Pixel scale (arcsec/pixel, coarse grid)')
        hdu.header['DET_NX'] = (det_width, 'Detector width (detector pixels)')
        hdu.header['DET_NY'] = (det_height, 'Detector height (detector pixels)')

        limits = config['comparison_star_limits']
        hdu.header['COMPFNT'] = (limits['fainter_limit'], 'Comp star fainter limit (mag)')
        if np.isfinite(limits['brighter_limit']):
            hdu.header['COMPBRT'] = (limits['brighter_limit'], 'Comp star brighter limit (mag)')
        hdu.header['NCOMPALL'] = (len(comp_stars), 'Total potential comp stars')
        hdu.header['NVALID'] = (len(results), 'Number of valid positions')

        if model.predicts_precision:
            hdu.header['COMMENT'] = 'Predicted photometric precision at grid positions'
        else:
            hdu.header['COMMENT'] = 'Combined magnitude of comparison stars at grid positions'
        hdu.header['COMMENT'] = f'Coarse grid: each pixel = {grid_spacing}x{grid_spacing} detector pixels'
        hdu.header['COMMENT'] = 'NaN values indicate invalid positions'

        hdu.writeto(map_output_path, overwrite=True)

        logger.info(f"Precision map FITS saved successfully")

        # Create PNG visualization
        save_precision_map_png(precision_map, config, gaia_id,
                               best_result['x'], best_result['y'], best_result['score'],
                               det_width, det_height, output_dir=output_dir, score_name=score_name)

    return {
        'optimal_x': best_result['x'],
        'optimal_y': best_result['y'],
        'precision': best_result['precision'],
        'n_comparison_stars': best_result['n_comp'],
        'combined_mag': best_result['combined_mag'],
        'target_ra': target_ra,
        'target_dec': target_dec,
        'distance_to_hazard': best_distance,
        'detector_center_ra': center_ra,
        'detector_center_dec': center_dec,
        'target_offset_x': offset_x,
        'target_offset_y': offset_y,
        'target_offset_ra_arcsec': offset_ra_arcsec,
        'target_offset_dec_arcsec': offset_dec_arcsec,
        'target_jmag': None if target['j_m'] is None else float(target['j_m']),
        'target_teff': target_teff,
        'target_mag': float(target_mag),
        'band': band,
        'precision_model': model.name,
        'catalogue': catalogue_name(config.get('use_local_db', True)),
        'blended_stars': blended,
        'blended_light': total_light(blended),
        'comparison_star_ids': [int(star) for star in comp_stars['source_id'][best_result['selected_stars']]],
        **model.details(best_result),
        'precision_map': precision_map
    }