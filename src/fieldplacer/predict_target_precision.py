import os
import numpy as np
import json
from datetime import datetime
from pathlib import Path
import argparse
import time

import logging
# Setup logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# Load modules
from . import __version__
from .blends import find_blended_stars
from .config import load_config
from .bad_pixel_handling import aperture_contains_bad_pixels, load_bad_pixel_map
from .comparison_star_selection import (calculate_expansion_factor, magnitude_limits, select_comparison_stars,
                                       stars_in_magnitude_range)
from .coordinate_utils import create_wcs, propagate_to_now, sky_to_pixel
from .batch_processing import (read_target_list, save_batch_metadata, initialize_batch_csv, append_to_batch_csv,
                              load_and_validate_batch_metadata, read_completed_targets)
from .gaia_queries import get_field_jmag, get_target_properties
from .group import EXPOSURE_RULES, run_group
from .names import find_stars, use_names
from .optimization import optimize_target_position
from .paths import find_file, get_runs_dir, short_path
from .instrument_profile import PRECISION_MODELS, available_instruments
from .precision_models import describe_score, prepare_model
from .utils import GaiaID, create_run_directory, describe_target, file_name, labelled, target_name, to_float


def _number(value):
    """Convert to a plain float for JSON, keeping None for values that do not apply."""
    return None if value is None else float(value)


def save_optimization_results(result, gaia_id, output_dir=None, config=None):
    """
    Save optimization results to JSON file in run directory.

    Args:
        result: Dictionary returned from optimize_target_position()
        gaia_id: Gaia source_id
        output_dir: Optional output directory (if None, creates default run dir)
        config: Configuration dictionary, which may set runs_dir
    """

    # Get or create output directory
    run_dir = create_run_directory(file_name(gaia_id, config), output_dir=output_dir, config=config)

    # Build the file path inside that directory
    output_path = run_dir / f"optimization_{file_name(gaia_id, config)}.json"

    # Convert numpy types to Python native types for JSON serialization
    serializable_result = {
        'name': target_name(gaia_id, config),
        'gaia_id': int(gaia_id),
        'gaia_release': GaiaID(gaia_id).release,
        'status': result.get('status', 'SUCCESS'),
        'timestamp': result.get('timestamp', ''),
        'optimal_x': float(result['optimal_x']),
        'optimal_y': float(result['optimal_y']),
        'precision': _number(result['precision']),
        'n_comparison_stars': int(result['n_comparison_stars']),
        'combined_mag': float(result['combined_mag']),
        'target_ra': float(result['target_ra']),
        'target_dec': float(result['target_dec']),
        'distance_to_hazard': float(result['distance_to_hazard']),
        'detector_center_ra': float(result['detector_center_ra']),
        'detector_center_dec': float(result['detector_center_dec']),
        'target_offset_x': float(result['target_offset_x']),
        'target_offset_y': float(result['target_offset_y']),
        'target_offset_ra_arcsec': float(result['target_offset_ra_arcsec']),
        'target_offset_dec_arcsec': float(result['target_offset_dec_arcsec']),
        'target_jmag': _number(result.get('target_jmag', 0)),
        'target_teff': float(result.get('target_teff', 0)),
        'reference_image': str(result.get('reference_image', '')),
        'bad_pixel_map': str(result.get('bad_pixel_map', '')),
        'processing_time_seconds': float(result.get('processing_time_seconds', 0)),
        'error_message': result.get('error_message', '')
    }
    serializable_result.update({key: result[key] for key in (
        'instrument', 'precision_model', 'band', 'target_mag', 'rotate_deg', 'exposure_time_s', 'bin_minutes',
        'noise_budget', 'catalogue', 'comparison_star_ids', 'blended_stars') if key in result})

    with open(output_path, 'w') as f:
        json.dump(serializable_result, f, indent=2)

    logger.info(f"\nResults saved to: {output_path}")


def predict(gaia_id, config, bad_pixel_map, optimize=False, save_results=False,
            create_viz=False, save_precision_map=False, output_dir=None, n_jobs=4):
    """
    Main prediction function for a given target star.

    Args:
        gaia_id: Gaia source_id of target star
        config: Configuration dictionary
        bad_pixel_map: 2D boolean array where True = bad pixel (passed in, not loaded)
        optimize: If True, optimize target position on detector. If False, assume centered.
        save_results: If True, save optimization results to JSON file
        create_viz: If True, create PNG visualization of optimization
        save_precision_map: If True, save precision map FITS file (only when optimize=True)
        output_dir: Directory for all output files (if None, creates default run dir)
        n_jobs: Number of parallel jobs for grid search (default: 4)
    """

    if optimize:
        # Run optimization to find best position (optionally creating precision map)
        start_time = time.time()
        opt_result = optimize_target_position(gaia_id, config, bad_pixel_map,
                                              save_precision_map=save_precision_map,
                                              n_jobs=n_jobs, output_dir=output_dir)
        processing_time = time.time() - start_time

        # Add metadata to result
        opt_result['name'] = target_name(gaia_id, config)
        opt_result['gaia_id'] = gaia_id
        opt_result['gaia_release'] = GaiaID(gaia_id).release
        opt_result['status'] = 'SUCCESS'
        opt_result['timestamp'] = datetime.now().isoformat()
        opt_result['processing_time_seconds'] = processing_time
        opt_result['reference_image'] = short_path(config.get('reference_image'))
        opt_result['instrument'] = config['instrument']
        opt_result['rotate_deg'] = config['rotate_deg']
        opt_result['bad_pixel_map'] = short_path(config['detector']['bad_pixel_map_path'])
        opt_result['error_message'] = ''

        logger.info("\n=== Optimization Results ===")
        logger.info(f"Optimal detector position: X={opt_result['optimal_x']:.1f}, Y={opt_result['optimal_y']:.1f}")
        logger.info(describe_score(opt_result))
        _log_noise_budget(opt_result)
        logger.info(f"Usable comparison stars: {opt_result['n_comparison_stars']}")
        logger.info(f"Distance to nearest hazard: {opt_result['distance_to_hazard']:.2f} pixels")
        logger.info(f"Processing time: {processing_time:.1f} seconds")

        # Save results if requested
        if save_results:
            save_optimization_results(opt_result, gaia_id, output_dir=output_dir, config=config)

        # Create visualization if requested
        if create_viz:
            from .visualization import create_optimization_visualization
            create_optimization_visualization(gaia_id, config, opt_result, output_dir=output_dir)

        return opt_result

    # Get target properties independently — handles missing 2MASS via G+Teff fallback
    target = get_target_properties(gaia_id, config=config, use_local_db=config.get('use_local_db', True))
    target_mag = target['mag']
    target_teff = target['teff_val']
    if target['j_estimated']:
        logger.warning(f"Target J magnitude was estimated from G+Teff — precision prediction will be approximate")
    find_blended_stars(gaia_id, target, config)

    # Get comparison stars for the field — target already excluded
    field_stars = get_field_jmag(gaia_id, config, expansion_factor=calculate_expansion_factor(config),
                                 use_local_db=config.get('use_local_db', True),
                                 max_mag=magnitude_limits(target_mag, config)[1])

    # Filter comparison stars by magnitude range (from config)
    comp_stars = stars_in_magnitude_range(field_stars, target_mag, config)
    model, comp_stars = prepare_model(target, comp_stars, config)

    # Select comparison stars as the optimiser does, with the target at the detector centre
    center_x = config['detector']['width_pixels'] / 2.0
    center_y = config['detector']['height_pixels'] / 2.0
    if aperture_contains_bad_pixels(center_x, center_y, config['aperture']['radius_pixels'], bad_pixel_map):
        logger.warning("WARNING: there are bad pixels in the target's aperture at the detector centre, which the "
                       "prediction does not include. Use --optimize to find a position without any.")
    target_ra, target_dec = propagate_to_now(target)
    wcs_obj = create_wcs(target_ra, target_dec, center_x, center_y, config)
    comp_x, comp_y = sky_to_pixel(comp_stars['ra'], comp_stars['dec'], wcs_obj)
    comp_selection = select_comparison_stars(center_x, center_y, comp_x, comp_y, comp_stars['mag'],
                                             bad_pixel_map, config)
    if comp_selection['n_valid'] == 0:
        raise ValueError("No usable comparison stars with the target at the detector centre")
    result = {**model.score(comp_selection), 'combined_mag': to_float(comp_selection['combined_mag']),
              **model.details(comp_selection)}
    logger.info(f"\n--- Target at the detector centre ---")
    logger.info(f"Target: {describe_target(gaia_id, config)}")
    logger.info(f"{config['band']} magnitude: {target_mag:.3f}")
    logger.info(f"Effective temperature: {to_float(target_teff):.0f} K")
    logger.info(f"Number of comparison stars: {comp_selection['n_valid']}")
    logger.info(describe_score(result))
    _log_noise_budget(result)


def _log_noise_budget(result):
    """Show the exposure time and sources of noise, if the precision model gives them."""
    if 'noise_budget' in result:
        logger.info(f"Exposure time: {result['exposure_time_s']:.3g} s")
        sources = ', '.join(f"{name.replace('_', ' ')} {value * 1e3:.3f}"
                            for name, value in result['noise_budget'].items())
        logger.info(f"Sources of noise (parts per thousand): {sources}")


def _short_score(result):
    """Get a few words on how good a result is, for one-line summaries."""
    if result['precision'] is None:
        return f"comp mag={result['combined_mag']:.2f}"
    return f"prec={result['precision']:.6f}"


def _load_and_describe_map(config):
    """Load the bad pixel map, and print which one it is."""
    print("\n=== Loading Bad Pixel Map ===")
    bad_pixel_map = load_bad_pixel_map(config)
    if config['detector']['bad_pixel_map_path']:
        n_bad_pixels = np.sum(bad_pixel_map)
        print(f"Bad pixel map loaded: {n_bad_pixels} bad pixels ({n_bad_pixels / bad_pixel_map.size * 100:.2f}%)")
        print(f"Using: {config['detector']['bad_pixel_map_path']}")
    else:
        print("No bad pixel map for this instrument, so every pixel is assumed to be good")
    return bad_pixel_map


def _exposure(text):
    """Read the --exposure option: a rule, or a number of seconds."""
    if text in EXPOSURE_RULES:
        return text
    try:
        seconds = float(text)
    except ValueError:
        seconds = np.nan
    if not 0 < seconds < np.inf:
        raise argparse.ArgumentTypeError(f"'{text}' is not {', '.join(EXPOSURE_RULES)} or a number of seconds")
    return seconds


def _check_group_options(parser, args):
    """Stop if options were given that do not work together, rather than ignoring some of them."""
    if args.group:
        unused = [name for name in ('centered', 'map', 'resume', 'skip_failed', 'force_config') if getattr(args, name)]
        if unused:
            parser.error(f"--{unused[0].replace('_', '-')} does not work with --group")
        if args.exposure == 'most' and args.snr is None:
            parser.error("--exposure most also needs --snr, the signal-to-noise ratio that each target needs")
        if args.snr is not None and not 0 < args.snr < np.inf:
            parser.error("--snr must be greater than 0")
        if args.dither is not None and args.dither < 2:
            parser.error("--dither needs at least 2 positions")
        if args.dither and not args.absolute:
            parser.error("--dither needs --absolute, as comparison stars are not chosen for a dither")
        if args.dither_step is not None and not args.dither:
            parser.error("--dither-step needs --dither, the number of positions")
        if args.dither_step is not None and not 0 < args.dither_step < np.inf:
            parser.error("--dither-step must be greater than 0")
    else:
        unused = [name for name in ('absolute', 'exposure', 'snr', 'dither', 'dither_step')
                  if getattr(args, name) not in (None, False)]
        if unused:
            parser.error(f"--{unused[0].replace('_', '-')} needs --group, which can also be used for a single target")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='fieldplacer',
        description='Predict photometric precision, and find the best position on the detector for a target, or for '
                    'several at once',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single target, by name or Gaia ID
  fieldplacer --target TRAPPIST-1 --optimize --save --viz
  fieldplacer --target 2635476908753563008 --optimize --save --viz
  fieldplacer --target Gaia DR3 4393265392168829056 --optimize --save --viz

  # Several targets in one field, without comparison stars
  fieldplacer --group "GJ 3473" "LP 544-12" --absolute --save --viz

  # Batch processing: the best position for each target in turn
  fieldplacer --batch targets.txt --optimize --save --viz --map

  # Resume batch from specific date
  fieldplacer --batch targets.txt --resume 20250120 --optimize

  # Resume and skip failed targets
  fieldplacer --batch targets.txt --resume 20250120 --skip-failed --optimize

  # Another instrument, once you have described it with: fieldplacer setup NAME --fits IMAGE
  fieldplacer --instrument speculoos_Iz --target 123456789 --optimize --save --viz
        """
    )

    # Target specification (mutually exclusive)
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument('--target', nargs='+', metavar='NAME',
                              help='A single target: the name of a star or planet, or a Gaia ID, which is '
                                   "from DR2 unless you write, for example, 'Gaia DR3' before it")
    target_group.add_argument('--group', nargs='+', metavar='NAME',
                              help='Several targets to observe together: their names or Gaia IDs, or a file '
                                   'with one on each line. Finds the best pointing for all of them. Put quotes around '
                                   'names with spaces')
    target_group.add_argument('--batch', type=str, help='File with a list of targets to observe separately')

    parser.add_argument('--version', action='version', version=f'fieldplacer {__version__}')

    # Operation modes
    parser.add_argument('--optimize', action='store_true', help='Run position optimization')
    parser.add_argument('--centered', action='store_true', help='Run centered prediction')
    parser.add_argument('--save', action='store_true', help='Save results to JSON')
    parser.add_argument('--viz', action='store_true', help='Create visualization')
    parser.add_argument('--map', action='store_true', help='Create precision map')

    # Groups
    group_options = parser.add_argument_group('several targets in one field (with --group)')
    group_options.add_argument('--absolute', action='store_true',
                               help='Absolute photometry: do not use comparison stars')
    group_options.add_argument('--exposure', type=_exposure, default=None, metavar='{brightest,most,SECONDS}',
                               help='Exposure time: the one that suits the brightest target on the detector, the one '
                                    'that gets the most targets to the SNR given by --snr, or a number of seconds. '
                                    "Default: the fixed time in the instrument's profile, or else brightest")
    group_options.add_argument('--snr', type=float, default=None, metavar='SNR',
                               help="Only count targets that reach this signal-to-noise ratio in the profile's "
                                    'exposure.bin_minutes (10 minutes, unless you changed it)')
    group_options.add_argument('--dither', type=int, default=None, metavar='N',
                               help='Move the telescope between this many positions, so that no target stays on the '
                                    'same pixels. Finds the best place for the whole pattern. Needs --absolute')
    group_options.add_argument('--dither-step', type=float, default=None, metavar='ARCSEC',
                               help='Smallest distance between two positions of the dither. Default: enough for a '
                                    "target's apertures not to share a row or column, and at least 4 times the width "
                                    'of stars')

    # Output verbosity
    parser.add_argument('--verbosity', type=int, choices=[0, 1, 2], default=None,
                        help='Output verbosity: 0=quiet (one-line summaries only), '
                             '1=normal (detailed output), 2=verbose (includes parallel progress). '
                             'Defaults to 1 for single target, 0 for batch.')

    # Batch resume options
    parser.add_argument('--resume', type=str, metavar='YYYYMMDD',
                        help='Resume batch from specified date (format: YYYYMMDD)')
    parser.add_argument('--skip-failed', action='store_true',
                        help='Skip retrying failed targets when resuming (default: retry failed)')
    parser.add_argument('--force-config', action='store_true',
                        help='Override configuration validation errors when resuming')

    parser.add_argument('--bad-pixel-map', type=str, default=None, metavar='FILE',
                        help="Bad pixel map to use instead of the instrument's: a FITS file with 0 for good pixels "
                             'and anything else for bad')
    parser.add_argument('--config', type=str, default=None, metavar='PATH',
                        help='Settings file in JSON (default: config.json in ~/.fieldplacer, if there is one)')

    # Instrument
    parser.add_argument('--instrument', type=str, default=None, metavar='NAME',
                        help='Instrument profile to use (default: SPIRIT, as described in the config file). '
                             f"Available: {', '.join(available_instruments()) or 'none'}. "
                             'Add others with: fieldplacer setup')
    parser.add_argument('--precision', choices=PRECISION_MODELS, default=None,
                        help="Precision model to use instead of the instrument profile's")
    parser.add_argument('--rotate', type=float, default=0.0, metavar='DEGREES',
                        help='Turn the detector from its usual orientation, from north through east. Use 180 for '
                             'the other side of the meridian on mounts that flip')

    args = parser.parse_args(argv)
    _check_group_options(parser, args)

    # Set verbosity default based on mode
    if args.verbosity is None:
        if args.batch:
            args.verbosity = 0  # Default to quiet for batch
        else:
            args.verbosity = 1  # Default to normal for single target

    # Configure logging based on verbosity
    if args.verbosity == 0:
        log_level = logging.WARNING
    elif args.verbosity == 1:
        log_level = logging.INFO
    else:  # verbosity == 2
        log_level = logging.DEBUG

    logging.basicConfig(
        level=log_level,
        format='%(message)s'  # Clean format without timestamps/levels for user-facing output
    )

    # Resolve number of parallel jobs: env var overrides default; explicit kwarg (when called
    # programmatically) overrides env var. Default is 4 when neither is set.
    n_jobs = int(os.environ.get('N_CORES', 4))

    # Load configuration once
    try:
        config = load_config(config_path=args.config, instrument=args.instrument, precision_model=args.precision,
                             rotate=args.rotate, bad_pixel_map=args.bad_pixel_map)
    except (FileNotFoundError, ImportError, ValueError) as error:
        parser.error(str(error))

    # A resumed batch uses its original map instead, which is loaded below
    if not (args.batch and args.resume):
        try:
            bad_pixel_map = _load_and_describe_map(config)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    # Several targets at once
    if args.group:
        if args.absolute:
            config['run_label'] = '_'.join(filter(None, [
                config['run_label'], 'absolute', args.dither and f'dither{args.dither}']))
        try:
            result = run_group(args.group, config, bad_pixel_map, absolute=args.absolute, exposure=args.exposure,
                               snr_needed=args.snr, save_results=args.save, create_viz=args.viz,
                               dither=args.dither, dither_step=args.dither_step)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        if args.verbosity == 0:
            print(f"{result['name']} → {result['n_clean']} of {result['n_targets']} targets, "
                  f"RA={result['detector_center_ra']:.6f}, Dec={result['detector_center_dec']:.6f}"
                  + (f" for the first of {args.dither} positions" if args.dither else ''))

    # Single target mode (unchanged)
    elif args.target:
        (star,) = find_stars([' '.join(args.target)], config['use_local_db'])
        if star.problem:
            parser.error(star.problem)
        use_names([star], config)
        gaia_id = star.gaia_id

        logger.info("\n" + "=" * 60)
        logger.info(f"PROCESSING TARGET: {star.describe() if star.name else gaia_id.full}")
        logger.info("=" * 60)

        try:
            # Run centered prediction if requested
            if args.centered:
                logger.info("\n" + "=" * 60)
                logger.info("RUNNING CENTERED PREDICTION")
                logger.info("=" * 60)
                predict(gaia_id, config, bad_pixel_map, optimize=False, save_results=False,
                        create_viz=False, n_jobs=n_jobs)

            # Run optimization if requested
            if args.optimize:
                logger.info("\n" + "=" * 60)
                logger.info("RUNNING OPTIMIZATION")
                logger.info("=" * 60)
                predict(gaia_id, config, bad_pixel_map, optimize=True, save_results=args.save,
                        create_viz=args.viz, save_precision_map=args.map, n_jobs=n_jobs)

            # If no mode specified, default to centered prediction
            if not (args.centered or args.optimize):
                print("\n" + "=" * 60)
                print("RUNNING CENTERED PREDICTION (default)")
                print("=" * 60)
                predict(gaia_id, config, bad_pixel_map, optimize=False, save_results=False, create_viz=False,
                        n_jobs=n_jobs)
        except ValueError as error:  # such as a star that is not in the catalogue
            parser.error(str(error))

    # Batch mode
    elif args.batch:
        from datetime import datetime

        # Determine batch date
        if args.resume:
            # Validate date format
            date_str = args.resume
            try:
                datetime.strptime(date_str, "%Y%m%d")
            except ValueError:
                print(f"Error: Invalid date format '{date_str}'. Use YYYYMMDD (e.g., 20250120)")
                return

            print("\n" + "=" * 60)
            print(f"RESUMING BATCH: {args.batch} from {date_str}")
            print("=" * 60)
        else:
            date_str = datetime.now().strftime("%Y%m%d")
            print("\n" + "=" * 60)
            print(f"BATCH PROCESSING: {args.batch}")
            print("=" * 60)

        # Read target list
        try:
            targets = read_target_list(args.batch)
        except (FileNotFoundError, ValueError) as e:
            print(f"Error: {e}")
            return

        if len(targets) == 0:
            print("Error: No targets found in target list")
            return
        stars, seen = [], {}
        for star in find_stars(targets, config['use_local_db']):
            if star.gaia_id in seen:
                print(f"{star.asked} is the same star as {seen[star.gaia_id]}, so it is only processed once")
                continue
            if star.gaia_id is not None:
                seen[star.gaia_id] = star.asked
                if star.name:
                    logger.info(star.describe())
            stars.append(star)
        use_names(stars, config)

        # Create/access batch directory
        batch_dir = get_runs_dir(config) / labelled(f"batch_{date_str}", config)
        batch_dir.mkdir(parents=True, exist_ok=True)

        csv_path = batch_dir / f"batch_summary_{date_str}.csv"

        # Handle resume vs new batch
        if args.resume:
            # Load and validate metadata
            try:
                metadata = load_and_validate_batch_metadata(batch_dir, config, args.force_config)
            except (FileNotFoundError, ValueError) as e:
                print(f"Error: {e}")
                return

            # Override config to use original BPM
            original_bpm_path = metadata['bad_pixel_map']
            if original_bpm_path:
                original_bpm_path = str(find_file(original_bpm_path, 'bad_pixel_maps'))
            if original_bpm_path and not Path(original_bpm_path).exists():
                print(f"Error: Original bad pixel map not found: {original_bpm_path}")
                print("Cannot resume batch with a different bad pixel map.")
                return
            config['detector']['bad_pixel_map_path'] = original_bpm_path
            bad_pixel_map = _load_and_describe_map(config)

            # Read completed targets
            completed_ids = read_completed_targets(csv_path, skip_failed=args.skip_failed)

            n_completed = len(completed_ids)
            n_total = len(stars)
            n_remaining = n_total - n_completed

            print(f"\n=== Resume Summary ===")
            print(f"Total targets in list: {n_total}")
            print(f"Already completed: {n_completed}")
            print(f"Remaining to process: {n_remaining}")

            if args.skip_failed:
                print("Mode: Skipping failed targets")
            else:
                print("Mode: Retrying failed targets")

            # Filter target list
            stars = [star for star in stars if (star.gaia_id or star.asked) not in completed_ids]

            if len(stars) == 0:
                print("\nAll targets already completed. Nothing to do.")
                return

        else:
            # New batch - save metadata
            save_batch_metadata(batch_dir, date_str, args.batch, config)

            # Initialize new CSV
            csv_path = initialize_batch_csv(batch_dir)

        print(f"\nBatch directory: {batch_dir}")
        print(f"Results CSV: {csv_path}")
        print(f"Processing {len(stars)} targets...\n")

        # Process each target
        for i, star in enumerate(stars, 1):
            gaia_id = star.gaia_id
            logger.info("\n" + "=" * 60)
            logger.info(f"TARGET {i}/{len(stars)}: {star.asked}")
            logger.info("=" * 60)

            try:
                if star.problem:
                    raise ValueError(star.problem)
                # Create output directory for this target (flat structure)
                target_output_dir = get_runs_dir(config) / labelled(f"{file_name(gaia_id, config)}_{date_str}", config)
                target_output_dir.mkdir(parents=True, exist_ok=True)

                # Run optimization with explicit output directory
                result = predict(gaia_id, config, bad_pixel_map, optimize=True,
                                 save_results=args.save, create_viz=args.viz,
                                 save_precision_map=args.map,
                                 output_dir=target_output_dir,
                                 n_jobs=n_jobs)

                # Append to batch CSV
                append_to_batch_csv(csv_path, result)

                if args.verbosity == 0:
                    print(f"[{i}/{len(stars)}] {star.asked} → SUCCESS ({_short_score(result)}, "
                          f"{result['n_comparison_stars']} comps, {result['processing_time_seconds']:.1f}s)")
                else:
                    logger.info(f"✓ Target {star.asked} completed successfully")

            except Exception as e:
                # Handle failure
                if args.verbosity == 0:
                    print(f"[{i}/{len(stars)}] {star.asked} → FAILED ({star.problem or str(e)[:50]})")
                else:
                    logger.error(f"✗ Target {star.asked} FAILED: {e}")

                # Write failure to CSV
                failed_result = {
                    'name': star.name,
                    'gaia_id': gaia_id,
                    'gaia_release': None if gaia_id is None else gaia_id.release,
                    'status': 'FAILED',
                    'timestamp': datetime.now().isoformat(),
                    'reference_image': short_path(config.get('reference_image')),
                    'bad_pixel_map': short_path(config['detector']['bad_pixel_map_path']),
                    'error_message': str(e)
                }
                failed_result.update({key: config[key] for key in ('instrument', 'precision_model', 'band', 'rotate_deg')
                                      if key in config})
                append_to_batch_csv(csv_path, failed_result)

        print("\n" + "=" * 60)
        print("BATCH PROCESSING COMPLETE")
        print("=" * 60)
        print(f"Results saved to: {csv_path}")

