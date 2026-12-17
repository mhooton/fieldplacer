import json
from pathlib import Path

import numpy as np
from . import noise_model
from .fits_reader import find_image, matrix_from_wcs, read_wcs
from .gaia_queries import use_local_database
from .instrument_profile import (ANGLES, FIELDS, MATRIX, check_profile, describe_matrix,
                                get_value, load_profile, profile_to_config, set_value)
from .paths import find_file, home_dir

# Used when no instrument is chosen
DEFAULT_INSTRUMENT = 'spirit'

def load_config(config_path=None, instrument=None, precision_model=None, rotate=0.0, bad_pixel_map=None):
    """
    Load the configuration.

    The instrument is described by a profile. If none is chosen, the instrument is
    SPIRIT, and any settings in the configuration file replace those in its profile.

    Args:
        config_path: Path to JSON config file. Default: config.json in the user's own folder, if there is one.
        instrument: Name of an instrument profile. Default: config['instrument'], if it is set.
        precision_model: Precision model to use instead of the profile's
        rotate: Angle to turn the detector by, from north through east (degrees)
        bad_pixel_map: Path or name of a bad pixel map to use instead of the instrument's

    Returns:
        Dictionary containing configuration parameters
    """
    if config_path is None and (home_dir() / 'config.json').exists():
        config_path = home_dir() / 'config.json'
    config = {}
    if config_path is not None:
        with open(config_path, 'r') as f:
            config = json.load(f)

    instrument = instrument or config.get('instrument')
    if instrument:
        config = profile_to_config(load_profile(instrument), config, precision_model, rotate)
        label = [config['instrument'], precision_model, _rotation_label(rotate)]
    else:
        config = _spirit_config(config, config_path, precision_model, rotate)
        # Without the instrument's name, as the folders have always been called this
        label = [precision_model, _rotation_label(rotate)]
    config['run_label'] = '_'.join(filter(None, label))
    if bad_pixel_map:
        config['detector']['bad_pixel_map_path'] = str(find_file(bad_pixel_map, 'bad_pixel_maps'))
    config['use_local_db'] = use_local_database(config.get('use_local_db'))

    if config['precision_model'] == 'mphot':
        # Find any problem now, rather than once for each target
        noise_model.import_mphot()
        for kind, curve in (('systems', 'efficiency'), ('filters', 'filter')):
            if isinstance(config['throughput'][curve], str):
                noise_model.read_curve(noise_model.find_curve(config['throughput'][curve], kind))
    _print_detector(config, f"Instrument: {config['instrument']} ({config['precision_model']} model)")
    print(f"Star catalogue: {'local Gaia database' if config['use_local_db'] else 'online Gaia archive'}")
    return config


def _spirit_config(settings, config_path, precision_model, rotate):
    """
    Build the configuration for SPIRIT from its profile and the settings in a configuration file.

    Args:
        settings: Contents of the configuration file
        config_path: Path to that file, for messages
        precision_model, rotate: As for load_config

    Returns:
        Configuration dictionary
    """
    profile = load_profile(DEFAULT_INSTRUMENT)
    for name in FIELDS:
        value = get_value(settings, name)
        if value is not None and name not in (*ANGLES, 'detector.bad_pixel_map'):
            set_value(profile, name, value)

    if 'reference_image' in settings:
        reference_image = str(Path(settings['reference_image']).expanduser())
        print(f"Loading detector parameters from: {reference_image}")
        detector = load_detector_from_fits(reference_image)
        given = settings.get('detector', {})
        ignored = [key for key in ('width_pixels', 'height_pixels', 'pixel_scale_arcsec')
                   if key in given and not np.isclose(given[key], detector[key], rtol=1e-3)]
        if ignored:
            print(f"WARNING: {', '.join(ignored)} in {config_path} is ignored, as the reference image gives it")
        for name in ('detector.width_pixels', 'detector.height_pixels', MATRIX):
            set_value(profile, name, detector[name.split('.')[1]])

    if settings:
        check_profile(profile, f"SPIRIT, with the settings in {config_path},")
    config = profile_to_config(profile, settings, precision_model, rotate)
    if 'reference_image' in settings:
        config['reference_image'] = reference_image
    bad_pixel_map = settings.get('detector', {}).get('bad_pixel_map_path')
    if bad_pixel_map:
        config['detector']['bad_pixel_map_path'] = str(find_file(bad_pixel_map, 'bad_pixel_maps'))
    if settings.get('use_latest_BPM'):
        print(f"WARNING: use_latest_BPM in {config_path} no longer does anything. Give the map with --bad-pixel-map")
    return config


def _rotation_label(rotate):
    """Get the part of a folder name that gives the rotation, or None if there is none."""
    return f'rot{rotate:g}' if rotate else None


def _print_detector(config, title):
    """Print a summary of the detector."""
    detector, wcs = config['detector'], config['wcs']
    scale, rotation, mirrored = describe_matrix([[wcs['pc1_1'], wcs['pc1_2']], [wcs['pc2_1'], wcs['pc2_2']]])
    width, height = detector['width_pixels'], detector['height_pixels']
    print(f"\n=== {title} ===")
    print(f"Dimensions: {width} × {height} pixels")
    print(f"Pixel scale: {scale:.4f} arcsec/pixel")
    print(f"Field of view: {width * scale / 60:.2f}' × {height * scale / 60:.2f}'")
    print(f"Orientation: top of image is {rotation:.1f}° from north through east{', mirrored' if mirrored else ''}")


def load_detector_from_fits(fits_path):
    """
    Get the size, scale and orientation of a detector from a plate-solved FITS image.

    Args:
        fits_path: Path to plate-solved FITS file

    Returns:
        Dictionary with width_pixels, height_pixels, pixel_scale_arcsec and matrix_deg_per_pixel. The
        orientation and scale are given as a single matrix, however the header gives them.
    """
    header, _, _ = find_image(fits_path)
    width, height = int(header['NAXIS1']), int(header['NAXIS2'])
    wcs = read_wcs(header)
    if wcs is None:
        raise ValueError(f"Reference image {fits_path} has no celestial WCS. It must be plate-solved.")
    matrix, _ = matrix_from_wcs(wcs, width, height)
    return {'width_pixels': width, 'height_pixels': height, 'pixel_scale_arcsec': describe_matrix(matrix)[0],
            'matrix_deg_per_pixel': np.asarray(matrix).tolist()}
