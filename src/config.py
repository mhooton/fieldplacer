import json
from pathlib import Path
import numpy as np
import noise_model
from fits_reader import find_image, matrix_from_wcs, read_wcs
from instrument_profile import (SPECULOOS_SERVER, describe_matrix, field_of_view, get_value, load_profile,
                                profile_to_config, rotate_matrix)
from paths import CONFIG_DIR, BPM_DIR, REF_IMAGE_DIR

def load_config(config_path=None, instrument=None, precision_model=None, rotate=0.0):
    """
    Load configuration from JSON file.

    The instrument is described either by a profile in instruments/, or (for SPIRIT) by the
    reference image and detector settings in the configuration file itself.

    Args:
        config_path: Path to JSON config file (if None, uses default)
        instrument: Name of an instrument profile. Default: config['instrument'], if it is set.
        precision_model: Precision model to use instead of the profile's
        rotate: Angle to turn the detector by, from north through east (degrees)

    Returns:
        Dictionary containing configuration parameters
    """
    if config_path is None:
        config_path = CONFIG_DIR / "config.json"

    with open(config_path, 'r') as f:
        config = json.load(f)

    instrument = instrument or config.get('instrument')
    if instrument:
        profile = load_profile(instrument)
        config = profile_to_config(profile, config, precision_model, rotate)
        config['speculoos_bad_pixel_maps'] = get_value(profile, 'detector.bad_pixel_map') == SPECULOOS_SERVER
        if config['precision_model'] == 'mphot':
            # Find any problem now, rather than once for each target
            noise_model.import_mphot()
            for kind, curve in (('systems', 'efficiency'), ('filters', 'filter')):
                if isinstance(config['throughput'][curve], str):
                    noise_model.read_curve(noise_model.find_curve(config['throughput'][curve], kind))
        config['run_label'] = '_'.join(filter(None, [config['instrument'], precision_model, _rotation_label(rotate)]))
        _print_detector(config, f"Instrument: {config['instrument']} ({config['precision_model']} model)")
        return config

    if precision_model not in (None, 'spirit_tree'):
        raise ValueError(f"The {precision_model} model needs an instrument profile. Choose one with --instrument.")

    # Convert relative paths in config to absolute paths
    if 'reference_image' in config:
        ref_path = Path(config['reference_image'])
        if not ref_path.is_absolute():
            config['reference_image'] = str(REF_IMAGE_DIR / ref_path)

    if 'bad_pixel_map_path' in config.get('detector', {}):
        bpm_path = Path(config['detector']['bad_pixel_map_path'])
        if not bpm_path.is_absolute():
            config['detector']['bad_pixel_map_path'] = str(BPM_DIR / bpm_path)

    # If reference_image is provided, extract detector/WCS parameters from it
    if 'reference_image' in config:
        print(f"Loading detector parameters from: {config['reference_image']}")
        fits_params = load_detector_from_fits(config['reference_image'])

        # Merge FITS-derived parameters into config
        if 'detector' not in config:
            config['detector'] = {}

        ignored = [key for key, value in fits_params['detector'].items()
                   if key in config['detector'] and not np.isclose(config['detector'][key], value, rtol=1e-3)]
        if ignored:
            print(f"WARNING: {', '.join(ignored)} in {config_path} is ignored, as the reference image gives it")

        config['detector'].update(fits_params['detector'])
        config['wcs'] = fits_params['wcs']
        config['field_of_view'] = fits_params['field_of_view']

    if rotate:
        pc = config['wcs']
        matrix = rotate_matrix([[pc['pc1_1'], pc['pc1_2']], [pc['pc2_1'], pc['pc2_2']]], rotate)
        config.update(_matrix_settings(matrix, config['detector']['width_pixels'], config['detector']['height_pixels']))
        config['run_label'] = _rotation_label(rotate)

    return config


def _rotation_label(rotate):
    """Get the part of a folder name that gives the rotation, or None if there is none."""
    return f'rot{rotate:g}' if rotate else None


def _matrix_settings(matrix, width, height):
    """Get the configuration settings that depend on the pixel-to-sky matrix."""
    (pc1_1, pc1_2), (pc2_1, pc2_2) = np.asarray(matrix).tolist()
    return {'wcs': {'pc1_1': pc1_1, 'pc1_2': pc1_2, 'pc2_1': pc2_1, 'pc2_2': pc2_2},
            'field_of_view': field_of_view(matrix, width, height)}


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
    Extract detector and WCS parameters from a plate-solved FITS image.

    Args:
        fits_path: Path to plate-solved FITS file

    Returns:
        Dictionary containing detector and WCS parameters. The orientation and scale are
        given as a single matrix in degrees per pixel, however the header gives them.
    """
    header, _, _ = find_image(fits_path)
    width, height = int(header['NAXIS1']), int(header['NAXIS2'])
    wcs = read_wcs(header)
    if wcs is None:
        raise ValueError(f"Reference image {fits_path} has no celestial WCS. It must be plate-solved.")
    matrix, _ = matrix_from_wcs(wcs, width, height)

    params = {'detector': {'width_pixels': width, 'height_pixels': height,
                           'pixel_scale_arcsec': describe_matrix(matrix)[0]},
              **_matrix_settings(matrix, width, height)}
    _print_detector(params, 'Detector Parameters from FITS')
    return params
