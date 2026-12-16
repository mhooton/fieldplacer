import numpy as np
from coordinate_utils import sky_to_pixel, create_wcs
from bad_pixel_handling import aperture_contains_bad_pixels
from precision_prediction import convert_j_to_zyj, combined_mag

def calculate_expansion_factor(config):
    """
    Calculate FOV expansion factor needed to cover all detector positions.

    When optimizing, the target can be placed anywhere on the detector (within
    edge constraints). The worst case is target at one edge - we need to query
    far enough to include comparison stars that could appear at the opposite edge
    of the detector.

    Args:
        config: Configuration dictionary

    Returns:
        Expansion factor (>= 1.0)
    """
    width_pix = config['detector']['width_pixels']
    height_pix = config['detector']['height_pixels']
    edge_padding = config['detector']['edge_padding_pixels']
    aperture_radius = config['aperture']['radius_pixels']

    # Maximum distance from target position to detector edge
    # (target can be placed at edge + padding + aperture constraints)
    max_distance_x = width_pix - (edge_padding + aperture_radius)
    max_distance_y = height_pix - (edge_padding + aperture_radius)

    # Query needs to extend this far in all directions from target
    # So total query size is 2× this distance, relative to the detector size
    width_expansion = 2 * max_distance_x / width_pix
    height_expansion = 2 * max_distance_y / height_pix

    # Use the larger expansion factor and add small safety margin
    expansion = max(width_expansion, height_expansion) * 1.01

    return max(1.0, expansion)

def magnitude_limits(target_mag, config):
    """
    Get the range of magnitudes that comparison stars can have.

    Args:
        target_mag: Target magnitude, in the same band as the comparison stars
        config: Configuration dictionary

    Returns:
        brightest, faintest: Magnitudes. brightest is -inf if there is no limit.
    """
    limits = config['comparison_star_limits']
    return target_mag + limits['brighter_limit'], target_mag + limits['fainter_limit']


def stars_in_magnitude_range(stars, target_id, target_mag, config):
    """Get the stars in a table that are within the magnitude limits, leaving out the target."""
    brightest, faintest = magnitude_limits(target_mag, config)
    return stars[(stars['source_id'] != int(target_id)) & (stars['mag'] < faintest) & (stars['mag'] > brightest)]


def aperture_on_detector(x, y, radius, detector_width, detector_height, padding):
    """
    Check if aperture is fully on detector with padding.

    Args:
        x: Aperture center X coordinate (pixel), scalar or array
        y: Aperture center Y coordinate (pixel), scalar or array
        radius: Aperture radius (pixels)
        detector_width: Detector width (pixels)
        detector_height: Detector height (pixels)
        padding: Edge padding (pixels)

    Returns:
        True if aperture is fully on detector (with padding), False otherwise
    """
    min_coord = radius + padding
    max_x = detector_width - radius - padding
    max_y = detector_height - radius - padding

    return (x >= min_coord) & (x <= max_x) & (y >= min_coord) & (y <= max_y)


def select_comparison_stars(target_x_det, target_y_det,
                            comp_x, comp_y, comp_jmags,
                            bad_pixel_map, config, n_comparison=None):
    """
    Select optimal comparison stars for differential photometry at a given detector position.

    This function filters comparison stars based on:
    1. Detector positioning (aperture must be fully on detector)
    2. Bad pixel contamination (aperture must be clean)
    3. Minimum separation from target (optional, via config)

    Args:
        target_x_det: Target X position in detector coordinates (pixels)
        target_y_det: Target Y position in detector coordinates (pixels)
        comp_x: Array of comparison star X positions in detector coordinates (pixels)
        comp_y: Array of comparison star Y positions in detector coordinates (pixels)
        comp_jmags: Array of comparison star magnitudes, in the instrument's catalogue band
        bad_pixel_map: 2D boolean array where True = bad pixel
        config: Configuration dictionary containing:
                - detector: width_pixels, height_pixels, edge_padding_pixels
                - aperture: radius_pixels
                - comparison_star_limits: (optional) min_separation_pixels, max_stars
        n_comparison: Maximum number of comparison stars to select (if None, uses max_stars, or 4)

    Returns:
        dict containing:
            - 'selected_stars': List of indices into comp_stars for selected comparison stars
            - 'combined_mag': Combined magnitude of selected comparison stars (in zYJ for SPIRIT)
            - 'n_valid': Number of valid comparison stars found
            - 'pixel_positions': List of (x, y) tuples for selected stars in detector coords
            - 'j_magnitudes': List of catalogue magnitudes for selected stars
    """
    # Extract config parameters
    det_width = config['detector']['width_pixels']
    det_height = config['detector']['height_pixels']
    aperture_radius = config['aperture']['radius_pixels']
    edge_padding = config['detector']['edge_padding_pixels']

    # Optional minimum separation
    min_separation = config.get('comparison_star_limits', {}).get('min_separation_pixels', 0)
    if n_comparison is None:
        n_comparison = config.get('comparison_star_limits', {}).get('max_stars', 4)

    # Filter comparison stars: on detector, and minimum separation (if specified)
    comp_x, comp_y = np.asarray(comp_x, dtype=float), np.asarray(comp_y, dtype=float)
    comp_mags = np.asarray(comp_jmags)
    usable = aperture_on_detector(comp_x, comp_y, aperture_radius, det_width, det_height, edge_padding)
    if min_separation > 0:
        usable &= np.hypot(comp_x - target_x_det, comp_y - target_y_det) >= min_separation
    candidates = np.flatnonzero(usable)

    # Take the brightest with clean apertures, until there are enough
    valid_comps = []
    valid_comp_positions = []
    valid_comp_mags = []
    for j in candidates[np.argsort(comp_mags[candidates], kind='stable')]:
        if len(valid_comps) == n_comparison:
            break
        if aperture_contains_bad_pixels(comp_x[j], comp_y[j], aperture_radius, bad_pixel_map):
            continue
        valid_comps.append(int(j))
        valid_comp_positions.append((comp_x[j], comp_y[j]))
        valid_comp_mags.append(comp_mags[j])

    # Calculate combined magnitude if we have valid comparison stars
    combined_mag_val = None
    if len(valid_comps) > 0:
        valid_comp_mags = np.array(valid_comp_mags)
        # Convert J magnitudes to zYJ
        comp_zyj = convert_j_to_zyj(valid_comp_mags, config)
        # Calculate combined magnitude
        combined_mag_val = combined_mag(comp_zyj)

    return {
        'selected_stars': valid_comps,
        'combined_mag': combined_mag_val,
        'n_valid': len(valid_comps),
        'pixel_positions': valid_comp_positions,
        'j_magnitudes': valid_comp_mags
    }
