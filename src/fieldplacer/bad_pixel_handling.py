from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .fits_reader import find_image


def load_bad_pixel_map(config):
    """
    Load the bad pixel map named in the configuration.

    Returns:
        2D boolean array where True = bad pixel. If there is no map, every pixel is assumed to be good.
    """
    bpm_path = config['detector']['bad_pixel_map_path']
    if not bpm_path:
        return np.zeros((config['detector']['height_pixels'], config['detector']['width_pixels']), dtype=bool)
    if not Path(bpm_path).exists():
        raise FileNotFoundError(f"Bad pixel map for {config['instrument']} not found: {bpm_path}")
    return read_bad_pixel_map(bpm_path, config)


def read_bad_pixel_map(bpm_path, config):
    """
    Read a bad pixel map, and check that it is for this detector.

    Args:
        bpm_path: Path to FITS file, with 0 for good pixels and anything else for bad
        config: Configuration dictionary

    Returns:
        2D boolean array where True = bad pixel
    """
    _, data, _ = find_image(bpm_path)
    bad_pixel_map = data.astype(bool)

    expected = config['detector']['height_pixels'], config['detector']['width_pixels']
    if bad_pixel_map.shape != expected:
        raise ValueError(f"Bad pixel map {bpm_path} is {bad_pixel_map.shape[1]}x{bad_pixel_map.shape[0]} pixels, "
                         f"but the detector is {expected[1]}x{expected[0]}")
    if bad_pixel_map.mean() > 0.5:
        raise ValueError(f"Bad pixel map {bpm_path} marks {bad_pixel_map.mean():.0%} of pixels as bad. "
                         f"It should be 0 for good pixels and 1 for bad.")
    return bad_pixel_map


def aperture_contains_bad_pixels(x, y, radius, bad_pixel_map):
    """
    Check if a circular aperture contains any bad pixels.

    Args:
        x: Aperture center X coordinate (pixel)
        y: Aperture center Y coordinate (pixel)
        radius: Aperture radius (pixels)
        bad_pixel_map: 2D boolean array where True = bad pixel

    Returns:
        True if aperture contains any bad pixels, False otherwise
    """
    # Get bounding box around aperture
    x_min = max(0, int(np.floor(x - radius)))
    x_max = min(bad_pixel_map.shape[1], int(np.ceil(x + radius)) + 1)
    y_min = max(0, int(np.floor(y - radius)))
    y_max = min(bad_pixel_map.shape[0], int(np.ceil(y + radius)) + 1)

    # Create coordinate grids for the bounding box
    yy, xx = np.mgrid[y_min:y_max, x_min:x_max]

    # Calculate distances from aperture center
    distances = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)

    # Check if any bad pixels are within the aperture
    mask = distances <= radius
    if np.any(mask):
        return np.any(bad_pixel_map[y_min:y_max, x_min:x_max][mask])
    return False

def distance_to_bad_pixels(bad_pixel_map):
    """
    Get the distance from every pixel to the nearest bad one.

    Returns:
        2D array of distances (pixels), infinite if there are no bad pixels
    """
    if not bad_pixel_map.any():
        return np.full(bad_pixel_map.shape, np.inf)
    return distance_transform_edt(~bad_pixel_map)


def distance_to_nearest_hazard(x, y, bad_pixel_map, det_width, det_height, edge_padding, distances=None):
    """
    Calculate distance from position to nearest hazard (bad pixel or detector edge).

    This is used as a tiebreaker among positions with equal precision - we prefer
    positions that are farther from both bad pixels and edges, maximizing the
    "safe zone" for small drifts.

    Args:
        x: Position X coordinate (pixel)
        y: Position Y coordinate (pixel)
        bad_pixel_map: 2D boolean array where True = bad pixel
        det_width: Detector width (pixels)
        det_height: Detector height (pixels)
        edge_padding: Edge padding (pixels)
        distances: Array from distance_to_bad_pixels, which saves time when testing many positions

    Returns:
        Distance to nearest hazard (pixels)
    """
    # Calculate distance to edges (with padding)
    dist_to_left = x - edge_padding
    dist_to_right = (det_width - edge_padding) - x
    dist_to_bottom = y - edge_padding
    dist_to_top = (det_height - edge_padding) - y

    dist_to_edge = min(dist_to_left, dist_to_right, dist_to_bottom, dist_to_top)

    if distances is not None and x == int(x) and y == int(y):
        return min(dist_to_edge, distances[int(y), int(x)])

    # Find all bad pixel locations
    bad_y, bad_x = np.where(bad_pixel_map)

    if len(bad_y) == 0:
        # No bad pixels on detector - only edge distance matters
        return dist_to_edge

    # Calculate distances from (x, y) to all bad pixels
    distances_to_bad = np.sqrt((bad_x - x) ** 2 + (bad_y - y) ** 2)
    dist_to_bad_pixel = np.min(distances_to_bad)

    # Return the minimum of the two distances (nearest hazard)
    return min(dist_to_edge, dist_to_bad_pixel)
