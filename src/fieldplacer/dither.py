"""
Makes dither patterns: the positions to move a field between, so that no star stays on the same pixels.

The positions are the dots of a Costas array, on a grid of cells. No two dots share a row or a column, so a bad
one only affects a target once. No two pairs of dots are separated by the same amount in the same direction, so
every pair of positions compares different pixels. This helps to separate the detector's sensitivity from the sky
(Arendt, Fixsen & Moseley 2000, ApJ 536, 500).
"""
import numpy as np

from .blends import star_width

# A step of this many times the width of stars (FWHM) clears a star's own light, to measure the sky there
CLEAR_WIDTHS = 4


def costas_array(n):
    """
    Get the most compact set of positions that Welch's method gives.

    For a prime p with a primitive root g, the dots are at (i, g^i mod p). Any n columns in a row will do.

    Args:
        n: Number of positions, at least 2

    Returns:
        Array of integers with a row for each position and columns x, y. Both start at 0.
    """
    p = n + 1
    while any(p % factor == 0 for factor in range(2, int(p ** 0.5) + 1)):
        p += 1
    best, smallest = None, None
    for g in range(2, p):
        powers = [pow(g, i, p) for i in range(p - 1)]
        if len(set(powers)) < p - 1:
            continue  # not a primitive root
        for start in range(p - 1):
            y = np.array([powers[(start + i) % (p - 1)] for i in range(n)])
            dots = np.column_stack([np.arange(n), y - y.min()])
            apart = separations(dots)
            # Prefer a small pattern, then one with its closest positions far apart
            size = round(apart.max(), 6), -round(apart.min(), 6)
            if smallest is None or size < smallest:
                best, smallest = dots, size
    return best


def separations(positions):
    """Get the distance between each pair of positions."""
    first, second = np.triu_indices(len(positions), 1)
    return np.hypot(*(positions[first] - positions[second]).T)


def dither_pattern(n, config, step_arcsec=None):
    """
    Make a dither pattern for an instrument.

    Args:
        n: Number of positions, at least 2
        config: Configuration dictionary
        step_arcsec: Smallest distance between any two positions. By default, it is enough for a target's
                     apertures not to share a row or column, and to clear the light of a typical star.

    Returns:
        Array with a row for each position, and columns x, y: how far a star moves from the first (pixels)

    Raises:
        ValueError: If the pattern would not fit on the detector
    """
    detector, radius = config['detector'], config['aperture']['radius_pixels']
    dots = costas_array(n)
    closest = separations(dots).min()
    if step_arcsec is None:
        cell = max(2 * radius + 1, CLEAR_WIDTHS * star_width(config) / detector['pixel_scale_arcsec'] / closest)
    else:
        cell = step_arcsec / detector['pixel_scale_arcsec'] / closest
    pattern = (dots - dots[0]) * float(cell)

    margin = radius + detector['edge_padding_pixels']
    space = np.array([detector['width_pixels'], detector['height_pixels']]) - 2 * margin
    if (np.ptp(pattern, axis=0) > space).any():
        size = np.ptp(pattern, axis=0).max() * detector['pixel_scale_arcsec']
        raise ValueError(f"A dither of {n} positions would be {size:.0f} arcsec across, which does not fit on the "
                         f"detector. Use fewer positions or a smaller --dither-step")
    return pattern
