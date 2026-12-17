"""
Finds stars close enough to the target to put light in its photometric aperture.

Moving the target on the detector does not help with these, so they are only reported.
"""
import logging

import numpy as np

from .coordinate_utils import get_current_julian_year, propagate_to_now, sky_to_offset
from .gaia_queries import get_nearby_stars
from .utils import target_name

logger = logging.getLogger(__name__)

# Report stars that add at least this much to the target's light
SMALLEST_FRACTION = 0.01
# Shape of the faint outer parts of stars in ground-based images (the beta of a Moffat profile)
MOFFAT_BETA = 2.5
# How far from the aperture to look, in units of the width of stars
SEARCH_WIDTHS = 8


def star_width(config):
    """Width of stars (FWHM) in arcseconds. An aperture is usually about 1.5 times this, if the profile has none."""
    radius = config['aperture']['radius_pixels'] * config['detector']['pixel_scale_arcsec']
    return config.get('conditions', {}).get('seeing_arcsec') or radius / 1.5


def brightness(distance, fwhm):
    """Light per unit area at a distance from the centre of a star, as a fraction of all its light."""
    core = fwhm / (2 * np.sqrt(2 ** (1 / MOFFAT_BETA) - 1))
    return (1 + (distance / core) ** 2) ** -MOFFAT_BETA * (MOFFAT_BETA - 1) / (np.pi * core ** 2)


def light_in_aperture(distance, radius, fwhm):
    """
    Fraction of a star's light that falls in an aperture that may not be centred on it.

    Args:
        distance: From the star to the centre of the aperture
        radius: Of the aperture, in the same units
        fwhm: Width of the star, in the same units
    """
    # Add up the light at the centres of a grid of small squares that covers the aperture
    step = min(radius, fwhm) / 20
    side = np.arange(-radius + step / 2, radius, step)
    x, y = np.meshgrid(side, side)
    inside = np.hypot(x, y) <= radius
    return float(np.sum(brightness(np.hypot(x[inside] - distance, y[inside]), fwhm)) * step ** 2)


def find_blended_stars(gaia_id, target, config):
    """
    Find stars that put light in the target's aperture, and warn about them.

    Brightness is compared in the Gaia G band, as it is the only one measured for nearly every star,
    including very close pairs. The fractions are estimates, as the instrument's filter is different.

    Args:
        gaia_id: Gaia source_id of the target
        target: Dictionary from gaia_queries.get_target_properties
        config: Configuration dictionary

    Returns:
        List of dictionaries, one for each star, with the most important first. None if it was not
        possible to check.
    """
    return find_blended_stars_of_group([gaia_id], [target], config)[0]


def find_blended_stars_of_group(gaia_ids, targets, config):
    """
    Find stars that put light in the aperture of each of several targets, and warn about them.

    Args: As for find_blended_stars, with a list of each

    Returns:
        List of results, one for each target, as for find_blended_stars
    """
    radius = config['aperture']['radius_pixels'] * config['detector']['pixel_scale_arcsec']
    fwhm = star_width(config)
    positions = [propagate_to_now(target) for target in targets]
    # The search uses catalogue positions, and a companion that moves with the target has moved as far since then
    moved = [np.hypot(target['pmra'], target['pmdec']) / 1000 * abs(get_current_julian_year() - target['ref_epoch'])
             for target in targets]
    try:
        nearby = get_nearby_stars([target['source_id'] for target in targets], *zip(*positions),
                                  [(radius + SEARCH_WIDTHS * fwhm + distance) / 3600 for distance in moved],
                                  config.get('use_local_db', True))
    except Exception as error:  # the Gaia archive can fail in many ways, and this is only for information
        logger.warning(f"Stars close to the target could not be checked: {error}")
        return [None] * len(targets)
    return [_find_blended(target_name(gaia_id, config) or gaia_id, target, stars, *position, radius, fwhm)
            for gaia_id, target, stars, position in zip(gaia_ids, targets, nearby, positions)]


def _find_blended(name, target, stars, ra, dec, radius, fwhm):
    """
    Find which stars in a table matter to a target, and warn about them.

    Args:
        name: What to call the target in warnings
        target: As for find_blended_stars
        stars: Table from gaia_queries.get_nearby_stars
        ra, dec: Current position of the target (degrees)
        radius, fwhm: Of the aperture and stars (arcsec)
    """
    if target['g_mag'] is None:
        logger.warning(f"Stars close to target {name} were not checked, as it has no Gaia G magnitude")
        return None
    centred = light_in_aperture(0, radius, fwhm)
    blended = []
    for star in stars:
        distance = float(np.hypot(*sky_to_offset(float(star['ra']), float(star['dec']), ra, dec))) * 3600
        difference = float(star['mag']) - target['g_mag']
        fraction = 10 ** (-0.4 * difference) * light_in_aperture(distance, radius, fwhm) / centred
        if fraction >= SMALLEST_FRACTION:
            blended.append({'gaia_id': int(star['source_id']), 'distance_arcsec': round(distance, 2),
                            'g_mag_difference': round(difference, 2), 'light_fraction': round(fraction, 4)})
    blended.sort(key=lambda star: -star['light_fraction'])

    for star in blended:
        place = 'inside' if star['distance_arcsec'] <= radius else 'just outside'
        logger.warning(f"WARNING: another star is {place} the aperture of target {name}. Gaia {star['gaia_id']} is "
                       f"{star['distance_arcsec']:.1f} arcsec away, and adds about {star['light_fraction']:.0%} "
                       f"to the target's light")
    return blended


def total_light(blended):
    """Light from all blended stars, as a fraction of the target's. None if it was not possible to check."""
    return None if blended is None else round(sum(star['light_fraction'] for star in blended), 4)
