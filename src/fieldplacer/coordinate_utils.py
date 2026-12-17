import erfa
import numpy as np
from datetime import datetime
from astropy.time import Time
from astropy.wcs import WCS

def propagate_position(ra, dec, pmra, pmdec, ref_epoch, target_epoch):
    """
    Propagate star position from reference epoch to target epoch using proper motion.

    Args:
        ra: Right ascension at reference epoch (degrees)
        dec: Declination at reference epoch (degrees)
        pmra: Proper motion in RA * cos(dec) (mas/yr)
        pmdec: Proper motion in Dec (mas/yr)
        ref_epoch: Reference epoch (Julian year, e.g., 2015.5)
        target_epoch: Target observation epoch (Julian year)

    Returns:
        ra_new, dec_new: Propagated coordinates (degrees), with RA in [0, 360)
    """
    # Handle missing proper motions (treat as zero)
    if pmra is None or np.ma.is_masked(pmra) or not np.isfinite(pmra):
        pmra = 0.0
    if pmdec is None or np.ma.is_masked(pmdec) or not np.isfinite(pmdec):
        pmdec = 0.0

    # Time difference in years
    dt = target_epoch - ref_epoch

    # Convert proper motions from mas/yr to degrees/yr
    pmra_deg = pmra / (3600.0 * 1000.0)  # mas -> degrees
    pmdec_deg = pmdec / (3600.0 * 1000.0)

    # Propagate positions. Gaia's pmra is an on-sky rate (it includes the cos(dec)
    # factor), so both components are offsets on the sky, which works at any declination.
    return offset_to_sky(pmra_deg * dt, pmdec_deg * dt, ra, dec)


def propagate_to_now(target):
    """
    Propagate a target from its catalogue epoch to the current epoch.

    Args:
        target: Dictionary returned by gaia_queries.get_target_properties

    Returns:
        ra, dec: Current coordinates (degrees)
    """
    return propagate_position(target['ra'], target['dec'], target['pmra'], target['pmdec'],
                              target['ref_epoch'], get_current_julian_year())

def get_current_julian_year():
    """
    Get current date as Julian year.

    Returns:
        Current Julian year (e.g., 2025.789)
    """

    now = datetime.now()
    t = Time(now)
    return t.jyear

def sky_to_offset(ra, dec, ra0, dec0):
    """
    Offset of a position on the sky from a reference position, as measured in an image
    centred on the reference position. Unlike a difference in RA, this works at any
    declination and across RA = 0/360.

    Args:
        ra, dec: Position (degrees), scalar or array
        ra0, dec0: Reference position (degrees)

    Returns:
        east, north: Offset in degrees on the sky
    """
    east, north = erfa.tpxes(*(np.radians(angle) for angle in (ra, dec, ra0, dec0)))
    return np.degrees(east), np.degrees(north)


def offset_to_sky(east, north, ra0, dec0):
    """
    Position at a given offset on the sky from a reference position (inverse of sky_to_offset).

    Args:
        east, north: Offset in degrees on the sky, scalar or array
        ra0, dec0: Reference position (degrees)

    Returns:
        ra, dec: Position (degrees), with RA in [0, 360)
    """
    ra, dec = erfa.tpsts(*np.radians([east, north]), *np.radians([ra0, dec0]))
    return np.degrees(ra) % 360.0, np.degrees(dec)


def pixel_offset_to_sky(dx, dy, config):
    """
    Convert an offset from the detector centre in pixels to an offset on the sky.

    Args:
        dx, dy: Offset from the detector centre (pixels)
        config: Configuration dictionary

    Returns:
        east, north: Offset in degrees on the sky
    """
    wcs = config['wcs']
    return wcs['pc1_1'] * dx + wcs['pc1_2'] * dy, wcs['pc2_1'] * dx + wcs['pc2_2'] * dy


class UnreachablePositionError(ValueError):
    """No telescope pointing puts the target at the requested detector position."""


def find_detector_centers(target_ra, target_dec, target_x, target_y, config):
    """
    Find where to point the detector centre to put a target at each of several pixels.

    The detector keeps the same angle to north at the position it points at. North there
    differs from north at the target, increasingly so towards the poles.

    Args:
        target_ra, target_dec: Target position (degrees)
        target_x, target_y: Target pixel positions on detector (0-indexed), scalars or arrays
        config: Configuration dictionary

    Returns:
        ra, dec: Sky positions of the detector centre (degrees), or NaN where no pointing works.
            This only happens for targets within about a detector's width of a pole.
    """
    center_x, center_y = config['detector']['width_pixels'] / 2.0, config['detector']['height_pixels'] / 2.0
    east, north = pixel_offset_to_sky(target_x - center_x, target_y - center_y, config)
    east, north, target_dec_rad = np.radians(east), np.radians(north), np.radians(target_dec)

    # Solve the tangent-plane projection for its centre (the method of ERFA's eraTpors,
    # written out because pyerfa's wrapper of it raises an error)
    sin_term = np.sin(target_dec_rad) * np.sqrt(1 + east ** 2 + north ** 2)
    root_squared = np.cos(target_dec_rad) ** 2 * (1 + north ** 2) - (np.sin(target_dec_rad) * east) ** 2
    root = np.sqrt(np.maximum(root_squared, 0.0))
    cos_center = sin_term * north + root

    ra = target_ra - np.degrees(np.arctan2(east, root))
    dec = np.degrees(np.arctan2(sin_term - north * root, cos_center))
    # There may be no solution, or one that points past the pole, where north is reversed
    reachable = (root_squared >= 0) & (cos_center > 0)
    return np.where(reachable, ra % 360.0, np.nan), np.where(reachable, dec, np.nan)


def find_detector_center(target_ra, target_dec, target_x, target_y, config):
    """
    Find where to point the detector centre to put the target at a given pixel.

    Args: As for find_detector_centers, with a single position

    Returns:
        ra, dec: Sky position of the detector centre (degrees)

    Raises:
        UnreachablePositionError: If no pointing works
    """
    ra, dec = find_detector_centers(target_ra, target_dec, target_x, target_y, config)
    if not np.isfinite(ra):
        raise UnreachablePositionError(f"No pointing puts a target at Dec={target_dec:.4f} "
                                       f"on pixel ({target_x:.0f}, {target_y:.0f})")
    return float(ra), float(dec)


def star_pixels(ra, dec, center_ra, center_dec, config):
    """
    Find where a star falls on the detector for each of several pointings.

    This gives the same result as create_wcs and sky_to_pixel, but is much faster for many pointings.

    Args:
        ra, dec: Position of the star (degrees)
        center_ra, center_dec: Arrays of sky positions of the detector centre (degrees), which can be NaN
        config: Configuration dictionary

    Returns:
        x, y: Arrays of pixel coordinates (0-indexed), NaN where the pointing is
    """
    wcs = config['wcs']
    to_pixels = np.linalg.inv([[wcs['pc1_1'], wcs['pc1_2']], [wcs['pc2_1'], wcs['pc2_2']]])
    reachable = np.isfinite(center_ra)
    east, north = sky_to_offset(ra, dec, np.where(reachable, center_ra, ra), np.where(reachable, center_dec, dec))
    x = config['detector']['width_pixels'] / 2.0 + to_pixels[0, 0] * east + to_pixels[0, 1] * north
    y = config['detector']['height_pixels'] / 2.0 + to_pixels[1, 0] * east + to_pixels[1, 1] * north
    return np.where(reachable, x, np.nan), np.where(reachable, y, np.nan)


def sky_to_pixel(ra, dec, wcs_obj):
    """
    Transform RA/Dec to detector X/Y coordinates.

    Args:
        ra: Right ascension (degrees), scalar or array
        dec: Declination (degrees), scalar or array
        wcs_obj: astropy.wcs.WCS object

    Returns:
        x, y: Pixel coordinates (0-indexed)
    """
    x, y = wcs_obj.world_to_pixel_values(ra, dec)
    return x, y


def pixel_to_sky(x, y, wcs_obj):
    """
    Transform detector X/Y to RA/Dec coordinates.

    Args:
        x: X pixel coordinate (0-indexed), scalar or array
        y: Y pixel coordinate (0-indexed), scalar or array
        wcs_obj: astropy.wcs.WCS object

    Returns:
        ra, dec: Sky coordinates (degrees)
    """
    ra, dec = wcs_obj.pixel_to_world_values(x, y)
    return ra, dec

def create_wcs(target_ra, target_dec, target_x, target_y, config):
    """
    Create WCS object for coordinate transformations.

    Args:
        target_ra: Target RA in degrees
        target_dec: Target Dec in degrees
        target_x: Target X pixel position on detector (0-indexed)
        target_y: Target Y pixel position on detector (0-indexed)
        config: Configuration dictionary. config['wcs'] holds the full pixel-to-sky
                matrix in degrees per pixel, i.e. with any CDELT scaling included.

    Returns:
        astropy.wcs.WCS object, centred on the detector centre

    Raises:
        UnreachablePositionError: See find_detector_center
    """
    center_ra, center_dec = find_detector_center(target_ra, target_dec, target_x, target_y, config)

    wcs = WCS(naxis=2)
    # FITS counts pixels from 1; everywhere else in this code counts from 0
    wcs.wcs.crpix = [config['detector']['width_pixels'] / 2.0 + 1, config['detector']['height_pixels'] / 2.0 + 1]
    wcs.wcs.crval = [center_ra, center_dec]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.pc = [[config['wcs']['pc1_1'], config['wcs']['pc1_2']],
                  [config['wcs']['pc2_1'], config['wcs']['pc2_2']]]
    wcs.wcs.cdelt = [1.0, 1.0]
    wcs.wcs.cunit = ['deg', 'deg']
    return wcs