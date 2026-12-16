"""
Measure things from an image that its header does not give: the plate solution, the width of
stars, and the throughput of the instrument.
"""
import logging
import warnings
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from astropy.utils.exceptions import AstropyWarning
from astropy.wcs.utils import fit_wcs_from_points

from coordinate_utils import get_current_julian_year
from gaia_queries import get_bright_stars
from instrument_profile import describe_matrix

logger = logging.getLogger(__name__)

# Numbers of the brightest detections and catalogue stars to try matching, in turn
MATCH_ATTEMPTS = ((10, 12), (12, 15), (15, 18), (8, 10), (15, 25), (20, 25), (20, 35), (25, 30))

# How close a star must be to its predicted position to count as matched (pixels)
MATCH_PIXELS = 3.0

# Fewest matched stars for a plate solution to be trusted
MIN_MATCHES = 6


class PlateSolvingError(Exception):
    """The image could not be plate-solved."""


@dataclass
class Solution:
    """A plate solution found by solve."""
    wcs: object  # astropy WCS
    n_matched: int
    n_detected: int
    rms_pixels: float


def _import_photutils():
    try:
        import photutils.aperture
        import photutils.detection
        import photutils.profiles
    except ImportError as error:
        raise ImportError("Measuring an image needs photutils and twirl. "
                          "Create the environment in environment.yml.") from error
    return photutils


def subtract_background(data):
    """
    Remove the background from an image, including gradients and column or row patterns.

    Returns:
        image: 2D array with bad values set to zero
        noise: Typical pixel noise
    """
    image = np.array(data, dtype=float)
    bad = ~np.isfinite(image)
    image[bad] = np.median(image[~bad]) if (~bad).any() else 0.0
    image -= np.median(image, axis=0, keepdims=True)
    image -= np.median(image, axis=1, keepdims=True)
    image[bad] = 0.0
    return image, sigma_clipped_stats(image, sigma=3)[2]


def detect_stars(data, fwhm_pixels=4.0, threshold=6.0):
    """
    Find stars in an image.

    Args:
        data: 2D array
        fwhm_pixels: Approximate width of stars
        threshold: Detection threshold, in units of the pixel noise

    Returns:
        Array of x, y positions (0-indexed), brightest first
    """
    from scipy.ndimage import median_filter
    detection = _import_photutils().detection
    image, noise = subtract_background(data)
    if noise == 0:
        return np.empty((0, 2))
    # Hot pixels are much sharper than stars, so replace any that stand far above their neighbours
    smooth = median_filter(image, size=3)
    spikes = image - smooth > np.maximum(5 * noise, 2 * np.abs(smooth))
    image = np.where(spikes, smooth, image)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AstropyWarning)
        stars = detection.DAOStarFinder(threshold * noise, fwhm_pixels, exclude_border=True)(image)
    if stars is None:
        return np.empty((0, 2))
    stars.sort('flux', reverse=True)
    return np.column_stack([stars['xcentroid'], stars['ycentroid']])


def match_stars(wcs, detected, sky, radius=MATCH_PIXELS):
    """
    Match detected stars to catalogue stars.

    Returns:
        detected_indices, sky_indices, distances: Distances in pixels. Each star is used at most once.
    """
    from scipy.spatial import cKDTree
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        predicted = np.column_stack(wcs.all_world2pix(sky[:, 0], sky[:, 1], 0, quiet=True))
    predicted = np.where(np.isfinite(predicted), predicted, -1e9)
    distance, nearest = cKDTree(detected).query(predicted, distance_upper_bound=radius)
    pairs = sorted((d, j, i) for i, (d, j) in enumerate(zip(distance, nearest)) if np.isfinite(d))
    used, matched = set(), []
    for d, j, i in pairs:
        if j not in used:
            used.add(j)
            matched.append((j, i, d))
    detected_indices, sky_indices, distances = zip(*matched) if matched else ((), (), ())
    return np.array(detected_indices, int), np.array(sky_indices, int), np.array(distances, float)


def _chance_matches(n_detected, n_sky_in_image, area):
    """Expected number of matches if the plate solution were wrong."""
    return n_sky_in_image * n_detected * np.pi * MATCH_PIXELS ** 2 / area


def solve(data, pointing, scale_arcsec, band='RP', epoch=None, use_local_db=False, sky=None):
    """
    Plate-solve an image, given roughly where it points and its pixel scale.

    Args:
        data: 2D array
        pointing: (ra, dec) near the centre of the image (degrees)
        scale_arcsec: Approximate pixel scale (arcsec/pixel)
        band: Catalogue band closest to the filter used
        epoch: When the image was taken (Julian year). Default: now.
        use_local_db: Use the local Gaia database rather than the archive
        sky: Table of stars with ra and dec columns, brightest first, instead of querying Gaia

    Returns:
        Solution

    Raises:
        PlateSolvingError: If no solution is found that passes the checks
    """
    try:
        import twirl
    except ImportError as error:
        raise ImportError("Plate solving needs twirl. Create the environment in environment.yml.") from error

    height, width = data.shape
    # Try widths suited to ordinary seeing, undersampled and defocused images
    fwhm = float(np.clip(1.5 / scale_arcsec, 2.0, 8.0))
    detected = detect_stars(data, fwhm)
    if len(detected) < MIN_MATCHES:
        raise PlateSolvingError(f"Only {len(detected)} stars were found in the image, and at least {MIN_MATCHES} "
                                f"are needed. Use a dark-subtracted image, or a longer exposure")

    if sky is None:
        # Allow for the pointing being off by up to a quarter of the image
        half_size = 0.75 * max(width, height) * scale_arcsec / 3600.0
        sky = get_bright_stars(*pointing, half_size, half_size, band, brightest=max(300, 2 * len(detected)),
                               epoch=epoch or get_current_julian_year(), use_local_db=use_local_db)
    if len(sky) < MIN_MATCHES:
        raise PlateSolvingError(f"Only {len(sky)} catalogue stars are near the position given")
    sky = np.column_stack([np.asarray(sky['ra'], dtype=float), np.asarray(sky['dec'], dtype=float)])

    best = None
    for n_detected, n_sky in MATCH_ATTEMPTS:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                wcs = twirl.compute_wcs(detected[:n_detected], sky[:n_sky], tolerance=8)
            except Exception as error:  # twirl raises various errors when it finds no match
                logger.debug(f"Attempt with {n_detected} detections and {n_sky} stars failed: {error}")
                continue
        solution = wcs is not None and _refine(wcs, detected, sky, scale_arcsec, width, height)
        if solution and (best is None or solution.n_matched > best.n_matched):
            best = solution
            if best.n_matched >= 0.7 * min(len(detected), len(sky)):
                break
    if best is None:
        raise PlateSolvingError(f"None of the {len(detected)} stars found in the image could be matched reliably to "
                                f"the catalogue. Check the position and pixel scale, and use a dark-subtracted image")
    return best


def _refine(wcs, detected, sky, scale_arcsec, width, height):
    """
    Improve a trial plate solution using every star, and check that it is real.

    Returns:
        Solution, or None if it fails the checks
    """
    for radius in (4 * MATCH_PIXELS, 2 * MATCH_PIXELS, MATCH_PIXELS, MATCH_PIXELS):
        i, j, distances = match_stars(wcs, detected, sky, radius)
        if len(i) < MIN_MATCHES:
            return None
        try:
            wcs = fit_wcs_from_points(detected[i].T, SkyCoord(sky[j], unit='deg'), projection='TAN')
        except Exception as error:  # the fit raises various errors if the stars do not constrain it
            logger.debug(f"Could not refine plate solution: {error}")
            return None

    i, j, distances = match_stars(wcs, detected, sky)
    if abs(describe_matrix(wcs.pixel_scale_matrix)[0] / scale_arcsec - 1) > 0.15:
        return None
    x, y = wcs.all_world2pix(sky[:, 0], sky[:, 1], 0, quiet=True)
    n_in_image = np.sum((x > 0) & (x < width) & (y > 0) & (y < height))
    if len(i) < max(MIN_MATCHES, 5 * _chance_matches(len(detected), n_in_image, width * height)):
        return None
    return Solution(wcs, len(i), len(detected), float(np.sqrt(np.mean(distances ** 2))))


def image_epoch(header):
    """Get when an image was taken, as a Julian year. Returns the current epoch if it is not recorded."""
    for keyword, time_format in (('DATE-OBS', None), ('MJD-OBS', 'mjd'), ('JD-OBS', 'jd'), ('JD', 'jd')):
        value = header.get(keyword)
        if value in (None, ''):
            continue
        try:
            epoch = Time(value, format=time_format).jyear
        except (ValueError, TypeError):
            continue
        if 1980 < epoch < 2100:
            return float(epoch)
    return get_current_julian_year()


def measure_fwhm(data, positions=None, saturation=None, fwhm_guess=4.0):
    """
    Measure the typical width of stars in an image.

    Args:
        data: 2D array
        positions: Array of x, y positions, brightest first. Default: detect them.
        saturation: Leave out stars with any pixel above this value
        fwhm_guess: Approximate width of stars (pixels), for detecting them

    Returns:
        fwhm, n: Median FWHM in pixels and number of stars measured, or (None, n) if there are too few
    """
    profiles = _import_photutils().profiles
    if positions is None:
        positions = detect_stars(data, fwhm_guess)
    image, noise = subtract_background(data)
    height, width = image.shape
    widths = []
    for x, y in positions[:200]:
        size = 15
        if not (size < x < width - size and size < y < height - size):
            continue
        nearby = np.hypot(positions[:, 0] - x, positions[:, 1] - y)
        if np.sum(nearby < size) > 1:  # blended
            continue
        row, column = int(round(y)), int(round(x))
        stamp = image[row - size:row + size + 1, column - size:column + size + 1]
        raw = np.asarray(data)[row - size:row + size + 1, column - size:column + size + 1]
        if stamp.max() < 20 * noise or (saturation and np.nanmax(raw) > saturation):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                fwhm = profiles.RadialProfile(stamp, (size + x - column, size + y - row),
                                              np.arange(0, size + 1)).gaussian_fwhm
            except Exception as error:  # the fit raises various errors for things that are not stars
                logger.debug(f"Could not measure star at ({x:.0f}, {y:.0f}): {error}")
                continue
        if np.isfinite(fwhm) and 0.8 < fwhm < 2 * size:
            widths.append(fwhm)
        if len(widths) == 30:
            break
    return (float(np.median(widths)) if len(widths) >= 3 else None), len(widths)


def measure_count_rates(data, positions, fwhm, gain, exposure_time, saturation=None):
    """
    Measure the electrons per second detected from stars at given positions.

    Args:
        data: 2D array (ADU)
        positions: Array of x, y positions (0-indexed)
        fwhm: Width of stars (pixels)
        gain: Electrons per ADU
        exposure_time: Exposure time (s)
        saturation: Pixel value (ADU) above which stars are saturated

    Returns:
        Array of electrons per second. NaN for stars that cannot be measured well.
    """
    apertures = _import_photutils().aperture
    image = np.asarray(data, dtype=float)
    height, width = image.shape
    radius = max(2.5 * fwhm, 3.0)
    inner, outer = radius + 3, radius + 12

    rates = np.full(len(positions), np.nan)
    for k, (x, y) in enumerate(positions):
        if not (outer < x < width - outer and outer < y < height - outer):
            continue
        separations = np.hypot(positions[:, 0] - x, positions[:, 1] - y)
        if np.sum(separations < 1.5 * radius) > 1:  # blended
            continue
        aperture = apertures.CircularAperture((x, y), radius).to_mask(method='exact')
        annulus = apertures.CircularAnnulus((x, y), inner, outer).to_mask(method='center')
        _, background, scatter = sigma_clipped_stats(annulus.get_values(image), sigma=3)
        pixels = aperture.get_values(image)
        if not np.isfinite(pixels).all() or (saturation and pixels.max() > saturation):
            continue
        flux = np.nansum(aperture.multiply(image - background))
        if flux > 20 * scatter * np.sqrt(aperture.data.sum()):
            rates[k] = flux * gain / exposure_time
    return rates


def measure_throughput(data, wcs, noise_model, gain, exposure_time, epoch, fwhm, use_local_db=False,
                       saturation=None, stars=None):
    """
    Compare the brightness of stars in an image with what mphot predicts.

    Args:
        data: 2D array (ADU), with the dark and bias removed or uniform
        wcs: Plate solution
        noise_model: noise_model.MphotNoise for the instrument
        gain: Electrons per ADU
        exposure_time: Exposure time (s)
        epoch: When the image was taken (Julian year)
        fwhm: Width of stars (pixels)
        use_local_db: Use the local Gaia database rather than the archive
        saturation: Pixel value (ADU) above which stars are saturated
        stars: Table of stars with ra, dec, mag and teff_val, instead of querying Gaia

    Returns:
        ratio: Median of measured divided by predicted brightness, or None if there are too few stars
        scatter: Scatter of the ratio between stars (fraction)
        n: Number of stars used
    """
    height, width = data.shape
    if stars is None:
        centre = wcs.all_pix2world(width / 2, height / 2, 0)
        half_size = 0.75 * max(width, height) * describe_matrix(wcs.pixel_scale_matrix)[0] / 3600.0
        stars = get_bright_stars(float(centre[0]), float(centre[1]), half_size, half_size, noise_model.band, 300,
                                 epoch, use_local_db)
    sky = np.column_stack([np.asarray(stars['ra'], dtype=float), np.asarray(stars['dec'], dtype=float)])
    detected = detect_stars(data, max(fwhm, 2.0))
    if not len(detected) or not len(sky):
        return None, None, 0
    i, j, _ = match_stars(wcs, detected, sky, radius=max(MATCH_PIXELS, fwhm))
    if not len(i):
        return None, None, 0
    teffs = np.ma.filled(np.ma.asarray(stars['teff_val'], dtype=float), np.nan)[j]
    # Stars with no temperature have uncertain colours, so are not used
    measured = measure_count_rates(data, detected, fwhm, gain, exposure_time, saturation)[i]
    use = np.isfinite(measured) & np.isfinite(teffs) & (teffs > 0)
    if use.sum() < 3:
        return None, None, int(use.sum())
    predicted = noise_model.rates(np.asarray(stars['mag'], dtype=float)[j][use], teffs[use])
    log_ratio = np.log(measured[use] / predicted)
    middle = np.median(log_ratio)
    return float(np.exp(middle)), float(1.4826 * np.median(np.abs(log_ratio - middle))), int(use.sum())
