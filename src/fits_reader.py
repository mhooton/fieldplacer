"""
Read what a FITS image says about the instrument that took it.

Headers differ between observatories, so each setting is looked for under several keywords, and in
more than one unit where the size of the number shows which is meant. Values that are often wrong
or ambiguous are kept, but marked as doubtful so that setup_instrument.py asks about them.
"""
import logging
import re
import warnings
from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

from coordinate_utils import sky_to_offset
from instrument_profile import FIELDS, MATRIX, Draft, describe_matrix

logger = logging.getLogger(__name__)

# The header's own matrix is used if it is accurate to this many pixels across the whole detector.
# If not (because of distortion, or a distant reference pixel), the best-fitting matrix is used.
MATRIX_TOLERANCE_PIXELS = 0.1


@dataclass(frozen=True)
class Keyword:
    """Where to look for a setting in a header."""
    names: tuple
    units: tuple = (1.0,)  # factors to convert to the unit in FIELDS, in order of preference
    doubt: str = None  # why the value should always be checked


KEYWORDS = {
    'telescope.primary_diameter_m': Keyword(
        ('APTDIA', 'TELDIAM', 'TELDIA', 'TELAPER', 'TELDIAME'), (1.0, 1e-3)),
    'telescope.altitude_m': Keyword(
        ('ALT-OBS', 'SITEELEV', 'SITEALT', 'OBSALT', 'OBS-ELEV', 'OBSELEV', 'GEOELEV', 'ESO TEL GEOELEV',
         'ESO TEL1 GEOELEV', 'OBSGEO-H')),
    'camera.read_noise_e': Keyword(
        ('RDNOISE', 'READNOIS', 'READNOISE', 'RON', 'RNOISE', 'ENOISE', 'ESO DET OUT1 RON'),
        doubt='it must be in electrons, for the readout mode you will use. Headers often give it in ADU'),
    'camera.dark_current_e_per_s': Keyword(
        ('DARKCUR', 'DARKCURR', 'DARKCURRENT'),
        doubt='it must be in electrons per second, at the temperature you will use'),
}

FOCAL_LENGTH = Keyword(('FOCALLEN', 'FOCALLENGTH', 'FOCAL', 'TELFOCAL', 'TELFL'), (1e-3, 1.0))  # m
PIXEL_SIZE = Keyword(('XPIXSZ', 'PIXSIZE1', 'PIXSIZE', 'PIXELSZ', 'XPIXELSZ', 'ESO DET CHIP1 PSZX'))  # microns
PIXEL_SCALE = Keyword(('PIXSCALE', 'SECPIX', 'SECPIX1', 'PIXSCAL1', 'PLTSCALE', 'SCALE',
                       'ESO INS PIXSCALE'))  # arcsec/pixel
FILTER = ('FILTER', 'FILTER1', 'FILTNAM', 'FILTNAME', 'FILTNAM1', 'FILTERS', 'INSFILTE', 'ESO INS FILT1 NAME')
# ADU. Not DATAMAX, which is usually the largest value in the image.
SATURATION = ('SATURATE', 'SATLEVEL', 'SATURATI', 'MAXLIN')
AIRMASS = ('AIRMASS', 'SECZ', 'ESO TEL AIRM START')
EXPOSURE = ('EXPTIME', 'EXPOSURE', 'EXP_TIME', 'ITIME', 'ESO DET WIN1 DIT1')
POINTING = (('RA', 'DEC'), ('OBJCTRA', 'OBJCTDEC'), ('TELRA', 'TELDEC'), ('OBJRA', 'OBJDEC'), ('RA_OBJ', 'DEC_OBJ'))

# Filter names used in headers, after removing case, spaces and punctuation. Only filters with the
# same transmission belong here: zs, for example, cuts off at a shorter wavelength than z.
FILTER_NAMES = {
    'izplus': 'I+z', 'iplusz': 'I+z', 'iz': 'I+z', 'zyj': 'zYJ', 'j': 'J',
    **{f'{prefix}{band}{suffix}': band for band in 'griz' for prefix in ('', 'sdss', 'sloan')
       for suffix in ('', 'p', 'prime', 'sdss')},
    'clear': 'clear', 'none': 'clear', 'open': 'clear', 'nofilter': 'clear', 'empty': 'clear',
}

# Start of the note about a filter that is not in FILTER_NAMES
UNKNOWN_FILTER = 'The header gives the filter as'

# Plausible limits for values that are not settings themselves
FOCAL_LIMITS = (0.1, 100)
PIXEL_SIZE_LIMITS = (0.5, 100)


def find_image(path, extension=None):
    """
    Find the image in a FITS file, which may be compressed or have several extensions.

    Args:
        path: Path to FITS file
        extension: Name or number of the extension to use, if there is more than one image

    Returns:
        header: Header of the image, including keywords from the primary header
        data: 2D array, or None if the image cannot be read as one
        label: Description of where the image was
    """
    with fits.open(path) as hdus:
        images = [(i, hdu) for i, hdu in enumerate(hdus)
                  if hdu.is_image and hdu.header.get('ZNAXIS', hdu.header.get('NAXIS', 0)) >= 2 and hdu.shape]
        if not images:
            raise ValueError(f"{path} contains no image")

        if extension is not None:
            wanted = str(extension).upper()
            images = [(i, hdu) for i, hdu in images if wanted in (str(i), hdu.name.upper())]
            if not images:
                raise ValueError(f"{path} has no image extension '{extension}'")
        elif len(images) > 1:
            science = [(i, hdu) for i, hdu in images if hdu.name.upper() == 'SCI'] or \
                      [(i, hdu) for i, hdu in images if i == 0]
            if len(science) != 1:
                names = ', '.join(f"{i} ({hdu.name or 'unnamed'}, {hdu.shape[-1]}x{hdu.shape[-2]})"
                                  for i, hdu in images)
                raise ValueError(f"{path} contains several images. Choose one with --extension: {names}")
            images = science

        index, hdu = images[0]
        header = hdu.header.copy()
        # Observatories often put keywords that apply to every extension in the primary header
        if index > 0:
            primary = hdus[0].header.copy(strip=True)
            primary.extend(header, update=True)
            header = primary
        # A compressed image's shape may not be in its header
        header['NAXIS'] = len(hdu.shape)
        header['NAXIS1'], header['NAXIS2'] = hdu.shape[-1], hdu.shape[-2]
        data = np.array(hdu.data, dtype=float)
    while data.ndim > 2:  # A cube: use the first image
        data = data[0]
    return header, data, f"extension {index}" if index else 'primary image'


def read_number(header, names, units=(1.0,), limits=(None, None), zero_is_blank=True):
    """
    Look for a number under several keywords.

    Args:
        header: FITS header
        names: Keywords to try, in order
        units: Factors to try converting the value by. The first to give a value within limits is used.
        limits: Smallest and largest plausible values, or None
        zero_is_blank: Whether zero means that the value was not recorded

    Returns:
        value, keyword: Converted value and where it was found, or (None, None)
    """
    low, high = limits
    for name in names:
        value = header.get(name)
        if value is None or isinstance(value, (bool, fits.card.Undefined)):
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value) or (zero_is_blank and value == 0):
            continue
        for unit in units:
            converted = value * unit
            if (low is None or converted >= low) and (high is None or converted <= high):
                return float(converted), name
    return None, None


def read_gain(header):
    """
    Look for the gain, in electrons per ADU.

    Returns:
        value, keyword, doubt: doubt is a reason to check it, or None
    """
    # These are defined as electrons per ADU
    value, name = read_number(header, ('EGAIN', 'ESO DET OUT1 CONAD'), limits=(1e-3, 1000))
    if value is not None:
        return value, name, None
    value, name = read_number(header, ('GAIN', 'CCDGAIN', 'CCDSENS'), limits=(1e-3, 1000))
    if value is not None:
        return value, name, 'GAIN can also mean ADU per electron, or a camera setting'
    return None, None, None


def read_filter(header):
    """
    Look for the filter.

    Returns:
        name: Name in the header, or None
        curve: Name of the matching curve supplied with goibniu, or None
        keyword: Where it was found, or None
    """
    for keyword in FILTER:
        name = header.get(keyword)
        if isinstance(name, str) and name.strip():
            simplified = re.sub(r"[\s_'’.\-]", '', name.lower()).replace('+', '')
            return name.strip(), FILTER_NAMES.get(simplified), keyword
    return None, None, None


def read_pointing(header):
    """
    Look for the position that the image was pointed at.

    Returns:
        (ra, dec) in degrees, or None
    """
    for ra_name, dec_name in POINTING:
        ra, dec = header.get(ra_name), header.get(dec_name)
        if ra is None or dec is None or isinstance(ra, bool) or isinstance(dec, bool):
            continue
        try:
            try:
                ra_deg = float(ra)  # degrees
            except ValueError:
                ra_deg = Angle(str(ra).strip(), unit=u.hourangle).deg
            try:
                dec_deg = float(dec)
            except ValueError:
                dec_deg = Angle(str(dec).strip(), unit=u.deg).deg
        except (ValueError, TypeError, u.UnitsError):
            continue
        if 0 <= ra_deg <= 360 and -90 <= dec_deg <= 90 and (ra_deg, dec_deg) != (0, 0):
            return ra_deg, dec_deg
    return None


def read_wcs(header):
    """
    Read a header's plate solution, if it has one that makes sense.

    Returns:
        astropy WCS, or None if the image is not plate-solved
    """
    if not any(key in header for key in ('CD1_1', 'PC1_1', 'PC001001', 'CDELT1')):
        return None  # WCS would otherwise assume one degree per pixel
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        try:
            wcs = WCS(header, naxis=2)
            if not wcs.has_celestial:
                return None
            scale = describe_matrix(wcs.pixel_scale_matrix)[0]
        except Exception as error:  # astropy raises many kinds of error for malformed headers
            logger.debug(f"Could not read plate solution: {error}")
            return None
    limits = FIELDS['detector.pixel_scale_arcsec']
    # A placeholder solution usually has a scale of one degree per pixel
    return wcs if limits.low <= scale <= limits.high else None


def has_ra_dec_axes(wcs):
    """Whether a plate solution's axes are RA then Dec, as nearly all are."""
    return wcs.wcs.lng == 0 and wcs.wcs.lat == 1 and wcs.wcs.lngtyp.strip() == 'RA'


def matrix_from_wcs(wcs, width, height):
    """
    Find the pixel-to-sky matrix that best describes a plate solution across the detector.

    goibniu treats the detector as a flat grid centred on the point it is aimed at, so distortion
    cannot be included exactly. The error reported here shows whether that matters.

    Args:
        wcs: astropy WCS, with or without distortion terms
        width, height: Detector size (pixels)

    Returns:
        matrix: 2x2 array in degrees per pixel. Columns are +x and +y, rows are east and north.
        error: Largest error in position anywhere on the detector (pixels)
    """
    def to_sky(x, y):
        # Also right if the axes are not RA then Dec, or not in ICRS
        sky = wcs.pixel_to_world(x, y).icrs
        return sky.ra.deg, sky.dec.deg

    centre = width / 2.0, height / 2.0
    x, y = (grid.ravel() for grid in np.meshgrid(np.linspace(0, width - 1, 9), np.linspace(0, height - 1, 9)))
    offsets = np.array([x - centre[0], y - centre[1]])
    ra0, dec0 = to_sky(*centre)
    sky = np.array(sky_to_offset(*to_sky(x, y), float(ra0), float(dec0)))

    def error(matrix):
        missed = np.linalg.solve(matrix, sky - matrix @ offsets)
        return float(np.hypot(*missed).max())

    matrix = wcs.pixel_scale_matrix
    if error(matrix) > MATRIX_TOLERANCE_PIXELS:
        matrix = np.linalg.lstsq(offsets.T, sky.T, rcond=None)[0].T
    return matrix, error(matrix)


def read_pixel_scale(header):
    """
    Work out the pixel scale without a plate solution.

    Returns:
        scale, source: arcsec per pixel and where it came from, or (None, None)
    """
    limits = FIELDS['detector.pixel_scale_arcsec']
    focal, focal_name = read_number(header, FOCAL_LENGTH.names, FOCAL_LENGTH.units, FOCAL_LIMITS)
    size, size_name = read_number(header, PIXEL_SIZE.names, PIXEL_SIZE.units, PIXEL_SIZE_LIMITS)
    if focal and size:
        return float(np.degrees(np.arctan(size * 1e-6 / focal)) * 3600.0), f'{size_name} and {focal_name}'
    value, name = read_number(header, PIXEL_SCALE.names, limits=(limits.low, limits.high))
    return value, name


def set_matrix(draft, wcs, source):
    """Put the orientation and scale from a plate solution into a draft."""
    width, height = draft.values['detector.width_pixels'], draft.values['detector.height_pixels']
    matrix, error = matrix_from_wcs(wcs, width, height)
    draft.set(MATRIX, matrix, source)
    aperture = draft.values.get('aperture.radius_pixels', 5)
    if error > aperture / 2:
        draft.notes.append(
            f"This image has distortion that goibniu ignores. Near the edges, stars will be up to "
            f"{error:.1f} pixels from where it expects. Use a larger aperture or margin to allow for this.")


def read_header(header):
    """
    Find every setting that a header gives.

    Args:
        header: FITS header, as returned by find_image

    Returns:
        Draft
    """
    draft = Draft()
    width, height = int(header['NAXIS1']), int(header['NAXIS2'])
    draft.set('detector.width_pixels', width, 'header (image size)')
    draft.set('detector.height_pixels', height, 'header (image size)')

    for name, keyword in KEYWORDS.items():
        spec = FIELDS[name]
        value, found = read_number(header, keyword.names, keyword.units, (spec.low, spec.high))
        if value is not None:
            raw = float(header[found])
            possible = [raw * unit for unit in keyword.units if spec.low <= raw * unit <= spec.high]
            doubt = keyword.doubt if len(possible) == 1 else f"{found} = {raw:g} could be in metres or millimetres"
            draft.set(name, value, f'header {found}', doubt)

    # Orientation and scale
    scale, scale_source = read_pixel_scale(header)
    wcs = read_wcs(header)
    if wcs is not None:
        set_matrix(draft, wcs, 'header plate solution')
        solved = describe_matrix(draft.values[MATRIX])[0]
        if scale and abs(scale / solved - 1) > 0.05:
            draft.doubts[MATRIX] = (f'the plate solution gives {solved:.4g} arcsec/pixel, but {scale_source} '
                                    f'give {scale:.4g}')
    elif scale:
        draft.set('detector.pixel_scale_arcsec', round(scale, 5), f'header {scale_source}',
                  'it was worked out without a plate solution')

    # Central obstruction, if the collecting area was recorded and is smaller than the whole mirror
    diameter = draft.values.get('telescope.primary_diameter_m')
    area, area_name = read_number(header, ('APTAREA',), (1e-6, 1.0), (1e-4, 2000))
    if diameter and area:
        obstruction = diameter ** 2 - 4 * area / np.pi
        if obstruction > (0.05 * diameter) ** 2:
            draft.set('telescope.secondary_diameter_m', round(float(np.sqrt(obstruction)), 4), f'header {area_name}')

    # Saturation level, which headers give in ADU
    gain, gain_name, gain_doubt = read_gain(header)
    well, well_name = read_number(header, ('FULLWELL',), limits=(100, 1e8))
    if well:
        draft.set('camera.well_depth_e', well, f'header {well_name}',
                  'pixels may reach the largest ADU value before they are full')
    elif gain:
        saturation, saturation_name = read_number(header, SATURATION, limits=(100, 1e7))
        if saturation:
            draft.set('camera.well_depth_e', saturation * gain, f'header {saturation_name} x {gain_name}', gain_doubt)

    filter_name, curve, filter_keyword = read_filter(header)
    if curve:
        doubt = None if filter_name == curve else f"the header calls it '{filter_name}'"
        draft.set('throughput.filter', curve, f'header {filter_keyword}', doubt)
    elif filter_name:
        draft.notes.append(f"{UNKNOWN_FILTER} '{filter_name}', which is not one supplied with "
                           f"goibniu. Give a CSV file of its transmission to predict the precision.")

    _add_notes(draft, header, width, height)
    return draft


def _add_notes(draft, header, width, height):
    """Note things in a header that affect whether the image is a good guide to future ones."""
    binning = [read_number(header, names)[0] or 1 for names in (('XBINNING', 'CCDXBIN'), ('YBINNING', 'CCDYBIN'))]
    if max(binning) > 1:
        draft.notes.append(f"This image is binned {binning[0]:.0f}x{binning[1]:.0f}, so the profile is only for "
                           f"observations with the same binning.")

    for keyword in ('DATASEC', 'TRIMSEC'):
        section = re.fullmatch(r'\s*\[(\d+):(\d+),(\d+):(\d+)\]\s*', str(header.get(keyword, '')))
        if section:
            x1, x2, y1, y2 = map(int, section.groups())
            size = abs(x2 - x1) + 1, abs(y2 - y1) + 1
            if size[0] < width or size[1] < height:
                draft.notes.append(f"{keyword} says that only {size[0]}x{size[1]} of the {width}x{height} pixels see "
                                   f"the sky. Use a trimmed image, or goibniu may place stars on the overscan.")
                break
    if header.get('NAXIS', 2) > 2:
        draft.notes.append('This file holds a stack of images. Only the first was used.')
