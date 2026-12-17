"""
Read what a FITS image says about the instrument that took it.

Headers differ between observatories, so each setting is looked for under several keywords, and in
more than one unit where the size of the number shows which is meant. Values that are often wrong
or ambiguous are kept, but marked as doubtful so that the setup program asks about them.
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

from .coordinate_utils import sky_to_offset
from .instrument_profile import FIELDS, MATRIX, Draft, describe_matrix
from .observatories import diameter_from_name, identify_telescope, site_altitude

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


# HEIGHT is used by Las Cumbres
KEYWORDS = {
    'telescope.primary_diameter_m': Keyword(
        ('APTDIA', 'TELDIAM', 'TELDIA', 'TELAPER', 'TELDIAME'), (1.0, 1e-3)),
    'telescope.altitude_m': Keyword(
        ('ALT-OBS', 'SITEELEV', 'SITEALT', 'OBSALT', 'OBS-ELEV', 'OBSELEV', 'GEOELEV', 'ESO TEL GEOELEV',
         'ESO TEL1 GEOELEV', 'OBSGEO-H', 'HEIGHT')),
}
READ_NOISE = ('RDNOISE', 'READNOIS', 'READNOISE', 'RON', 'RNOISE', 'ENOISE')
DARK_CURRENT = ('DARKCUR', 'DARKCURR', 'DARKCURRENT')

# Cameras read out through several amplifiers can give a value for each. {} is the amplifier.
AMPLIFIERS = ('A', 'B', 'C', 'D', '1', '2', '3', '4')

FOCAL_LENGTH = Keyword(('FOCALLEN', 'FOCALLENGTH', 'FOCAL', 'TELFOCAL', 'TELFL'), (1e-3, 1.0))  # m
# microns. These are after any binning, as XPIXSZ is defined to be by most camera software...
PIXEL_SIZE = Keyword(('XPIXSZ', 'PIXELSZ', 'XPIXELSZ'))
# ...and these are before it. CCDXPIXE is in metres.
UNBINNED_PIXEL_SIZE = Keyword(('PIXSIZE1', 'PIXSIZE', 'CCDXPIXE', 'ESO DET CHIP1 PSZX', 'ESO DET CHIP PSZX'), (1.0, 1e6))
PIXEL_SCALE = Keyword(('PIXSCALE', 'SECPIX', 'SECPIX1', 'PIXSCAL1', 'PLTSCALE', 'SCALE',
                       'ESO INS PIXSCALE'))  # arcsec/pixel
BINNING = (('XBINNING', 'CCDXBIN', 'CCDBIN1', 'BIN-FCT1', 'ESO DET WIN1 BINX'),
           ('YBINNING', 'CCDYBIN', 'CCDBIN2', 'BIN-FCT2', 'ESO DET WIN1 BINY'))
# An instrument can have several filter wheels. All but one are normally set to an empty position.
FILTER = ('FILTER', 'FILTNAM', 'FILTNAME', 'FILTERS', 'INSFILTE', *(f'FILTER{n}' for n in range(1, 5)),
          *(f'FILTER0{n}' for n in range(1, 5)), *(f'FILTNAM{n}' for n in range(1, 5)),
          *(f'ESO INS FILT{n} NAME' for n in range(1, 5)))
# ADU. Not DATAMAX, which is usually the largest value in the image.
SATURATION = ('SATURATE', 'SATLEVEL', 'SATURATI', 'MAXLIN', 'ESO DET SATLEVEL')
AIRMASS = ('AIRMASS', 'SECZ', 'ESO TEL AIRM START')
EXPOSURE = ('EXPTIME', 'EXPOSURE', 'EXP_TIME', 'ITIME', 'ESO DET WIN1 DIT1', 'ESO DET DIT')
POINTING = (('RA', 'DEC'), ('OBJCTRA', 'OBJCTDEC'), ('TELRA', 'TELDEC'), ('OBJRA', 'OBJDEC'), ('RA_OBJ', 'DEC_OBJ'))

# Filter names used in headers, after removing spaces and punctuation. Only filters with the same
# transmission belong here: zs, for example, cuts off at a shorter wavelength than z. Capital letters
# matter, as R and I are not the same filters as r and i.
FILTER_NAMES = {
    'I+z': 'I+z', 'Iz': 'I+z', 'IPLUSz': 'I+z', 'zYJ': 'zYJ', 'J': 'J',
    **{f'{prefix}{band}{suffix}': band for band in 'griz' for prefix in ('', 'SDSS', 'sdss', 'Sloan', 'sloan', 'SLOAN')
       for suffix in ('', 'p', 'prime', 'sdss', 'SDSS')},
}
NO_FILTER = {'clear', 'none', 'open', 'nofilter', 'empty', 'air', 'free', 'blank', 'c'}

# Standard filters that cameras each have their own version of. These curves are downloaded when needed.
STANDARD_FILTERS = {
    **{f'{band}{suffix}': f'Generic/Bessell.{band}' for band in 'BVRI'
       for suffix in ('', 'bess', 'BESS', 'bessel', 'Bessel', 'bessell', 'Bessell', 'john', 'Johnson', 'SPECIAL')},
    **{f'{prefix}{band}': f'Generic/Bessell.{band}' for band in 'BVRI'
       for prefix in ('Johnson', 'Bessel', 'Bessell', 'bessell', 'bessel')},
    **{name: f'Generic/Cousins.{band}' for band in 'RI' for name in (f'{band}c', f'{band}C', f'Cousins{band}')},
}

# Start of the note about a filter that is not in FILTER_NAMES
UNKNOWN_FILTER = 'The header gives the filter as'

# Plausible limits for values that are not settings themselves
FOCAL_LIMITS = (0.1, 200)
PIXEL_SIZE_LIMITS = (0.5, 200)

# Software for which GAIN is the camera's gain setting, such as 100, and not electrons per ADU
GAIN_SETTING_SOFTWARE = re.compile(r'n\.?i\.?n\.?a|sharpcap|asi ?air|asistudio|kstars|ekos|indi|voyager|'
                                   r'sequence generator|apt|astro photography tool|firecapture', re.IGNORECASE)
LARGEST_GAIN = 30  # electrons per ADU. Anything larger is taken to be a setting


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


def comment_of(header, keyword):
    """Get the comment of a keyword, which often gives its unit."""
    return str(header.comments[keyword]).lower() if keyword in header else ''


def says_electrons(comment):
    """Whether a comment says that a value is in electrons."""
    return bool(re.search(r'\be(-|lectrons?\b|/|lec\b)|\[e\]|\bin e\b', comment))


def read_amplifiers(header, names, combine, **options):
    """
    Read a value given once, or separately for each of a camera's amplifiers.

    Args:
        header: FITS header
        names: Keywords to try before looking for amplifiers
        combine: Function to combine the values of the amplifiers, such as np.mean
        options: For read_number

    Returns:
        value, keyword: as for read_number. keyword is the first of those used.
    """
    value, name = read_number(header, names, **options)
    if value is not None:
        return value, name
    stems = [name for name in names if not name.startswith('ESO')]
    for stem in stems:
        # Keywords have at most 8 characters, so SATURATE becomes SATURATA. T_GAIN1 is used by Subaru.
        for pattern in {f'{stem}{{}}', f'{stem[:7]}{{}}', f'T_{stem}{{}}'}:
            found = [read_number(header, (pattern.format(amplifier),), **options) for amplifier in AMPLIFIERS]
            found = [(value, name) for value, name in found if value is not None and name not in names]
            if found:
                return float(combine([value for value, _ in found])), found[0][1]
    return None, None


def read_gain(header):
    """
    Look for the gain, in electrons per ADU.

    Returns:
        value, keyword, doubt: doubt is a reason to check it, or None
    """
    limits = (1e-3, 1000)
    # These are defined as electrons per ADU
    eso = tuple(f'ESO DET OUT{n} CONAD' for n in range(1, 5))
    value, name = read_number(header, ('EGAIN', *eso), limits=limits)
    if value is not None:
        return value, name, None

    value, name = read_amplifiers(header, ('GAIN', 'CCDGAIN', 'CCDSENS', 'ESO DET CHIP GAIN'), np.mean, limits=limits)
    if value is None:
        return None, None, None
    comment = comment_of(header, name)
    if re.search(r'(adu|dn|counts?)\s*(/|per)\s*\(?e', comment):
        return 1 / value, name, None
    if re.search(r'e(-|lectrons?|lec)?\s*\)?\s*(/|per)\s*(adu|dn|count)', comment):
        # ESO's infrared cameras give 1 here, whatever the real gain is
        return value, name, 'it may be a placeholder' if name == 'ESO DET CHIP GAIN' else None
    software = ' '.join(str(header.get(key, '')) for key in ('SWCREATE', 'CREATOR', 'PROGRAM', 'SOFTWARE'))
    if value > LARGEST_GAIN or (GAIN_SETTING_SOFTWARE.search(software) and name == 'GAIN'):
        return None, None, None
    return value, name, 'GAIN can also mean ADU per electron, or a camera setting'


def read_noise(header):
    """
    Look for the read noise, in electrons.

    Returns:
        value, keyword, doubt: doubt is a reason to check it, or None
    """
    spec = FIELDS['camera.read_noise_e']
    eso = tuple(f'ESO DET OUT{n} RON' for n in range(1, 5))
    value, name = read_amplifiers(header, (*READ_NOISE, *eso, 'ESO DET CHIP RON'), np.mean, limits=(spec.low, spec.high))
    if value is None:
        return None, None, None
    comment = comment_of(header, name)
    if says_electrons(comment) or name in eso:
        return value, name, None
    gain, gain_name, _ = read_gain(header)
    if re.search(r'\b(adu|dn|counts?)\b', comment) and gain:
        return value * gain, f'{name} x {gain_name}', f'the header gives {value:g} ADU and a gain of {gain:g}'
    return value, name, 'it must be in electrons, for the readout mode you will use. Headers often give it in ADU'


def read_dark_current(header):
    """
    Look for the dark current, in electrons per second.

    Returns:
        value, keyword, doubt: doubt is always given, as the dark current depends on temperature
    """
    spec = FIELDS['camera.dark_current_e_per_s']
    value, name = read_number(header, DARK_CURRENT, limits=(spec.low, spec.high))
    if value is None:
        return None, None, None
    doubt = 'it must be in electrons per second, at the temperature you will use'
    for unit, seconds in ((r'h(ou)?rs?', 3600.0), (r'min(ute)?s?', 60.0)):
        if re.search(rf'(/|per)\s*(pix(el)?\s*(/|per)\s*)?{unit}\b', comment_of(header, name)):
            return value / seconds, name, f"the header gives {value:g} per {'hour' if seconds > 60 else 'minute'}. {doubt}"
    return value, name, doubt


def read_binning(header):
    """Look for the binning. Returns the factors in x and y, which are 1 if the header does not say."""
    together = re.fullmatch(r'\s*(\d+)[\s,x]+(\d+)\s*', str(header.get('CCDSUM', '')))
    if together:
        return tuple(int(factor) for factor in together.groups())
    return tuple(int(read_number(header, names, limits=(1, 64))[0] or 1) for names in BINNING)


def read_filter(header):
    """
    Look for the filter.

    Returns:
        name: Name in the header, or None
        curve: Name of the matching curve, or None. It is supplied with fieldplacer, or can be downloaded.
        keyword: Where it was found, or None
        doubt: Why the curve might not be right, or None
    """
    telescope = identify_telescope(header)
    unfiltered = None
    for keyword in FILTER:
        name = header.get(keyword)
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if telescope and telescope.filters and name in telescope.filters:
            return name, telescope.filters[name], keyword, None
        simplified = re.sub(r"[\s_'’.\-]", '', name)
        if simplified.lower() in NO_FILTER or re.fullmatch(r'open[\d]*', simplified.lower()):
            unfiltered = unfiltered or (name, 'clear', keyword, None)
            continue
        if simplified in FILTER_NAMES:
            curve = FILTER_NAMES[simplified]
            return name, curve, keyword, None if name == curve else f"the header calls it '{name}'"
        # Names with the maker's code after them, such as r.MP9601, z#623 and 'r DECam SDSS c0002 6415.0'
        short = re.match(r"(?:HSC-)?([A-Za-z]+'?)(?:[.#\s]|_G\d|$)", name)
        short = short.group(1).rstrip("'") if short else ''
        if short in FILTER_NAMES:
            return name, FILTER_NAMES[short], keyword, f"the header calls it '{name}', which may not be quite the same"
        for label in (simplified, short):
            if label in STANDARD_FILTERS:
                return name, STANDARD_FILTERS[label], keyword, (
                    f"the header calls it '{name}'. This is the standard filter of that name, but it could also be "
                    f"part of a red, green and blue set")
        return name, None, keyword, None
    return unfiltered or (None, None, None, None)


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


def read_matrix_without_sky(header, scale):
    """
    Read an orientation from a header that has one, but does not say that its axes are on the sky.

    Args:
        header: FITS header
        scale: Pixel scale from the optics (arcsec/pixel), which the matrix must agree with

    Returns:
        2x2 matrix in degrees per pixel, or None
    """
    if not scale or not str(header.get('CTYPE1', '')).strip().upper() in ('', 'PIXEL', 'LINEAR'):
        return None
    for prefix in ('CD', 'PC'):
        values = [read_number(header, (f'{prefix}{i}_{j}',), zero_is_blank=False)[0] for i in (1, 2) for j in (1, 2)]
        if None not in values and np.linalg.det(np.reshape(values, (2, 2))) != 0:
            matrix = np.reshape(values, (2, 2))
            if abs(describe_matrix(matrix)[0] / scale - 1) < 0.05:
                return matrix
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
            # Distortion terms can be missing, which puts every pixel in the same place
            x, y = wcs.wcs.crpix - 1
            corners = np.array(wcs.pixel_to_world_values([x, x + 50, x], [y, y, y + 50]))
            if not np.isfinite(corners).all() or np.ptp(corners, axis=1).max() == 0:
                return None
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

    fieldplacer treats the detector as a flat grid centred on the point it is aimed at, so distortion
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
    binning = read_binning(header)[0]
    focal, focal_name = read_number(header, FOCAL_LENGTH.names, FOCAL_LENGTH.units, FOCAL_LIMITS)
    size, size_name = read_number(header, PIXEL_SIZE.names, PIXEL_SIZE.units, PIXEL_SIZE_LIMITS)
    if not size:
        size, size_name = read_number(header, UNBINNED_PIXEL_SIZE.names, UNBINNED_PIXEL_SIZE.units, PIXEL_SIZE_LIMITS)
        size = size and size * binning
    if focal and size:
        return float(np.degrees(np.arctan(size * 1e-6 / focal)) * 3600.0), f'{size_name} and {focal_name}'
    value, name = read_number(header, PIXEL_SCALE.names, limits=(limits.low, limits.high))
    return value, name


def set_matrix(draft, wcs, source):
    """Put the orientation and scale from a plate solution into a draft."""
    width, height = draft.values['detector.width_pixels'], draft.values['detector.height_pixels']
    matrix, error = matrix_from_wcs(wcs, width, height)
    # Many raw images have a solution worked out from where the telescope was told to point. These are
    # exactly aligned with north, which a solution measured from stars never is.
    (a, b), (c, d) = np.abs(wcs.pixel_scale_matrix)
    nominal = min(b + c, a + d) < 1e-9 * max(b + c, a + d)
    draft.set(MATRIX, matrix, source, 'it is exactly aligned with north, so it was probably not measured from stars'
              if nominal else None)
    aperture = draft.values.get('aperture.radius_pixels', 5)
    if error > aperture / 2:
        draft.notes.append(
            f"This image has distortion that fieldplacer ignores. Near the edges, stars will be up to "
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
    for name, read in (('camera.read_noise_e', read_noise), ('camera.dark_current_e_per_s', read_dark_current)):
        value, found, doubt = read(header)
        if value is not None:
            draft.set(name, value, f'header {found}', doubt)
    _add_known_telescope(draft, header)

    # Orientation and scale
    scale, scale_source = read_pixel_scale(header)
    wcs = read_wcs(header)
    if wcs is not None:
        set_matrix(draft, wcs, 'header plate solution')
        solved = describe_matrix(draft.values[MATRIX])[0]
        # The header can give the scale before binning
        if scale and all(abs(scale * factor / solved - 1) > 0.05 for factor in (1, read_binning(header)[0])):
            draft.doubts[MATRIX] = (f'the plate solution gives {solved:.4g} arcsec/pixel, but {scale_source} '
                                    f'give {scale:.4g}')
    elif scale:
        matrix = read_matrix_without_sky(header, scale)
        if matrix is not None:
            draft.set(MATRIX, matrix, 'header', 'the header does not say that this is the orientation on the sky')
        else:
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
    if not gain and read_number(header, ('GAIN',))[0]:
        draft.notes.append(f"GAIN = {header['GAIN']} in the header looks like a camera setting, not electrons per "
                           f"ADU, so it was not used.")
    well, well_name = read_number(header, ('FULLWELL',), limits=(100, 1e8))
    if well:
        draft.set('camera.well_depth_e', well, f'header {well_name}',
                  'pixels may reach the largest ADU value before they are full')
    elif gain:
        saturation, saturation_name = read_amplifiers(header, SATURATION, min, limits=(100, 1e7))
        if saturation:
            draft.set('camera.well_depth_e', saturation * gain, f'header {saturation_name} x {gain_name}', gain_doubt)

    filter_name, curve, filter_keyword, filter_doubt = read_filter(header)
    if curve:
        draft.set('throughput.filter', curve, f'header {filter_keyword}', filter_doubt)
    elif filter_name:
        draft.notes.append(f"{UNKNOWN_FILTER} '{filter_name}', which fieldplacer does not know. To predict the precision, "
                           f"give a CSV file of its transmission, or its name in the SVO Filter Profile Service "
                           f"(http://svo2.cab.inta-csic.es/theory/fps), such as Paranal/HAWKI.Ks.")

    _add_notes(draft, header, width, height)
    return draft


def _add_known_telescope(draft, header):
    """Fill in details of the telescope and site that the header leaves out, if they can be recognised."""
    diameter, obstruction = 'telescope.primary_diameter_m', 'telescope.secondary_diameter_m'
    telescope = identify_telescope(header)
    if telescope:
        # Its own mirror size is more reliable than anything in the header
        draft.set(diameter, telescope.primary_m, f'known size of {telescope.name}')
        if telescope.secondary_m is not None:
            draft.set(obstruction, telescope.secondary_m, f'known size of {telescope.name}')
    elif diameter not in draft.values:
        focal, focal_name = read_number(header, FOCAL_LENGTH.names, FOCAL_LENGTH.units, FOCAL_LIMITS)
        ratio, ratio_name = read_number(header, ('FOCRATIO',), limits=(0.5, 100))
        named = diameter_from_name(header)
        if focal and ratio:
            draft.set(diameter, round(focal / ratio, 4), f'header {focal_name} / {ratio_name}',
                      'it was worked out from the focal length and ratio')
        elif named:
            draft.set(diameter, named, 'header TELESCOP', "it was taken from the telescope's name")
    if 'telescope.altitude_m' not in draft.values:
        altitude, site = site_altitude(header)
        if altitude is not None:
            draft.set('telescope.altitude_m', round(altitude), f"astropy's altitude for {site}")


def _add_notes(draft, header, width, height):
    """Note things in a header that affect whether the image is a good guide to future ones."""
    binning = read_binning(header)
    if max(binning) > 1:
        draft.notes.append(f"This image is binned {binning[0]}x{binning[1]}, so the profile is only for "
                           f"observations with the same binning.")

    for keyword in ('TRIMSEC', 'DATASEC'):
        section = re.fullmatch(r'\s*\[(\d+):(\d+),(\d+):(\d+)\]\s*', str(header.get(keyword, '')))
        if section:
            x1, x2, y1, y2 = map(int, section.groups())
            size = abs(x2 - x1) + 1, abs(y2 - y1) + 1
            # If TRIMSEC is the whole image, it has been trimmed, and DATASEC may not have been updated
            if size[0] < width or size[1] < height:
                draft.notes.append(f"{keyword} says that only {size[0]}x{size[1]} of the {width}x{height} pixels see "
                                   f"the sky. Use a trimmed image, or fieldplacer may place stars on the overscan.")
            break
    if header.get('NAXIS', 2) > 2:
        draft.notes.append('This file holds a stack of images. Only the first was used.')
