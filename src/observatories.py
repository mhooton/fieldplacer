"""
Facts about telescopes and sites that image headers often leave out.

These are only used for what a header does not give. Mirror sizes are from each observatory's own
pages. The altitude of a site comes from the list of observatories that astropy maintains.
"""
import logging
import re
import warnings
from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle, EarthLocation

logger = logging.getLogger(__name__)

# How close a header's position must be to a known observatory to be the same place (degrees)
SAME_SITE_DEG = 0.05


@dataclass(frozen=True)
class Telescope:
    """A telescope that can be recognised from its headers."""
    name: str
    keywords: dict  # keyword: regular expression that its whole value must match
    primary_m: float
    secondary_m: float = None  # None if the observatory does not say
    filters: dict = None  # name in headers: curve


# Filters of every Las Cumbres telescope. zs is a Pan-STARRS z, which is narrower than SDSS z.
LCO_FILTERS = {header: f'LasCumbres/LasCumbres.{curve}' for header, curve in {
    'up': 'SDSS_up', 'gp': 'SDSS_gp', 'rp': 'SDSS_rp', 'ip': 'SDSS_ip', 'zs': 'PS_z', 'Y': 'PS_y', 'w': 'PS_w',
    'B': 'Bessel_B', 'V': 'Bessel_V', 'R': 'Bessel_R', 'I': 'Bessel_I'}.items()}

TELESCOPES = (
    Telescope('Las Cumbres 2 m', {'TELID': '2m0.'}, 2.0, filters=LCO_FILTERS),
    Telescope('Las Cumbres 1 m', {'TELID': '1m0.'}, 1.0, filters=LCO_FILTERS),
    # The 0.4 m telescopes were replaced by 0.35 m ones, which have kept the same name in headers.
    # Only the new ones have cameras called sq. Their obstruction is 56% of the diameter.
    Telescope('Las Cumbres 0.35 m', {'TELID': '0m4.', 'INSTRUME': r'sq\d+'}, 0.35, 0.196, LCO_FILTERS),
    Telescope('Las Cumbres 0.4 m', {'TELID': '0m4.'}, 0.4, filters=LCO_FILTERS),
    Telescope('ESO VLT', {'TELESCOP': r'ESO-VLT-U\d+'}, 8.2, 0.94),
    Telescope('ESO NTT', {'TELESCOP': 'ESO-NTT'}, 3.58, 0.875),
    Telescope('ESO VST', {'TELESCOP': '(ESO-)?VST'}, 2.61, 0.938),
    Telescope('ESO VISTA', {'TELESCOP': '(ESO-)?VISTA'}, 4.1, 1.24),
    Telescope('MPG/ESO 2.2 m', {'TELESCOP': 'MPI-2.2'}, 2.2, 0.84),
)


def identify_telescope(header):
    """
    Recognise a telescope from its header.

    Returns:
        Telescope, or None
    """
    for telescope in TELESCOPES:
        if all(re.fullmatch(pattern, str(header.get(keyword, '')).strip(), re.IGNORECASE)
               for keyword, pattern in telescope.keywords.items()):
            return telescope
    return None


def diameter_from_name(header):
    """
    Find a mirror diameter in a telescope's name, such as 'CTIO 4.0-m telescope'.

    Returns:
        Diameter (m), or None
    """
    match = re.search(r'(?<![\d.])(\d{1,2}\.\d{1,2}|\d{1,2})[\s-]?m(et(er|re))?\b', str(header.get('TELESCOP', '')),
                      re.IGNORECASE)
    return float(match.group(1)) if match else None


def _read_angle(value):
    """Read an angle in degrees, from a number or a string such as '-24 36 58'."""
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return float(Angle(str(value).strip(), unit=u.deg).deg)
    except (ValueError, TypeError, u.UnitsError):
        return None


def _site_position(header):
    """Find the latitude and longitude (east positive) in a header, or None."""
    for latitude, longitude in (('LAT-OBS', 'LONG-OBS'), ('SITELAT', 'SITELONG'), ('LATITUDE', 'LONGITUD'),
                                ('OBS-LAT', 'OBS-LONG'), ('GEOLAT', 'GEOLON')):
        position = _read_angle(header.get(latitude)), _read_angle(header.get(longitude))
        if None not in position and position != (0, 0):
            return position
    return None


def site_altitude(header):
    """
    Look up the altitude of the observatory, from its name or position.

    This may download astropy's list of observatories, which astropy then keeps.

    Returns:
        altitude, site: Altitude (m) and name of the observatory, or (None, None)
    """
    name, position = str(header.get('OBSERVAT', '')).strip(), _site_position(header)
    if not name and position is None:
        return None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # if there is no internet connection
            known = {site.lower(): site for site in EarthLocation.get_site_names() if site}
            if position is not None:
                def distance(site):
                    location = EarthLocation.of_site(site)
                    return np.hypot(location.lat.deg - position[0], ((location.lon.deg - position[1] + 180) % 360 - 180)
                                    * np.cos(np.radians(position[0])))
                nearest = min(known.values(), key=distance)
                name = nearest if distance(nearest) < SAME_SITE_DEG else ''
            if name.lower() not in known:
                return None, None
            return float(EarthLocation.of_site(known[name.lower()]).height.to_value(u.m)), known[name.lower()]
    except Exception as error:  # this is only a convenience, and can fail in many ways without a connection
        logger.debug(f"Could not look up the altitude of the observatory: {error}")
        return None, None
