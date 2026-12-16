"""
Instrument profiles: everything goibniu needs to know about a telescope and camera.

A profile is a JSON file in instruments/, made by setup_instrument.py. However the values were
obtained (a FITS header, a plate solution, typed in by hand), the rest of goibniu only sees the
profile. Every setting is defined once, in FIELDS.
"""
import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from paths import BPM_DIR, INSTRUMENT_DIR

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1

BANDS = {'J': '2MASS J', 'G': 'Gaia G', 'BP': 'Gaia BP', 'RP': 'Gaia RP'}
PRECISION_MODELS = ('mphot', 'ranking', 'spirit_tree')

# Value of detector.bad_pixel_map that fetches the latest map from the SPECULOOS server
SPECULOOS_SERVER = 'speculoos_server'

# Largest number of target positions to test by default. Sets the default grid spacing.
MAX_DEFAULT_POSITIONS = 150_000


@dataclass(frozen=True)
class Field:
    """One setting in a profile."""
    name: str  # section.key
    label: str
    unit: str = ''
    kind: type = float
    low: float = None
    high: float = None
    default: Any = None
    needed_for: str = 'nothing'  # 'position' (always needed), 'precision' (for mphot) or 'nothing'
    help: str = ''
    choices: tuple = ()


FIELDS = {f.name: f for f in (
    # Needed to find the best position
    Field('detector.width_pixels', 'Detector width (x)', 'pixels', int, 16, 200_000, needed_for='position',
          help='Size of the image you will observe with, after any binning or windowing'),
    Field('detector.height_pixels', 'Detector height (y)', 'pixels', int, 16, 200_000, needed_for='position'),
    Field('detector.pixel_scale_arcsec', 'Pixel scale', 'arcsec/pixel', float, 0.001, 120, needed_for='position',
          help='After any binning'),
    Field('detector.rotation_deg', 'Rotation', 'degrees', float, -360, 360, needed_for='position',
          help='Direction of the top of the image (+y), as an angle from north through east. '
               '0 if north is up, 180 if south is up'),
    Field('detector.mirrored', 'Mirrored', '', bool, needed_for='position',
          help='No if east is on the left when north is up. Yes if east is on the right'),
    Field('aperture.radius_pixels', 'Photometric aperture radius', 'pixels', float, 0.5, 500, needed_for='position',
          help='Stars with a bad pixel inside this radius are not used'),
    Field('band', 'Catalogue band closest to your filter', '', str, needed_for='position', choices=tuple(BANDS),
          help='Used to compare the brightness of stars'),

    # Optional
    Field('detector.flips_at_meridian', 'Image turns by 180 degrees when the mount crosses the meridian', '', bool,
          default=False),
    Field('detector.bad_pixel_map', 'Bad pixel map', '', str,
          help='FITS file of the same size as the image: 0 for good pixels, anything else for bad'),
    Field('detector.edge_padding_pixels', 'Margin to leave at the detector edges', 'pixels', int, 0, 10_000,
          default=10),
    Field('optimization.grid_spacing_pixels', 'Spacing of target positions to test', 'pixels', int, 1, 10_000),
    Field('comparison_star_limits.fainter_limit', 'Faintest comparison star, relative to target', 'mag', float,
          -10, 20, default=4.2),
    Field('comparison_star_limits.brighter_limit', 'Brightest comparison star, relative to target', 'mag', float,
          -20, 10, help='Blank for no limit. The mphot model rejects saturated stars itself'),
    Field('comparison_star_limits.max_stars', 'Most comparison stars to use', '', int, 1, 10_000, default=4),

    # Needed to predict the precision with mphot
    Field('telescope.primary_diameter_m', 'Primary mirror or lens diameter', 'm', float, 0.01, 50,
          needed_for='precision'),
    Field('telescope.secondary_diameter_m', 'Diameter of the central obstruction', 'm', float, 0, 20,
          needed_for='precision', help='0 if there is none'),
    Field('telescope.altitude_m', 'Altitude of the observatory', 'm', float, -430, 6000, needed_for='precision'),
    Field('camera.read_noise_e', 'Read noise', 'electrons/pixel', float, 0, 2000, needed_for='precision',
          help='For the readout mode you will use'),
    Field('camera.dark_current_e_per_s', 'Dark current', 'electrons/pixel/s', float, 0, 1e5, needed_for='precision'),
    Field('camera.well_depth_e', 'Level at which pixels saturate', 'electrons', float, 100, 1e8,
          needed_for='precision', help='The smaller of the full well, and the largest ADU value times the gain'),
    Field('camera.readout_time_s', 'Time between the end of one exposure and the start of the next', 's', float,
          0, 3600, needed_for='precision'),
    Field('throughput.efficiency', 'Throughput without the filter', '', str, needed_for='precision',
          help='A single fraction such as 0.5, the name of a supplied curve, or a CSV file of wavelength '
               '(microns) and fraction. Include the mirrors, lenses and detector, but not the atmosphere'),
    Field('throughput.filter', 'Filter curve', '', str, needed_for='precision',
          help='The name of a supplied curve, or a CSV file of wavelength (microns) and fraction'),
    Field('throughput.scale', 'Factor to multiply the throughput by', '', float, 0.001, 100, default=1.0),
    Field('conditions.seeing_arcsec', 'Typical width of stars (FWHM)', 'arcsec', float, 0.02, 600,
          needed_for='precision', help='Include any defocus'),
    Field('conditions.airmass', 'Typical airmass', '', float, 1, 3, default=1.2),
    Field('conditions.pwv_mm', 'Precipitable water vapour', 'mm', float, 0.05, 30, default=2.5),
    Field('exposure.time_s', 'Fixed exposure time', 's', float, 1e-4, 1e5,
          help='Blank to choose it for each target, so the brightest pixel reaches the level below'),
    Field('exposure.well_fill', 'Level to fill the brightest pixel of the target to', 'fraction', float, 0.01, 1,
          default=0.7),
    Field('exposure.min_s', 'Shortest exposure time', 's', float, 0, 1e5),
    Field('exposure.max_s', 'Longest exposure time', 's', float, 1e-4, 1e5, default=120.0),
    Field('exposure.bin_minutes', 'Time over which to quote the precision', 'minutes', float, 0.01, 1e4,
          default=10.0),
    Field('precision.model', 'Precision model', '', str, choices=PRECISION_MODELS),
)}

# Settings that only the SPIRIT decision tree uses
SPIRIT_TREE_KEYS = ('j_to_zyj_conversion', 'quadratic_fit_coefficients')

# The orientation and scale can be given as this matrix instead of the three simpler settings
MATRIX = 'detector.matrix_deg_per_pixel'
ANGLES = ('detector.pixel_scale_arcsec', 'detector.rotation_deg', 'detector.mirrored')


def get_value(profile, name, default=None):
    """Get a setting by its section.key name."""
    for key in name.split('.'):
        if not isinstance(profile, dict) or key not in profile:
            return default
        profile = profile[key]
    return profile


def set_value(profile, name, value):
    """Set a setting by its section.key name."""
    *sections, key = name.split('.')
    for section in sections:
        profile = profile.setdefault(section, {})
    profile[key] = value


# --- Orientation and scale ---

def matrix_from_angles(scale_arcsec, rotation_deg, mirrored):
    """
    Build the pixel-to-sky matrix from the orientation as people describe it.

    Args:
        scale_arcsec: Pixel scale (arcsec/pixel)
        rotation_deg: Angle of the image's +y axis from north through east (degrees)
        mirrored: False if east is anticlockwise from north on the image, as on the sky

    Returns:
        2x2 array in degrees per pixel. Columns are +x and +y, rows are east and north.
    """
    angle = np.radians(rotation_deg)
    y_axis = np.array([np.sin(angle), np.cos(angle)])
    x_axis = np.array([-np.cos(angle), np.sin(angle)]) * (-1 if mirrored else 1)
    return np.column_stack([x_axis, y_axis]) * scale_arcsec / 3600.0


def describe_matrix(matrix):
    """
    Describe a pixel-to-sky matrix (the inverse of matrix_from_angles).

    Returns:
        scale_arcsec: Pixel scale, averaged over x and y (arcsec/pixel)
        rotation_deg: Angle of the image's +y axis from north through east (degrees), in [0, 360)
        mirrored: Whether the image is mirrored relative to the sky
    """
    matrix = np.asarray(matrix, dtype=float)
    determinant = np.linalg.det(matrix)
    rotation = np.degrees(np.arctan2(matrix[0, 1], matrix[1, 1])) % 360.0
    return float(np.sqrt(abs(determinant)) * 3600.0), float(rotation), bool(determinant > 0)


def rotate_matrix(matrix, angle_deg):
    """Turn the detector on the sky by an angle, from north through east (degrees)."""
    cos, sin = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return np.array([[cos, sin], [-sin, cos]]) @ np.asarray(matrix, dtype=float)


def field_of_view(matrix, width, height):
    """
    Size of the box aligned with north that encloses the detector.

    Returns:
        Dictionary with width_arcmin (east-west) and height_arcmin (north-south)
    """
    east, north = np.abs(np.asarray(matrix, dtype=float)) @ [width, height] * 60.0
    return {'width_arcmin': float(east), 'height_arcmin': float(north)}


def profile_matrix(profile):
    """Get a profile's pixel-to-sky matrix, in degrees per pixel."""
    matrix = get_value(profile, MATRIX)
    if matrix is not None:
        return np.asarray(matrix, dtype=float)
    return matrix_from_angles(*(get_value(profile, name) for name in ANGLES))


# --- Checking ---

def convert(spec, text):
    """
    Convert a typed value to the type of a setting, and check it.

    Args:
        spec: Field
        text: Value, as text or already converted

    Returns:
        Value, or None if text is blank

    Raises:
        ValueError: If the value is not valid. The message says why, for showing to the user.
    """
    if text is None or (isinstance(text, str) and text.strip().lower() in ('', 'none', 'null')):
        return None
    if isinstance(text, str):
        text = text.strip()

    if spec.kind is bool:
        if isinstance(text, bool):
            return text
        answer = str(text).lower()
        if answer in ('y', 'yes', 'true', '1'):
            return True
        if answer in ('n', 'no', 'false', '0'):
            return False
        raise ValueError(f"{spec.label} must be yes or no, not '{text}'")

    if spec.name == 'throughput.efficiency' and not isinstance(text, bool):
        try:
            text = float(text)
        except ValueError:
            return str(text)
        if not 0 < text <= 1:
            raise ValueError(f"{spec.label} must be a fraction between 0 and 1, not {text:g}")
        return text

    if spec.kind is str:
        if not isinstance(text, str):
            raise ValueError(f"{spec.label} must be text, not {text}")
        if spec.choices:
            match = [choice for choice in spec.choices if choice.lower() == str(text).lower()]
            if not match:
                raise ValueError(f"{spec.label} must be one of {', '.join(spec.choices)}, not '{text}'")
            return match[0]
        return str(text)

    if isinstance(text, bool):
        raise ValueError(f"{spec.label} must be a number, not '{text}'")
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ValueError(f"{spec.label} must be a number, not '{text}'") from None
    if not np.isfinite(value):
        raise ValueError(f"{spec.label} must be a number, not '{text}'")
    if spec.kind is int:
        if value != int(value):
            raise ValueError(f"{spec.label} must be a whole number, not {value:g}")
        value = int(value)
    if (spec.low is not None and value < spec.low) or (spec.high is not None and value > spec.high):
        raise ValueError(f"{spec.label} must be between {spec.low:g} and {spec.high:g} {spec.unit}".rstrip()
                         + f", not {value:g}")
    return value


def missing_fields(profile, needed_for):
    """
    List settings that are needed but not set.

    Args:
        profile: Profile dictionary
        needed_for: 'position' or 'precision'

    Returns:
        List of Field
    """
    has_matrix = get_value(profile, MATRIX) is not None
    return [spec for spec in FIELDS.values()
            if spec.needed_for == needed_for and get_value(profile, spec.name) is None
            and not (has_matrix and spec.name in ANGLES)]


def _setting_names(profile, prefix=''):
    """List the section.key names used in a profile."""
    names = []
    for key, value in profile.items():
        name = prefix + key
        if isinstance(value, dict) and not prefix and name not in ('sources',):
            names.extend(_setting_names(value, f'{name}.'))
        else:
            names.append(name)
    return names


def find_problems(profile):
    """
    Check a profile.

    Returns:
        List of messages, empty if the profile is valid
    """
    problems = []
    if profile.get('format_version') != FORMAT_VERSION:
        problems.append(f"format_version must be {FORMAT_VERSION}, not {profile.get('format_version')}")

    allowed = {*FIELDS, MATRIX, 'format_version', 'name', 'description', 'sources',
               *(f'precision.{key}' for key in SPIRIT_TREE_KEYS)}
    problems.extend(f"unknown setting '{name}'" for name in _setting_names(profile) if name not in allowed)

    for spec in FIELDS.values():
        try:
            convert(spec, get_value(profile, spec.name))
        except ValueError as error:
            problems.append(str(error))

    if get_value(profile, MATRIX) is not None:
        if any(get_value(profile, name) is not None for name in ANGLES):
            problems.append('give either detector.matrix_deg_per_pixel, or the pixel scale, rotation and '
                            'mirroring, but not both')
        try:
            matrix = np.asarray(get_value(profile, MATRIX), dtype=float)
            if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
                raise ValueError
            scale = describe_matrix(matrix)[0]
            limits = FIELDS['detector.pixel_scale_arcsec']
            if not limits.low <= scale <= limits.high:
                problems.append(f"detector.matrix_deg_per_pixel gives a pixel scale of {scale:g} arcsec/pixel")
        except (TypeError, ValueError):
            problems.append('detector.matrix_deg_per_pixel must be a 2x2 matrix of numbers')

    missing = missing_fields(profile, 'position')
    model = get_value(profile, 'precision.model')
    if model == 'mphot':
        missing += missing_fields(profile, 'precision')
    elif model == 'spirit_tree':
        problems.extend(f"the spirit_tree model needs precision.{key}" for key in SPIRIT_TREE_KEYS
                        if get_value(profile, f'precision.{key}') is None)
        if profile.get('band') != 'J':
            problems.append("the spirit_tree model only works with band 'J'")
    elif model is None:
        problems.append(f"precision.model is missing: choose from {', '.join(PRECISION_MODELS)}")
    problems.extend(f"{spec.name} is missing ({spec.label})" for spec in missing)
    if problems:
        return problems

    # Checks that involve more than one setting
    width, height = (get_value(profile, f'detector.{side}_pixels') for side in ('width', 'height'))
    margin = get_value(profile, 'aperture.radius_pixels') + get_value(profile, 'detector.edge_padding_pixels', 10)
    if 2 * margin >= min(width, height):
        problems.append('the aperture and edge margin leave no room on the detector')
    primary, secondary = (get_value(profile, f'telescope.{mirror}_diameter_m') for mirror in ('primary', 'secondary'))
    if primary is not None and secondary is not None and secondary >= primary:
        problems.append('the central obstruction must be smaller than the primary mirror')
    shortest, longest = get_value(profile, 'exposure.min_s'), get_value(profile, 'exposure.max_s')
    if shortest is not None and longest is not None and shortest > longest:
        problems.append('the shortest exposure time is longer than the longest')
    return problems


# --- Files ---

def profile_path(name):
    """Get the path of a profile, from its name or a path to a JSON file."""
    path = Path(name).expanduser()
    if path.suffix == '.json':
        return path
    return INSTRUMENT_DIR / f'{name}.json'


def available_instruments():
    """List the names of the profiles in instruments/."""
    return sorted(path.stem for path in INSTRUMENT_DIR.glob('*.json'))


def load_profile(name):
    """
    Load and check a profile.

    Args:
        name: Name of a profile in instruments/, or path to a JSON file

    Returns:
        Profile dictionary

    Raises:
        FileNotFoundError, ValueError: With a message suitable for showing to the user
    """
    path = profile_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"No instrument called '{name}'. Available: "
                                f"{', '.join(available_instruments()) or 'none'}. "
                                f"Add one with: python src/setup_instrument.py NAME --fits IMAGE")
    try:
        profile = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(profile, dict):
        raise ValueError(f"{path} is not an instrument profile")
    check_profile(profile, path)
    for spec in FIELDS.values():
        # Profiles edited by hand can have "no" for false, or 1024.0 for 1024
        value = get_value(profile, spec.name)
        if value is not None:
            set_value(profile, spec.name, convert(spec, value))
    # The file name is what distinguishes the results of different instruments
    profile['name'] = path.stem
    return profile


def check_profile(profile, label='Instrument profile'):
    """Raise ValueError listing every problem with a profile, if there are any."""
    problems = find_problems(profile)
    if problems:
        raise ValueError(f"{label} is not valid:\n" + '\n'.join(f'  - {problem}' for problem in problems))


def save_profile(profile, path, overwrite=False):
    """Check a profile and write it to a JSON file."""
    check_profile(profile)
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2) + '\n')


# --- Use by the rest of goibniu ---

def default_grid_spacing(width, height):
    """Grid spacing (pixels) that tests a manageable number of positions, and at least 3."""
    return max(3, int(np.ceil(np.sqrt(width * height / MAX_DEFAULT_POSITIONS))))


def bad_pixel_map_path(profile, name_or_path=None):
    """Get the path of a profile's bad pixel map, or None if it has none or it is on the SPECULOOS server."""
    value = name_or_path or get_value(profile, 'detector.bad_pixel_map')
    if value is None or value == SPECULOOS_SERVER:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else BPM_DIR / path


def profile_to_config(profile, run_settings, precision_model=None, rotate=0.0):
    """
    Build the configuration dictionary used by the rest of goibniu.

    Args:
        profile: Checked profile dictionary
        run_settings: Contents of config.json. Only settings that are not about the instrument are
                      used, as the others describe whichever instrument that file was written for.
        precision_model: Model to use instead of the one in the profile
        rotate: Angle to turn the detector by, from north through east (degrees)

    Returns:
        Configuration dictionary
    """
    profile = copy.deepcopy(profile)
    if precision_model:
        set_value(profile, 'precision.model', precision_model)
        check_profile(profile, f"Instrument '{profile['name']}' with the {precision_model} model")
    model = get_value(profile, 'precision.model')

    for spec in FIELDS.values():
        if spec.default is not None and get_value(profile, spec.name) is None:
            set_value(profile, spec.name, spec.default)

    width, height = (get_value(profile, f'detector.{side}_pixels') for side in ('width', 'height'))
    matrix = profile_matrix(profile)
    if rotate:
        matrix = rotate_matrix(matrix, rotate)
    if get_value(profile, 'optimization.grid_spacing_pixels') is None:
        set_value(profile, 'optimization.grid_spacing_pixels', default_grid_spacing(width, height))
    limits = profile['comparison_star_limits']
    if limits.get('brighter_limit') is None:
        # mphot works out which stars saturate. The other models need a limit to avoid them.
        limits['brighter_limit'] = -np.inf if model == 'mphot' else -0.6

    config = {key: run_settings[key] for key in ('runs_dir', 'use_local_db', 'teff_fallback') if key in run_settings}
    config.update({key: profile[key] for key in ('band', 'aperture', 'optimization', 'comparison_star_limits',
                                                 'telescope', 'camera', 'throughput', 'conditions', 'exposure')
                   if key in profile})
    bad_pixels = bad_pixel_map_path(profile)
    config.update({
        'instrument': profile['name'],
        'precision_model': model,
        'rotate_deg': float(rotate),
        'speculoos_bad_pixel_maps': get_value(profile, 'detector.bad_pixel_map') == SPECULOOS_SERVER,
        'use_latest_BPM': get_value(profile, 'detector.bad_pixel_map') == SPECULOOS_SERVER,
        'detector': {
            'width_pixels': width,
            'height_pixels': height,
            'pixel_scale_arcsec': describe_matrix(matrix)[0],
            'edge_padding_pixels': get_value(profile, 'detector.edge_padding_pixels'),
            'flips_at_meridian': get_value(profile, 'detector.flips_at_meridian'),
            'bad_pixel_map_path': str(bad_pixels) if bad_pixels else '',
        },
        'wcs': {'pc1_1': float(matrix[0, 0]), 'pc1_2': float(matrix[0, 1]),
                'pc2_1': float(matrix[1, 0]), 'pc2_2': float(matrix[1, 1])},
        'field_of_view': field_of_view(matrix, width, height),
    })
    config.update({key: profile['precision'][key] for key in SPIRIT_TREE_KEYS if key in profile['precision']})
    return config


# --- Building a profile ---

@dataclass
class Draft:
    """A profile being built, with where each value came from and what is still in doubt."""
    values: dict = field(default_factory=dict)  # setting name: value
    sources: dict = field(default_factory=dict)  # setting name: where it came from
    doubts: dict = field(default_factory=dict)  # setting name: why it should be checked
    notes: list = field(default_factory=list)  # other things the user should know

    def set(self, name, value, source, doubt=None):
        """Set a value, replacing any earlier one."""
        self.values[name] = value
        self.sources[name] = source
        self.doubts.pop(name, None)
        if doubt:
            self.doubts[name] = doubt
        # The matrix and the simpler description of it must not both be set
        if name == MATRIX:
            for other in ANGLES:
                self.drop(other)
        elif name in ANGLES and MATRIX in self.values:
            angles = dict(zip(ANGLES, describe_matrix(self.values[MATRIX])))
            angles.pop(name)
            origin = self.sources[MATRIX]
            self.drop(MATRIX)
            for other, angle in angles.items():
                self.set(other, round(angle, 6) if isinstance(angle, float) else angle, origin)

    def drop(self, name):
        """Remove a value."""
        for store in (self.values, self.sources, self.doubts):
            store.pop(name, None)

    def to_profile(self, name):
        """Build the profile dictionary. It may not be valid yet."""
        profile = {'format_version': FORMAT_VERSION, 'name': name}
        order = [*FIELDS, MATRIX, *(f'precision.{key}' for key in SPIRIT_TREE_KEYS)]
        for setting in order:
            if self.values.get(setting) is not None:
                value = self.values[setting]
                set_value(profile, setting, np.asarray(value).tolist() if setting == MATRIX else value)
        profile['sources'] = {setting: self.sources[setting] + (' (not confirmed)' if setting in self.doubts else '')
                              for setting in order if self.values.get(setting) is not None}
        return profile
