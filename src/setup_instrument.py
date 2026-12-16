"""
Describe a new instrument to goibniu.

    # From an image. Anything the header does not give is worked out from the image, or asked for.
    python src/setup_instrument.py NAME --fits IMAGE

    # By hand
    python src/setup_instrument.py NAME --manual

The result is saved as instruments/NAME.json, and used with:

    python src/predict_target_precision.py --instrument NAME --target GAIA_DR2_ID --optimize
"""
import argparse
import difflib
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import fits_reader
import image_analysis
import noise_model
from bad_pixel_handling import read_bad_pixel_map
from gaia_queries import DEFAULT_DB_PATH
from instrument_profile import (ANGLES, BANDS, FIELDS, MATRIX, SPECULOOS_SERVER, Draft, bad_pixel_map_path, convert,
                                default_grid_spacing, describe_matrix, find_problems, missing_fields, profile_path,
                                profile_to_config, save_profile)

logger = logging.getLogger(__name__)

# Settings worth asking about even though they can be left out
ALWAYS_ASK = ('detector.flips_at_meridian', 'detector.bad_pixel_map')

# Measured brightness of stars in the image, as a fraction of that predicted, that is believable if
# the throughput is a measured curve. If it is a guess, the limits are on the throughput itself.
BELIEVABLE_RATIO = (0.5, 2.0)
BELIEVABLE_THROUGHPUT = (0.15, 0.95)


class SetupError(Exception):
    """Something the user needs to fix. The message is shown without a traceback."""


@dataclass
class Image:
    """An image and what is known about it."""
    data: Any
    header: Any
    wcs: Any = None  # plate solution
    fwhm: float = None  # pixels


def use_local_database():
    """Whether there is a local Gaia database to use instead of the online archive."""
    return os.path.exists(os.environ.get('GAIADATABASEPATH', DEFAULT_DB_PATH))


# --- Checking values as they are given ---

def check_value(name, text, draft):
    """
    Convert and check a value given by the user, including that any file it names can be used.

    Args:
        name: Setting name
        text: Value as typed
        draft: Draft it will go in

    Returns:
        Value, or None if it is blank

    Raises:
        ValueError: With a message to show to the user
    """
    value = convert(FIELDS[name], text)
    if value is None:
        return None

    if name == 'throughput.filter' or (name == 'throughput.efficiency' and isinstance(value, str)):
        try:
            path = noise_model.find_curve(value, 'filters' if name == 'throughput.filter' else 'systems')
            noise_model.read_curve(path)
        except FileNotFoundError as error:
            raise ValueError(str(error)) from error
        # Keep the names of supplied curves, so the profile works on other computers
        return value if path.is_relative_to(noise_model.CURVES_DIR) else str(path.resolve())

    if name == 'detector.bad_pixel_map' and value != SPECULOOS_SERVER:
        path = Path(value).expanduser()
        path = path.resolve() if path.is_file() else bad_pixel_map_path({}, value)
        if not path.is_file():
            raise ValueError(f"Bad pixel map not found: {path}")
        size = {f'{side}_pixels': draft.values.get(f'detector.{side}_pixels') for side in ('width', 'height')}
        if None not in size.values():
            try:
                read_bad_pixel_map(path, {'detector': size})
            except OSError as error:
                raise ValueError(f"Could not read {path}: {error}") from error
        return str(path)
    return value


def apply_settings(draft, settings):
    """
    Put values given as NAME=VALUE on the command line into a draft.

    Args:
        draft: Draft
        settings: List of NAME=VALUE
    """
    for setting in settings:
        name, equals, text = setting.partition('=')
        name = name.strip()
        if not equals:
            raise SetupError(f"--set needs NAME=VALUE, not '{setting}'")
        if name not in FIELDS:
            keys = {known.split('.')[-1]: known for known in FIELDS}
            similar = difflib.get_close_matches(name.split('.')[-1].lower(), keys, n=2, cutoff=0.5)
            raise SetupError(f"Unknown setting '{name}'. " + (
                f"Did you mean {' or '.join(keys[key] for key in similar)}?" if similar else
                'Use --help to list them.'))
        try:
            value = check_value(name, text, draft)
        except ValueError as error:
            raise SetupError(str(error)) from error
        if value is None:
            draft.drop(name)
        else:
            draft.set(name, value, 'given by user')


# --- Working things out from the image ---

def suggest_band(values):
    """
    Suggest the catalogue band closest to the filter.

    Returns:
        Band, or None if the filter curve is not known
    """
    if 'throughput.filter' not in values:
        return None
    curve = noise_model.read_curve(noise_model.find_curve(values['throughput.filter'], 'filters'))
    wavelength = np.arange(0.3, 2.5, 0.001)
    response = np.interp(wavelength, curve[:, 0], curve[:, 1], left=0, right=0)
    efficiency = values.get('throughput.efficiency')
    if isinstance(efficiency, str):
        system = noise_model.read_curve(noise_model.find_curve(efficiency, 'systems'))
        response = response * np.interp(wavelength, system[:, 0], system[:, 1], left=0, right=0)
    elif wavelength[response > 0.01 * response.max()].size > 1500:
        return None  # No filter, and nothing to say what the detector is sensitive to
    centre = np.sum(wavelength * response) / np.sum(response)
    return 'BP' if centre < 0.55 else 'G' if centre < 0.68 else 'RP' if centre < 1.0 else 'J'


def solve_image(draft, image, position, say):
    """
    Plate-solve the image, if its header has no plate solution or a doubtful one.

    Args:
        draft: Draft, which must have the image size
        image: Image. Its wcs is set if solving works.
        position: (ra, dec) given by the user, or None to use the header's
        say: Function to show a message to the user
    """
    position = position or fits_reader.read_pointing(image.header)
    scale = fits_reader.read_pixel_scale(image.header)[0]
    if scale is None or draft.sources.get('detector.pixel_scale_arcsec') == 'given by user':
        scale = draft.values.get('detector.pixel_scale_arcsec')
    if scale is None and MATRIX in draft.values:
        scale = describe_matrix(draft.values[MATRIX])[0]
    if position is None or scale is None:
        needed = ' and '.join(filter(None, [position is None and 'where it points (--position RA DEC)',
                                            scale is None and 'its pixel scale '
                                                              '(--set detector.pixel_scale_arcsec=VALUE)']))
        draft.notes.append(f"The image could not be plate-solved without knowing {needed}.")
        return

    say("Plate-solving the image to find its orientation. This can take a minute...")
    band = draft.values.get('band') or suggest_band(draft.values) or 'RP'
    try:
        solution = image_analysis.solve(image.data, position, scale, band=band,
                                        epoch=image_analysis.image_epoch(image.header), use_local_db=use_local_database())
    except (image_analysis.PlateSolvingError, ImportError) as error:
        draft.notes.append(f"Plate solving failed. {error}.")
        return
    except Exception as error:  # the Gaia archive can fail in many ways
        logger.debug('Plate solving failed', exc_info=True)
        draft.notes.append(f"Plate solving failed, because the Gaia query did not work: {error}")
        return
    image.wcs = solution.wcs
    fits_reader.set_matrix(draft, solution.wcs, f'plate-solved by goibniu ({solution.n_matched} stars)')
    say(f"Solved using {solution.n_matched} stars, with an error of {solution.rms_pixels:.2f} pixels")


def measure_stars(draft, image):
    """Measure the width of stars, and use it to suggest the seeing and aperture."""
    scale = _pixel_scale(draft)
    if scale is None:
        return
    try:
        image.fwhm, n_stars = image_analysis.measure_fwhm(image.data, fwhm_guess=float(np.clip(1.5 / scale, 2, 8)))
    except ImportError as error:
        draft.notes.append(str(error))
        return
    if image.fwhm is None:
        return
    source = f'measured from {n_stars} stars in the image'
    if 'conditions.seeing_arcsec' not in draft.values:
        draft.set('conditions.seeing_arcsec', round(image.fwhm * scale, 3), source,
                  'this is for one image, and may not be typical')
    if 'aperture.radius_pixels' not in draft.values:
        draft.set('aperture.radius_pixels', suggest_aperture(image.fwhm), f'1.5 x star width, {source}',
                  'you may use a different aperture')


def suggest_aperture(fwhm):
    """Suggest an aperture radius (pixels) for stars of a given width."""
    return float(max(2.0, round(1.5 * fwhm)))


def _pixel_scale(draft):
    """Get a draft's pixel scale (arcsec/pixel), or None."""
    if MATRIX in draft.values:
        return describe_matrix(draft.values[MATRIX])[0]
    return draft.values.get('detector.pixel_scale_arcsec')


def check_throughput(draft, image, say):
    """
    Check the throughput and gain by comparing the brightness of stars with what mphot predicts.

    Args:
        draft: Draft that is ready to use with mphot
        image: Image
        say: Function to show a message to the user

    Returns:
        ratio: Measured divided by predicted brightness, or None if it could not be measured
        believable: Whether ratio is close enough to 1 to be real
    """
    gain, gain_name, _ = fits_reader.read_gain(image.header)
    exposure, _ = fits_reader.read_number(image.header, fits_reader.EXPOSURE, limits=(1e-5, 1e5))
    if image.wcs is None or image.fwhm is None or not gain or not exposure:
        return None, False

    airmass, _ = fits_reader.read_number(image.header, fits_reader.AIRMASS, limits=(1, 3))
    saturation, _ = fits_reader.read_number(image.header, fits_reader.SATURATION, limits=(100, 1e7))
    saturation = saturation or draft.values['camera.well_depth_e'] / gain
    say("Checking the throughput against the brightness of stars in the image. This can take a minute...")
    try:
        config = profile_to_config(draft.to_profile('check'), {})
        config['conditions'].update(airmass=airmass or config['conditions']['airmass'])
        ratio, scatter, n_stars = image_analysis.measure_throughput(
            image.data, image.wcs, noise_model.MphotNoise(config), gain, exposure, image_analysis.image_epoch(image.header),
            image.fwhm, use_local_database(), saturation=0.8 * saturation)
    except Exception as error:  # the Gaia archive can fail in many ways, and this check is optional
        logger.debug('Throughput check failed', exc_info=True)
        say(f"The throughput could not be checked: {error}")
        return None, False
    if ratio is None or not np.isfinite(ratio):
        say(f"The throughput could not be checked, as only {n_stars} stars in the image are suitable")
        return None, False

    say(f"Stars in the image are {ratio:.2f} times as bright as predicted ({n_stars} stars, scatter {scatter:.0%})")
    efficiency = draft.values['throughput.efficiency']
    guessed = not isinstance(efficiency, str)
    low, high = np.array(BELIEVABLE_THROUGHPUT) / efficiency if guessed else BELIEVABLE_RATIO
    believable = bool(low <= ratio <= high)
    if not believable:
        draft.notes.append(
            f"Stars in the image are {ratio:.2g} times as bright as predicted, which is too different to be real. "
            f"Check that {gain_name} = {gain:g} in the header is the gain in electrons per ADU. If not, any read "
            f"noise, dark current and saturation level taken from the header are probably wrong by a similar "
            f"factor. {'Using a single number for the' if guessed else 'The'} throughput, or the mirror size or "
            f"filter, could also be the cause.")
        for name in ('camera.read_noise_e', 'camera.dark_current_e_per_s', 'camera.well_depth_e'):
            if draft.sources.get(name, '').startswith('header'):
                draft.doubts[name] = 'the gain in the header looks wrong, so this probably is too'
    return ratio, believable


# --- Asking the user ---

def ask_yes_no(question, ask, default):
    """Ask a yes or no question."""
    while True:
        answer = ask(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
        if not answer:
            return default
        if answer in ('y', 'yes', 'n', 'no'):
            return answer[0] == 'y'
        print("  Please answer yes or no")


def ask_for(spec, draft, ask, required):
    """
    Ask for one setting, until a valid answer is given.

    Args:
        spec: Field to ask for
        draft: Draft to put the answer in
        ask: Function like input
        required: Whether an answer is needed
    """
    current = draft.values.get(spec.name)
    doubt = draft.doubts.get(spec.name)
    print(f"\n{spec.label}{f' ({spec.unit})' if spec.unit else ''}")
    if spec.help:
        print(f"  {spec.help}")
    if spec.choices:
        print("  Choose from: " + ', '.join(f'{choice} ({BANDS[choice]})' if choice in BANDS else choice
                                            for choice in spec.choices))
    elif spec.name.startswith('throughput.') and spec.kind is str:
        folder = 'filters' if spec.name == 'throughput.filter' else 'systems'
        print("  Supplied curves: " + ', '.join(noise_model.supplied_curves(folder)))
    if doubt:
        print(f"  Please check this value ({draft.sources[spec.name]}): {doubt}")

    default = current if current is not None else spec.default
    hint = f' [{_show(default)}]' if default is not None else '' if required else ' [leave blank to skip]'
    while True:
        text = ask(f"  Value{hint}: ").strip()
        if not text and current is not None:
            draft.doubts.pop(spec.name, None)  # confirmed
            if doubt:
                draft.sources[spec.name] += ', checked by user'
            return
        try:
            value = check_value(spec.name, text or default, draft)
        except ValueError as error:
            print(f"  {error}")
            continue
        if value is None:
            if required:
                print("  A value is needed")
                continue
            return
        draft.set(spec.name, value, 'given by user' if text else 'default')
        return


def _show(value):
    """Format a value for showing to the user."""
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    return f'{value:g}' if isinstance(value, float) else str(value)


def ask_about(draft, needed_for, ask):
    """Ask for each setting in a group that is missing or doubtful."""
    missing = {spec.name for spec in missing_fields(draft.to_profile('draft'), needed_for)}
    if needed_for == 'position' and MATRIX in draft.doubts:
        scale, rotation, mirrored = describe_matrix(draft.values[MATRIX])
        print(f"\nThe image's plate solution may be wrong: {draft.doubts[MATRIX]}")
        if not ask_yes_no(f"  Use it anyway? (rotation {rotation:.1f} degrees, "
                          f"{'' if mirrored else 'not '}mirrored)", ask, default=False):
            draft.drop(MATRIX)
            missing.update(ANGLES)
        else:
            draft.doubts.pop(MATRIX)
    for spec in FIELDS.values():
        if spec.needed_for == needed_for and (spec.name in missing or spec.name in draft.doubts):
            if spec.name == 'aperture.radius_pixels' and spec.name not in draft.values:
                _suggest_default_aperture(draft)
            ask_for(spec, draft, ask, required=True)


def _suggest_default_aperture(draft):
    """Suggest an aperture for ordinary seeing, if nothing better is known."""
    seeing, scale = draft.values.get('conditions.seeing_arcsec', 1.5), _pixel_scale(draft)
    if scale:
        draft.set('aperture.radius_pixels', suggest_aperture(seeing / scale), f'1.5 x {seeing:g} arcsec seeing',
                  'you may use a different aperture')


# --- The whole process ---

def print_summary(draft, name):
    """Show every setting and where it came from."""
    print(f"\n=== {name} ===")
    rows = []
    for setting in [MATRIX, *FIELDS]:
        value = draft.values.get(setting)
        if value is None:
            continue
        flag = ' (?)' if setting in draft.doubts else ''
        if setting == MATRIX:
            scale, rotation, mirrored = describe_matrix(value)
            rows += [('Pixel scale', f'{scale:.4f} arcsec/pixel', draft.sources[setting] + flag),
                     ('Rotation', f'{rotation:.2f} degrees', draft.sources[setting] + flag),
                     ('Mirrored', _show(mirrored), draft.sources[setting] + flag)]
        else:
            spec = FIELDS[setting]
            rows.append((spec.label, f'{_show(value)} {spec.unit}'.strip(), draft.sources[setting] + flag))
    widths = [max(len(row[column]) for row in rows) for column in (0, 1)]
    for label, value, source in rows:
        print(f"  {label:<{widths[0]}}  {value:<{widths[1]}}  {source}")


def finish_draft(draft):
    """Fill in the settings that can be worked out from others."""
    if 'band' not in draft.values:
        band = suggest_band(draft.values)
        if band:
            draft.set('band', band, 'closest to the filter')
    if 'optimization.grid_spacing_pixels' not in draft.values:
        size = [draft.values.get(f'detector.{side}_pixels') for side in ('width', 'height')]
        if None not in size:
            draft.set('optimization.grid_spacing_pixels', default_grid_spacing(*size), 'default for this detector size')


def note_single_throughput(draft):
    """Warn if a single number for the throughput is not good enough for the filter."""
    if isinstance(draft.values.get('throughput.efficiency'), float) and 'throughput.filter' in draft.values and \
            noise_model.transmits_beyond_silicon(draft.values['throughput.filter']):
        draft.notes.append(
            f"The {draft.values['throughput.filter']} filter lets through light beyond 1 micron. CCD and CMOS "
            f"detectors hardly see it, so if yours is one, give a throughput curve instead of a single number. "
            f"speculoos_Andor_iKon-L-936_-60 is a reasonable start for a back-illuminated CCD.")


def build_profile(name, fits_path=None, extension=None, settings=(), position=None, solve='auto', ask=None,
                  check_image=True):
    """
    Build an instrument profile.

    Args:
        name: Name of the instrument
        fits_path: Image to start from, or None to enter everything by hand
        extension: Extension of the image to use
        settings: List of NAME=VALUE that take priority over everything else
        position: (ra, dec) that the image points at (degrees), if its header does not say
        solve: 'auto' to plate-solve the image if it needs it, 'always' or 'never'
        ask: Function like input, or None to never ask questions
        check_image: Whether to compare the brightness of stars with mphot's predictions

    Returns:
        Draft, which passes every check

    Raises:
        SetupError: If something is missing or wrong, and there is nobody to ask
    """
    image = None
    draft = Draft()
    if fits_path:
        try:
            header, data, label = fits_reader.find_image(fits_path, extension)
        except (OSError, ValueError) as error:
            raise SetupError(f"Could not read {fits_path}: {error}") from error
        print(f"Read {label} of {fits_path}")
        wcs = fits_reader.read_wcs(header)
        image = Image(data, header, wcs if wcs is not None and fits_reader.has_ra_dec_axes(wcs) else None)
        draft = fits_reader.read_header(header)
    apply_settings(draft, settings)
    _check_filter_is_available(draft)
    if 'throughput.filter' in draft.values:
        draft.notes = [note for note in draft.notes if not note.startswith(fits_reader.UNKNOWN_FILTER)]

    if image is not None:
        matrix_given = any(draft.sources.get(setting) == 'given by user' for setting in ANGLES[1:])
        needs_solving = MATRIX not in draft.values or MATRIX in draft.doubts
        if solve == 'always' or (solve == 'auto' and needs_solving and not matrix_given):
            solve_image(draft, image, position, print)
        measure_stars(draft, image)
    finish_draft(draft)

    if ask:
        if draft.notes:
            print('\nNotes:')
            for note in draft.notes:
                print(f'  - {note}')
            draft.notes.clear()
        ask_about(draft, 'position', ask)
        for setting in ALWAYS_ASK:
            if setting not in draft.values:
                ask_for(FIELDS[setting], draft, ask, required=False)
        finish_draft(draft)

    missing = _choose_model(draft, ask)
    note_single_throughput(draft)
    if check_image and image is not None and draft.values['precision.model'] == 'mphot' and \
            not find_problems(draft.to_profile(name)):
        _apply_throughput_check(draft, image, ask)

    problems = find_problems(draft.to_profile(name))
    if problems:
        missing = missing_fields(draft.to_profile(name), 'position')
        hint = ''.join(f"\n    --set {spec.name}=VALUE" for spec in missing)
        notes = ''.join(f'\n  - {note}' for note in draft.notes)
        raise SetupError('The instrument could not be set up:' + ''.join(f'\n  - {problem}' for problem in problems)
                         + notes + (f"\nGive the missing values with:{hint}" if hint else ''))
    if not ask and 'detector.flips_at_meridian' not in draft.values:
        draft.notes.append("The image is assumed to keep the same orientation on both sides of the meridian. If not, "
                           "add --set detector.flips_at_meridian=yes")
    if not ask and 'detector.bad_pixel_map' not in draft.values:
        draft.notes.append("Every pixel is assumed to be good, as no --bad-pixel-map was given.")
    if missing and not ask:
        draft.notes.append("The precision will not be predicted, because these are missing: "
                           + ', '.join(spec.name for spec in missing))
    return draft


def _check_filter_is_available(draft):
    """Drop a filter recognised from a header if its curve cannot be downloaded."""
    curve = draft.values.get('throughput.filter')
    if curve is None:
        return
    try:
        noise_model.find_curve(curve, 'filters')
    except FileNotFoundError as error:
        draft.drop('throughput.filter')
        draft.notes.append(f"{error}. Try again when you are online, or give a CSV file of its transmission.")


def _choose_model(draft, ask):
    """
    Choose the precision model, asking for what mphot needs if the user wants it.

    Returns:
        List of Field that stopped mphot from being chosen
    """
    if draft.values.get('precision.model') not in (None, 'mphot'):
        return []
    missing = missing_fields(draft.to_profile('draft'), 'precision')
    if ask:
        doubtful = [setting for setting in draft.doubts if FIELDS.get(setting) and
                    FIELDS[setting].needed_for == 'precision']
        if missing or doubtful:
            print(f"\nTo predict the precision, {len(missing)} more settings are needed"
                  + (f" and {len(doubtful)} should be checked" if doubtful else '')
                  + ". Without them, goibniu can still find the position with the best comparison stars.")
            if ask_yes_no("Predict the precision?", ask, default=True):
                ask_about(draft, 'precision', ask)
                missing = []
            else:
                missing = missing or [FIELDS[setting] for setting in doubtful]
    if 'precision.model' in draft.values:
        return []
    if missing:
        draft.set('precision.model', 'ranking', 'chosen because the details mphot needs were not given')
    else:
        draft.set('precision.model', 'mphot', 'default')
    return missing


def _apply_throughput_check(draft, image, ask):
    """Compare the throughput with the image, and correct it or doubtful values if appropriate."""
    ratio, believable = check_throughput(draft, image, print)
    if ratio is None:
        return
    if not believable:
        if ask:
            for note in draft.notes:
                print(f'\n{note}')
            draft.notes.clear()
            ask_about(draft, 'precision', ask)
        return
    if 'throughput.scale' in draft.values:
        return
    # A single number for the throughput is usually a guess, so the image is better
    guessed = not isinstance(draft.values['throughput.efficiency'], str)
    if ask_yes_no("Adjust the throughput to match the image?", ask, default=guessed) if ask else guessed:
        draft.set('throughput.scale', round(ratio, 3), 'measured from the image')


def main(argv=None, ask=input):
    """Run the command line program. Returns the exit status."""
    parser = argparse.ArgumentParser(description='Describe a new instrument to goibniu',
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog='Settings for --set:\n' + '\n'.join(
                                         f"  {spec.name}: {spec.label}{f' ({spec.unit})' if spec.unit else ''}"
                                         for spec in FIELDS.values()))
    parser.add_argument('name', help='Short name for the instrument, used as --instrument NAME')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--fits', metavar='IMAGE', help='Start from an image taken with the instrument')
    source.add_argument('--manual', action='store_true', help='Enter everything by hand')
    parser.add_argument('--extension', help='Name or number of the image extension to use')
    parser.add_argument('--bad-pixel-map', metavar='FILE', help='Bad pixel map for the same size of image')
    parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', dest='settings',
                        help='Give a setting, instead of reading or being asked for it. Can be repeated')
    parser.add_argument('--position', nargs=2, type=float, metavar=('RA', 'DEC'),
                        help='Where the image points (degrees), if its header does not say')
    parser.add_argument('--solve', choices=('auto', 'always', 'never'), default='auto',
                        help='Whether to plate-solve the image (default: only if its header has no good solution)')
    parser.add_argument('--no-image-check', action='store_true',
                        help='Do not compare the brightness of stars in the image with predictions')
    parser.add_argument('--yes', action='store_true',
                        help='Do not ask questions. Fails if anything essential is missing')
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing profile of the same name')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format='%(message)s')
    path = profile_path(args.name)
    if path.exists() and not args.overwrite:
        print(f"Error: {path} already exists. Use --overwrite to replace it.", file=sys.stderr)
        return 1
    settings = args.settings + ([f'detector.bad_pixel_map={args.bad_pixel_map}'] if args.bad_pixel_map else [])
    ask = None if args.yes else ask

    try:
        draft = build_profile(path.stem, args.fits, args.extension, settings, args.position, args.solve, ask,
                              not args.no_image_check)
        print_summary(draft, path.stem)
        for note in draft.notes:
            print(f'\nNote: {note}')
        if draft.doubts:
            print('\nSettings marked (?) have not been confirmed:')
            for setting, doubt in draft.doubts.items():
                print(f'  - {setting}: {doubt}')
        if ask and not ask_yes_no(f"\nSave to {path}?", ask, default=True):
            print("Nothing was saved. Use --set NAME=VALUE to change a setting.")
            return 1
        save_profile(draft.to_profile(path.stem), path, args.overwrite)
    except SetupError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nNothing was saved.", file=sys.stderr)
        return 1

    print(f"\nSaved to {path}\nUse it with:\n"
          f"  python src/predict_target_precision.py --instrument {args.name} --target GAIA_DR2_ID --optimize")
    return 0


if __name__ == '__main__':
    sys.exit(main())
