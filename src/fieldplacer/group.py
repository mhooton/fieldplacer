"""
Finds the best place on the detector for several targets at once.

Every pointing that puts a target on the detector is compared. Each of these only decides between
pointings that are equal in all of those before it:

1. The most targets observed cleanly: on the detector, with no bad pixels in their apertures, not too
   bright for the exposure time, and with a high enough signal-to-noise ratio, if the user gave one.
2. The most targets on the detector that do not saturate. One with a bad pixel may still give useful
   data, if the pixel can be corrected or recovers, but one off the detector never will.
3. The longest exposure time, if it is being chosen to suit the most targets.
4. The fewest targets with bad pixels, then the least light on those pixels.
5. The lowest noise from comparison stars, unless they are not being used.
6. The largest distance from a bad pixel or edge, for the target closest to one.

Targets can be given weights, so that one counts for more than another.

If the telescope moves between exposures (dithers), a target at one position of the pattern counts as one
observation, and these rules compare observations instead of targets.
"""
import json
import logging
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .bad_pixel_handling import BadPixels
from .blends import find_blended_stars_of_group, star_width
from .comparison_star_selection import aperture_on_detector, magnitude_limits
from .coordinate_utils import find_detector_centers, offset_to_sky, propagate_to_now, sky_to_offset, star_pixels
from .dither import dither_pattern, separations
from .gaia_queries import catalogue_name, get_group_properties, get_stars_around
from .names import find_stars, use_names
from .noise_model import MphotNoise
from .paths import short_path
from .target_lists import find_list, read_rows
from .utils import GaiaID, create_run_directory, describe_target, safe_name, target_name

logger = logging.getLogger(__name__)

EXPOSURE_RULES = ('brightest', 'most')

# The targets can be spread over this many times the detector's size
LARGEST_SPREAD = 10
# Numbers of pointings, and of pointings times targets, to work on at once
MANY_POINTINGS = 500_000
CHUNK = 2_000_000
# Compare the comparison stars of at most this many equally good pointings
MOST_COMPARED = 200_000
# Pointings with less difference than this in noise (as a fraction, or in magnitudes), or in the
# fraction of light on bad pixels, are equally good
TOLERANCE = 0.01

CLEAN, BAD_PIXELS, LOW_SNR, TOO_BRIGHT, OFF = 'clean', 'bad pixels', 'SNR too low', 'too bright', 'off the detector'
PARTLY_CLEAN = 'partly clean'  # only at some positions of a dither


# --- The list of targets ---

def read_group(arguments, config=None):
    """
    Read the targets of a group, and find the Gaia IDs of any that are given by name.

    Args:
        arguments: Names or Gaia IDs, or a single path to a file. The formats that it can have are
                   described in target_lists.py.
        config: Configuration dictionary. The names are put in it, to label the results with.

    Returns:
        name: For the results: the name of the file, or the first target
        targets: Dictionary of Gaia source_id: weight, in the order given

    Raises:
        FileNotFoundError, ValueError: With a message suitable for showing to the user
    """
    files = [argument for argument in arguments if _is_path(argument)]
    if files and len(arguments) > 1:
        raise ValueError(f"Give either names and Gaia IDs, or one file: {' '.join(map(str, arguments))}")
    if files:
        path = find_list(files[0])
        name, rows = path.stem, read_rows(path)
    else:
        name, rows = str(arguments[0]), [(str(argument), None) for argument in arguments]
    if not rows:
        raise ValueError(f"No targets found in {arguments[0]}")

    weights = []
    for target, weight in rows:
        try:
            weights.append(float(weight or 1))
        except ValueError:
            weights.append(np.nan)
        if not 0 < weights[-1] < np.inf:
            raise ValueError(f"Expected a name or Gaia ID, then optionally a weight greater than 0, but found: "
                             f"{target} {weight}")

    stars = find_stars([target for target, _ in rows], (config or {}).get('use_local_db', True))
    problems = [star.problem for star in stars if star.problem]
    if problems:
        if not files and any(argument.isalpha() or len(argument) < 9 and argument.isdigit() for argument in arguments):
            problems.append('Names with spaces need quotes, such as --group "GJ 1214" "GJ 3473"')
        raise ValueError('\n'.join(problems))
    targets, seen = {}, {}
    for star, weight in zip(stars, weights):
        if star.gaia_id in targets:
            both = f"{seen[star.gaia_id]} and {star.asked}"
            raise ValueError(f"Target {star.asked} is in the list twice" if seen[star.gaia_id] == star.asked else
                             f"{both} are the same star, {star.gaia_id.full}")
        targets[star.gaia_id], seen[star.gaia_id] = weight, star.asked
        if star.name:
            logger.info(star.describe())
    if config is not None:
        use_names(stars, config)
    return name, targets


def _is_path(argument):
    """Check whether the user means a file, even if it does not exist, rather than a name."""
    path = Path(argument).expanduser()
    return path.is_file() or path.suffix.casefold() in ('.txt', '.csv', '.dat', '.tsv', '.md', '.list')


# --- Exposure times ---

@dataclass
class Exposures:
    """
    The exposure times to choose from, shortest first, and what each means for the targets.

    The arrays have a row for each exposure time and a column for each target. Without a noise model there
    is a single row, and the times, fill and snr are NaN.
    """
    times: np.ndarray  # seconds
    set_by: list  # index of the target that each time suits, or None if the user gave it
    fill: np.ndarray  # level of the target's brightest pixel, as a fraction of where it saturates
    snr: np.ndarray  # signal-to-noise ratio of each target alone, in bin_minutes
    good: np.ndarray  # True if the target is not too bright, and reaches the SNR that the user needs
    too_bright: np.ndarray
    budgets: list  # sources of noise, to calculate that of other stars from
    reference_rate: float = np.nan  # of the star that the budgets are for

    def repeat(self, n):
        """Repeat the targets n times, with a column for each target at each position of a dither."""
        return replace(self, **{name: np.tile(getattr(self, name), (1, n))
                                for name in ('fill', 'snr', 'good', 'too_bright')})


def plan_exposures(noise, rates, rule='brightest', snr_needed=None):
    """
    Work out the exposure times worth considering for a group.

    The noise always falls with longer exposures, until a star saturates. So the best exposure time for any
    set of targets is the one that suits the brightest of them, and no others need to be tested.

    Args:
        noise: MphotNoise, or None to ignore exposure times
        rates: Electrons per second from each target
        rule: 'brightest' or 'most', for both of which this returns a time for each target, or a fixed time (s)
        snr_needed: Signal-to-noise ratio that a target needs, or None

    Returns:
        Exposures
    """
    if noise is None:
        unknown, yes = np.full((1, len(rates)), np.nan), np.ones((1, len(rates)), bool)
        return Exposures(np.array([np.nan]), [None], unknown, unknown, yes, ~yes, [None])

    saturation, suited = np.asarray(noise.saturation_time(rates)), np.asarray(noise.best_exposure_time(rates))
    if rule in EXPOSURE_RULES:
        possible = [int(i) for i in np.argsort(-rates, kind='stable') if suited[i] < saturation[i]]
        if not possible:
            raise ValueError("Every target would saturate, even in the shortest exposure that the instrument allows")
        # Faint targets can share the longest exposure time allowed. Keep the brightest of them.
        set_by = [i for n, i in enumerate(possible) if n == 0 or suited[i] > suited[possible[n - 1]]]
        times = suited[set_by]
        too_bright = (times[:, None] > suited * (1 + 1e-9)) | (suited >= saturation)
    else:
        set_by, times = [None], np.array([float(rule)])
        too_bright = times[:, None] >= saturation

    reference = float(np.median(rates))
    budgets = [noise.star(reference, float(time))[0] for time in times]
    snr = np.array([1 / noise.other_stars(rates, reference, budget) for budget in budgets])
    good = ~too_bright if snr_needed is None else ~too_bright & (snr >= snr_needed)
    return Exposures(times, set_by, times[:, None] / saturation, snr, good, too_bright, budgets, reference)


# --- The search ---

class Search:
    """
    The targets, and what happens to them at any pointing.

    Arrays of observations have a row for each pointing. They have a column for each target at the first
    position of the dither, then at the second, and so on. Without a dither, there is only one position.
    """

    def __init__(self, ra, dec, weights, exposures, config, bad_pixel_map, every_time=False, dither=None):
        """
        Args:
            ra, dec: Current positions of the targets (degrees)
            weights: How much each target counts
            exposures: Exposures
            config: Configuration dictionary
            bad_pixel_map: 2D boolean array where True = bad pixel
            every_time: Compare every exposure time at each pointing. Otherwise, the only one considered is
                        that which suits the brightest target on the detector.
            dither: How far the targets move from their first position, from dither_pattern
        """
        self.ra, self.dec = np.asarray(ra, float), np.asarray(dec, float)
        self.dither = np.zeros((1, 2)) if dither is None else np.asarray(dither, float)
        self.weights = np.tile(np.asarray(weights, float), len(self.dither))
        self.exposures, self.config, self.every_time = exposures.repeat(len(self.dither)), config, every_time
        self.bad_pixels = BadPixels(bad_pixel_map)
        detector = config['detector']
        self.width, self.height = detector['width_pixels'], detector['height_pixels']
        self.padding, self.radius = detector['edge_padding_pixels'], config['aperture']['radius_pixels']
        self.step = config['optimization']['grid_spacing_pixels']

        # A pointing is given by the pixel that the middle of the group falls on, which can be off the detector
        vectors = _unit_vectors(self.ra, self.dec)
        middle = vectors.mean(axis=0)
        self.middle_ra = float(np.degrees(np.arctan2(middle[1], middle[0])) % 360)
        self.middle_dec = float(np.degrees(np.arctan2(middle[2], np.hypot(*middle[:2]))))
        distance = np.degrees(np.arccos(np.clip(vectors @ middle / np.linalg.norm(middle), -1, 1))).max()
        size = np.hypot(self.width, self.height) * detector['pixel_scale_arcsec'] / 3600
        if len(self.ra) > 1 and 2 * distance > LARGEST_SPREAD * size:
            raise ValueError(f"The targets are spread over {2 * distance:.3g} degrees, but the detector only covers "
                             f"{size:.2g} degrees from corner to corner. Split them into smaller groups")
        x, y = star_pixels(self.ra, self.dec, self.middle_ra, self.middle_dec, config)
        self.offsets = np.array([np.add.outer(moves, offsets).ravel() for moves, offsets in
                                 zip(self.dither.T, (x - self.width / 2, y - self.height / 2))])

    def centers(self, x, y, position=0):
        """
        Get where the detector centre points when the middle of the group is at the given pixels.

        Args:
            x, y: Arrays of pixels at the first position of the dither
            position: Index of the position of the dither to get this for
        """
        dx, dy = self.dither[position]
        return find_detector_centers(self.middle_ra, self.middle_dec, x + dx, y + dy, self.config)

    def pixels(self, x, y):
        """Get the pixels that the targets fall on: two arrays of observations. x and y are as for centers."""
        found = []
        for position in range(len(self.dither)):
            centers = self.centers(x, y, position)
            found += [star_pixels(ra, dec, *centers, self.config) for ra, dec in zip(self.ra, self.dec)]
        return tuple(np.column_stack(axis) for axis in zip(*found))

    def chunks(self, x, y):
        """
        Go through many pointings without using too much memory.

        Args:
            x, y: Arrays of pixels to put the middle of the group on

        Yields:
            part: Indices of some of the pointings
            px, py: Pixels that the targets fall on at each of them
            on: Which targets are on the detector
        """
        for part in np.array_split(np.arange(len(x)), len(x) * len(self.weights) // CHUNK + 1):
            px, py = self.pixels(x[part], y[part])
            yield part, px, py, self.on_detector(px, py)

    def on_detector(self, x, y, margin=0.0):
        """Check which apertures are on the detector, and not too close to an edge."""
        return aperture_on_detector(x, y, self.radius, self.width, self.height, self.padding - margin)

    def clean(self, x, y, on):
        """Check which apertures are on the detector and have no bad pixels."""
        clean = np.zeros(x.shape, bool)
        clean[on] = self.bad_pixels.clean(x[on], y[on], self.radius)
        return clean

    def grid(self):
        """Get every pointing to test, as two arrays of pixels. At least one target is on the detector at most of them."""
        margin = self.radius + self.padding
        axes = [np.arange(margin - offsets.max(), size - margin - offsets.min(), self.step)
                for offsets, size in zip(self.offsets, (self.width, self.height))]
        if len(axes[0]) * len(axes[1]) <= MANY_POINTINGS:
            return tuple(axis.ravel() for axis in np.meshgrid(*axes, indexing='ij'))
        return self._promising(*axes)

    def _promising(self, x_axis, y_axis):
        """Leave out blocks of pointings where too few targets could be on the detector to be the best."""
        n = max(2, int(min(self.width, self.height) / 20 / self.step))  # pointings along each side of a block
        starts = [np.arange(0, len(axis), n) for axis in (x_axis, y_axis)]
        blocks = [block.ravel() for block in np.meshgrid(*starts, indexing='ij')]
        x, y = (axis[np.minimum(block + n // 2, len(axis) - 1)] for axis, block in zip((x_axis, y_axis), blocks))

        # How far a target can be, at any pointing in a block, from where it is at the middle of the block. North
        # turns as the detector moves, so this is more for targets far from the middle of the group.
        half = (n // 2 + 1) * self.step
        per_pixel = np.radians(self.config['detector']['pixel_scale_arcsec'] / 3600)
        turn = 1.5 * half * per_pixel * abs(np.tan(np.radians(self.middle_dec)))
        reach = half + turn * np.hypot(*self.offsets).max() + 2

        most, least = [], 0.0
        for _, px, py, on in self.chunks(x, y):
            # Near a pole, some pointings in a block can be reachable even if its middle is not
            near = self.on_detector(px, py, reach) | np.isnan(px)
            most.append(((near * self.weights) @ self.exposures.good.T).max(axis=1))
            counts = (self.clean(px, py, on) * self.weights) @ self.exposures.good.T
            least = max(least, np.where(self._allowed(on), counts, 0).max())
        keep = np.concatenate(most) >= least - 1e-6
        within = [index.ravel() for index in np.meshgrid(np.arange(n), np.arange(n), indexing='ij')]
        i, j = ((block[keep][:, None] + index).ravel() for block, index in zip(blocks, within))
        inside = (i < len(x_axis)) & (j < len(y_axis))
        return x_axis[i[inside]], y_axis[j[inside]]

    def _allowed(self, on):
        """Get which exposure times can be used at each pointing: an array with a column for each time."""
        times = self.exposures.times
        if self.every_time or len(times) == 1:
            return np.ones((len(on), len(times)), bool)
        # The first time that any target on the detector is not too bright for is set by the brightest of them
        best = np.array([np.flatnonzero(~bright)[-1] if not bright.all() else len(times)
                         for bright in self.exposures.too_bright.T])
        first = np.where(on, best, len(times)).min(axis=1)
        return np.arange(len(times)) == first[:, None]

    def most_targets(self, x, y):
        """
        Find the pointings and exposure times that are best by rules 1 to 3.

        Args:
            x, y: Arrays of pixels to put the middle of the group on

        Returns:
            x, y: Those that are best
            time: Index of the exposure time for each
        """
        saturated = self.exposures.fill >= 1
        best, kept = None, []
        for part, px, py, on in self.chunks(x, y):
            counts = np.round((self.clean(px, py, on) * self.weights) @ self.exposures.good.T, 6)
            usable = np.round((on * self.weights) @ ~saturated.T, 6)
            row, time = np.nonzero(self._allowed(on) & (usable > 0))
            if len(row) == 0:
                continue
            length = self.exposures.times[time] if self.every_time else np.zeros(len(time))
            scores = np.column_stack([counts[row, time], usable[row, time], length])
            same = np.ones(len(scores), bool)
            for column in range(3):  # narrow down by each rule in turn
                same &= scores[:, column] == scores[same, column].max()
            winner = tuple(scores[same][0])
            if best is None or winner > best:
                best, kept = winner, []
            if winner == best:
                kept.append((part[row[same]], time[same]))
        if best is None:
            raise ValueError("No pointing puts any of the targets on the detector without saturating")
        index, time = (np.concatenate(values) for values in zip(*kept))
        return x[index], y[index], time

    def light_on_bad_pixels(self, x, y, on, clean):
        """Estimate the fraction of each target's light that falls on bad pixels. It is 0 for targets off the detector."""
        light, dirty = np.zeros(x.shape), on & ~clean
        fwhm = star_width(self.config) / self.config['detector']['pixel_scale_arcsec']
        light[dirty] = self.bad_pixels.light(x[dirty], y[dirty], self.radius, fwhm)
        return light

    def room(self, x, y):
        """Get the distance from each target to the nearest bad pixel or edge, as distance_to_nearest_hazard does."""
        edge = np.minimum(np.minimum(x, self.width - x), np.minimum(y, self.height - y)) - self.padding
        return np.minimum(edge, self.bad_pixels.distance(x.ravel(), y.ravel()).reshape(x.shape))


def _unit_vectors(ra, dec):
    """Convert positions on the sky to vectors, which can be averaged anywhere on it."""
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


# --- Comparison stars ---

class ComparisonStars:
    """The stars that could be compared with the targets, and the noise they add at any pointing."""

    def __init__(self, stars, target_mags, search, noise, exposures):
        """
        Args:
            stars: Table of stars with ra, dec, mag and teff_val, sorted by magnitude, without the targets
            target_mags: Magnitude of each target, in the same band
            search: Search
            noise: MphotNoise, or None to compare only the brightness of the stars
            exposures: Exposures
        """
        self.search, self.exposures = search, exposures
        self.ids = np.asarray(stars['source_id'])
        self.ra, self.dec = (np.asarray(stars[name], dtype=float) for name in ('ra', 'dec'))
        mags = np.asarray(stars['mag'], dtype=float)
        self.mags = mags
        self.most = search.config['comparison_star_limits']['max_stars']
        # The same limits as stars_in_magnitude_range
        limits = [magnitude_limits(mag, search.config) for mag in target_mags]
        self.candidates = [np.flatnonzero((mags > brightest) & (mags < faintest)) for brightest, faintest in limits]
        if noise is None:
            self.rates, self.noises = 10 ** (-0.4 * mags), np.zeros((1, len(mags)))
            self.saturated = np.zeros((1, len(mags)), bool)
        else:
            self.rates = noise.rates(stars['mag'], stars['teff_val'])
            self.noises = np.array([noise.other_stars(self.rates, exposures.reference_rate, budget)
                                    for budget in exposures.budgets])
            self.saturated = exposures.times[:, None] >= np.asarray(noise.saturation_time(self.rates))
        # Pairs that could overlap. Their exact separations are checked at each pointing.
        self.reach = 2 * search.radius
        x, y = star_pixels(self.ra, self.dec, search.middle_ra, search.middle_dec, search.config)
        self.near = [np.flatnonzero(np.hypot(x[:j] - x[j], y[:j] - y[j]) < self.reach + 5) for j in range(len(x))]

    def choose(self, centers, time, target_x, target_y):
        """
        Choose comparison stars for every target, in the same way as select_comparison_stars.

        Args:
            centers: Where the detector centre points: arrays of RA and Dec (degrees)
            time: Index of the exposure time, the same for all of these pointings
            target_x, target_y: Pixels that the targets fall on, with a row for each pointing

        Returns:
            number: Of comparison stars for each target, with a row for each pointing
            score: Fractional noise of each target's comparison stars together, or their combined magnitude
                   without a noise model. Infinite if there are none.
            chosen: For each target, a dictionary of index of star: which pointings it is used at
        """
        shape = target_x.shape
        number, flux, variance = np.zeros(shape, int), np.zeros(shape), np.zeros(shape)
        places, chosen = {}, []

        def place(j):
            if j not in places:
                x, y = star_pixels(self.ra[j], self.dec[j], *centers, self.search.config)
                places[j] = x, y, self.search.clean(x, y, self.search.on_detector(x, y))
            return places[j]

        for i, candidates in enumerate(self.candidates):
            used = {}
            for j in candidates:
                if (number[:, i] >= self.most).all():
                    break
                if self.saturated[time, j]:
                    continue
                x, y, usable = place(j)
                use = usable & (number[:, i] < self.most)
                use &= np.hypot(x - target_x[:, i], y - target_y[:, i]) >= self.reach
                for k in self.near[j]:
                    if k in used:
                        use &= ~(used[k] & (np.hypot(x - place(k)[0], y - place(k)[1]) < self.reach))
                used[j] = use
                number[:, i] += use
                flux[:, i] += use * self.rates[j]
                variance[:, i] += use * (self.rates[j] * self.noises[time, j]) ** 2
            chosen.append(used)

        with np.errstate(divide='ignore', invalid='ignore'):
            score = -2.5 * np.log10(flux) if np.isnan(self.exposures.times[0]) else np.sqrt(variance) / flux
        return number, np.where(number > 0, score, np.inf), chosen


def _quietest(comparisons, search, x, y, time):
    """
    Find the pointings where comparison stars add the least noise (rule 5).

    Args:
        comparisons: ComparisonStars
        search: Search
        x, y: Arrays of pixels that the middle of the group is on
        time: Index of the exposure time for each pointing

    Returns:
        Indices of the best pointings
    """
    scores = np.full((len(x), 2), np.inf)  # weight of targets with no comparison stars, then the noise
    for t in np.unique(time):
        rows = np.flatnonzero(time == t)
        for part, px, py, on in search.chunks(x[rows], y[rows]):
            centers = search.centers(x[rows[part]], y[rows[part]])
            counted = search.clean(px, py, on) & search.exposures.good[t]
            number, noise, _ = comparisons.choose(centers, t, px, py)
            weights = search.weights * (counted & (number > 0))
            total = weights.sum(axis=1)
            if not np.isnan(search.exposures.times[0]):
                # The increase in the noise of each target, so that the faint ones do not dominate
                noise = np.hypot(1, noise * search.exposures.snr[t]) - 1
            scores[rows[part], 0] = np.round((search.weights * (counted & (number == 0))).sum(axis=1), 6)
            mean = np.sum(np.where(weights > 0, noise, 0) * weights, axis=1) / np.where(total > 0, total, 1)
            scores[rows[part], 1] = np.where(total > 0, mean, np.inf)
    best = scores[:, 0] == scores[:, 0].min()
    return np.flatnonzero(best & (scores[:, 1] <= scores[best, 1].min() + TOLERANCE))


# --- Putting it together ---

def optimize_group(targets, config, bad_pixel_map, absolute=False, exposure=None, snr_needed=None, dither=None,
                   dither_step=None):
    """
    Find the best pointing for several targets.

    Args:
        targets: Dictionary of Gaia source_id: weight, from read_group
        config: Configuration dictionary
        bad_pixel_map: 2D boolean array where True = bad pixel
        absolute: Do not use comparison stars
        exposure: 'brightest', 'most' or an exposure time (s). Default: the fixed time in the
                  instrument's profile, or else 'brightest'
        snr_needed: Signal-to-noise ratio that a target needs in bin_minutes to be counted
        dither: Number of positions to move the telescope between, or None for one. This needs absolute.
        dither_step: Smallest distance between two of them (arcsec). Default: as for dither_pattern

    Returns:
        Dictionary of results, with one for each target in 'targets'
    """
    if dither and not absolute:
        raise ValueError("Comparison stars are not chosen for a dither, so it needs --absolute")
    pattern = dither_pattern(dither, config, dither_step) if dither else np.zeros((1, 2))
    use_local_db = config.get('use_local_db', True)
    noise = MphotNoise(config) if config['precision_model'] == 'mphot' else None
    if noise is None and (exposure is not None or snr_needed is not None):
        raise ValueError("Exposure times and signal-to-noise ratios need the mphot precision model")
    if exposure is None:
        exposure = (noise.exposure.get('time_s') if noise else None) or 'brightest'
    if exposure == 'most' and snr_needed is None:
        raise ValueError("Give the signal-to-noise ratio that targets need, to choose the exposure time for most of them")

    logger.info(f"\n=== Finding the Best Pointing for {len(targets)} Target{'s' if len(targets) > 1 else ''} ===")
    ids, weights = [GaiaID(gaia_id) for gaia_id in targets], np.array(list(targets.values()))
    properties = get_group_properties(ids, config, use_local_db)
    _check_different(ids, properties, config)
    ra, dec = (np.array(axis) for axis in zip(*(propagate_to_now(target) for target in properties)))
    mags, teffs = (np.array([target[key] for target in properties], dtype=float) for key in ('mag', 'teff_val'))

    rates = noise.rates(mags, teffs) if noise else np.ones(len(ids))
    exposures = plan_exposures(noise, rates, exposure, snr_needed)
    search = Search(ra, dec, weights, exposures, config, bad_pixel_map, exposure == 'most', pattern)
    bin_minutes = float(noise.exposure['bin_minutes']) if noise else None
    if noise:
        _show_exposures(exposures, [target_name(i, config) or str(i) for i in ids], snr_needed, bin_minutes)

    x, y = search.grid()
    logger.info(f"\nTesting {len(x)} {f'places for the dither of {dither} positions' if dither else 'pointings'} "
                f"(spacing={search.step} pixels)...")
    x, y, time = search.most_targets(x, y)
    logger.info(f"{'Places' if dither else 'Pointings'} with the most targets: {len(x)}")
    if len(x) > MOST_COMPARED:
        keep = np.arange(0, len(x), int(np.ceil(len(x) / MOST_COMPARED)))
        x, y, time = x[keep], y[keep], time[keep]

    def keep_best(keep):
        return x[keep], y[keep], time[keep]

    # Rule 4. Targets that saturate do not matter.
    affected, lost = np.zeros(len(x)), np.zeros(len(x))
    for part, px, py, on in search.chunks(x, y):
        clean = search.clean(px, py, on)
        matters = search.weights * (search.exposures.fill[time[part]] < 1 if noise else np.ones(px.shape))
        affected[part] = np.round((matters * (on & ~clean)).sum(axis=1), 6)
        lost[part] = (matters * search.light_on_bad_pixels(px, py, on, clean)).sum(axis=1)
    fewest = affected == affected.min()
    x, y, time = keep_best(fewest & (lost <= lost[fewest].min() + TOLERANCE))

    comparisons = None
    if not absolute:
        stars = _find_stars(search, x, y, mags, [target['source_id'] for target in properties], config, use_local_db)
        logger.info(f"Potential comparison stars: {len(stars)}")
        comparisons = ComparisonStars(stars, mags, search, noise, exposures)
        x, y, time = keep_best(_quietest(comparisons, search, x, y, time))

    # Of those that are still equal, the safest
    px, py = search.pixels(x, y)
    on = search.on_detector(px, py)
    counted = search.clean(px, py, on) & search.exposures.good[time]
    counted = np.where(counted.any(axis=1)[:, None], counted, on)
    room = np.where(counted, search.room(px, py), np.inf).min(axis=1)
    best = int(np.argmax(room))
    logger.info(f"Equally good {'places' if dither else 'pointings'}, of which this is the safest: {len(x)}")

    result = _describe(search, exposures, comparisons, noise, x[[best]], y[[best]], int(time[best]), ids, properties)
    result.update({
        'distance_to_hazard': float(room[best]),
        'absolute': bool(absolute),
        'exposure_rule': exposure if exposure in EXPOSURE_RULES else 'fixed',
        'snr_needed': snr_needed,
        'bin_minutes': bin_minutes,
        'instrument': config['instrument'], 'precision_model': config['precision_model'], 'band': config['band'],
        'rotate_deg': config['rotate_deg'],
        'catalogue': catalogue_name(use_local_db),
        'bad_pixel_map': short_path(config['detector']['bad_pixel_map_path']),
        'reference_image': short_path(config.get('reference_image')),
    })
    logger.info("Checking for other stars in the targets' apertures...")
    for star, blended in zip(result['targets'], find_blended_stars_of_group(ids, properties, config)):
        star['blended_stars'] = blended
    _show_result(result, config)
    return result


def _check_different(ids, properties, config):
    """Check that no two targets are the same star, which is possible if their IDs are from different Gaia releases."""
    seen = {}
    for gaia_id, target in zip(ids, properties):
        other = seen.setdefault(target['source_id'], gaia_id)
        if other != gaia_id and target['source_id'] is not None:
            raise ValueError(f"{describe_target(other, config)} and {describe_target(gaia_id, config)} are the same star")


def _find_stars(search, x, y, target_mags, target_ids, config, use_local_db):
    """Get the stars that can be on the detector at any of the pointings, leaving out the targets."""
    east, north = sky_to_offset(*search.centers(x, y), search.middle_ra, search.middle_dec)
    middle = [(np.nanmin(axis) + np.nanmax(axis)) / 2 for axis in (east, north)]
    ra, dec = offset_to_sky(*middle, search.middle_ra, search.middle_dec)
    half = []
    for axis, center, side in zip((east, north), middle, ('width', 'height')):
        moves = np.nanmax(np.abs(axis - center))
        # The search allows for north turning close to a pole if the detector stays in the middle half of the box
        half.append(max(moves + config['field_of_view'][f'{side}_arcmin'] / 120, 2 * moves) * 1.01)
    faintest = max(magnitude_limits(mag, config)[1] for mag in target_mags)
    try:
        stars = get_stars_around(float(ra), float(dec), *half, config, use_local_db, max_mag=faintest)
    except ValueError as error:
        raise ValueError(f"{error}. Use --absolute if you do not need them") from error
    return stars[~np.isin(np.asarray(stars['source_id']), [star for star in target_ids if star is not None])]


def _describe(search, exposures, comparisons, noise, x, y, time, ids, properties):
    """Build the results for the chosen pointing, which is given as arrays with a single value."""
    centers = search.centers(x, y)
    px, py = search.pixels(x, y)
    on = search.on_detector(px, py)
    clean = search.clean(px, py, on)
    if comparisons:
        number, score, chosen = comparisons.choose(centers, time, px, py)
    # From here, a row for each position of the dither and a column for each target
    px, py, on, clean, light, room = (values.reshape(-1, len(ids)) for values in (
        px, py, on, clean, search.light_on_bad_pixels(px, py, on, clean), search.room(px, py)))

    stars, statuses = [], []
    for i, (gaia_id, target) in enumerate(zip(ids, properties)):
        statuses.append([_status(on[k, i], clean[k, i], exposures.too_bright[time, i], exposures.good[time, i])
                         for k in range(len(on))])
        status, seen = _overall(statuses[i]), on[:, i]
        star = {
            'name': target_name(gaia_id, search.config), 'gaia_id': int(gaia_id),
            'gaia_release': gaia_id.release,
            'weight': float(search.weights[i]), 'status': status,
            'x': float(px[0, i]), 'y': float(py[0, i]),
            'ra': float(search.ra[i]), 'dec': float(search.dec[i]),
            'mag': float(target['mag']), 'teff': float(target['teff_val']),
            'distance_to_hazard': float(room[seen, i].min()) if seen.any() else None,
            'light_on_bad_pixels': round(float(light[seen, i].max()), 4) if seen.any() else None,
        }
        if noise:
            # What mphot predicts for a star that saturates means nothing
            star.update({'snr': None if status == TOO_BRIGHT else float(exposures.snr[time, i]),
                         'fill': float(exposures.fill[time, i])})
        if comparisons:
            used = on[0, i] and number[0, i] > 0
            star.update({
                'n_comparison_stars': int(number[0, i]) if on[0, i] else 0,
                'comparison_star_ids': [int(comparisons.ids[j]) for j, use in chosen[i].items() if use[0]]
                if used else [],
                # As for a single target: the noise of the target and its comparison stars together
                'precision': float(np.hypot(1 / exposures.snr[time, i], score[0, i]))
                if used and noise and status != TOO_BRIGHT else None,
                'combined_mag': float(-2.5 * np.log10(sum(
                    10 ** (-0.4 * comparisons.mags[j]) for j, use in chosen[i].items() if use[0]))) if used else None,
            })
        stars.append(star)

    result = {
        'detector_center_ra': float(centers[0][0]), 'detector_center_dec': float(centers[1][0]),
        'n_targets': len(ids), 'n_clean': sum(star['status'] == CLEAN for star in stars),
        'n_on_detector': int(on.all(axis=0).sum()), 'targets': stars,
        'exposure_time_s': None, 'exposure_set_by': None,
    }
    if noise:
        set_by = exposures.set_by[time]
        result.update({
            'exposure_time_s': float(exposures.times[time]),
            'exposure_set_by': None if set_by is None else int(ids[set_by]),
            'exposure_choices': [
                {'exposure_time_s': float(exposures.times[t]),
                 'set_by': None if exposures.set_by[t] is None else int(ids[exposures.set_by[t]]),
                 'too_bright': [int(ids[i]) for i in np.flatnonzero(exposures.too_bright[t])],
                 'snr': {str(ids[i]): round(float(exposures.snr[t, i]), 1)
                         for i in np.flatnonzero(~exposures.too_bright[t])}}
                for t in range(len(exposures.times))],
        })
    if len(search.dither) > 1:
        positions = []
        for k in range(len(search.dither)):
            ra, dec = (float(axis[0]) for axis in search.centers(x, y, k))
            east, north = sky_to_offset(ra, dec, result['detector_center_ra'], result['detector_center_dec'])
            positions.append({
                'detector_center_ra': ra, 'detector_center_dec': dec,
                # Adding 0 turns -0.0 into 0.0
                'telescope_east_arcsec': round(float(east) * 3600, 2) + 0.0,
                'telescope_north_arcsec': round(float(north) * 3600, 2) + 0.0,
                'targets': [{'gaia_id': int(gaia_id), 'x': float(px[k, i]), 'y': float(py[k, i]),
                             'status': statuses[i][k]} for i, gaia_id in enumerate(ids)],
            })
        result['dither'] = {
            'n_positions': len(positions),
            'step_arcsec': round(float(separations(search.dither).min())
                                 * search.config['detector']['pixel_scale_arcsec'], 2),
            'n_observations': len(positions) * len(ids),
            'n_clean_observations': sum(status == CLEAN for target in statuses for status in target),
            # The first target that is always on the detector, for an observer to check the positions with
            'target_followed': int(next((gaia_id for gaia_id, seen in zip(ids, on.all(axis=0)) if seen), ids[0])),
            'positions': positions,
        }
    return result


def _status(on, clean, too_bright, good):
    """Describe what happens to a target at one position."""
    if not on:
        return OFF
    if too_bright:
        return TOO_BRIGHT
    if not clean:
        return BAD_PIXELS
    return CLEAN if good else LOW_SNR


def _overall(statuses):
    """Summarise what happens to a target over a dither."""
    if CLEAN in statuses:
        return CLEAN if set(statuses) == {CLEAN} else PARTLY_CLEAN
    return next(status for status in (TOO_BRIGHT, LOW_SNR, BAD_PIXELS, OFF) if status in statuses)


# --- Messages and files ---

def _show_exposures(exposures, names, snr_needed, bin_minutes):
    """Show what each exposure time would mean for the targets, wherever they are on the detector."""
    logger.info(f"\n--- Exposure Times (SNR in {bin_minutes:g} min) ---")
    width = max(20, *map(len, names))
    logger.info(f"{'Time (s)':>9}  {'Suits target':<{width}}{'Too bright':>11}{'Lowest SNR':>12}{'Highest SNR':>13}"
                + (f"{f'Reach {snr_needed:g}':>14}" if snr_needed else ''))
    for t, time in enumerate(exposures.times):
        usable = exposures.snr[t][~exposures.too_bright[t]]
        low, high = (f"{usable.min():.0f}", f"{usable.max():.0f}") if len(usable) else ('-', '-')
        suits = '(fixed)' if exposures.set_by[t] is None else names[exposures.set_by[t]]
        logger.info(f"{time:>9.3g}  {suits:<{width}}{exposures.too_bright[t].sum():>11}{low:>12}{high:>13}"
                    + (f"{exposures.good[t].sum():>14}" if snr_needed else ''))


def _show_result(result, config):
    """Show the chosen pointing and what happens to each target."""
    dither = result.get('dither')
    names = {star['gaia_id']: star['name'] or str(star['gaia_id']) for star in result['targets']}
    width = max(20, *(len(name) + 2 for name in names.values()))
    logger.info(f"\n=== Best {'Place for the Dither' if dither else 'Pointing'} ===")
    if dither:
        logger.info(f"Targets observed cleanly at every position: {result['n_clean']} of {result['n_targets']}")
        logger.info(f"Clean observations, counting each target at each position: {dither['n_clean_observations']} of "
                    f"{dither['n_observations']}")
        logger.info(f"Smallest distance between two positions: {dither['step_arcsec']:.1f} arcsec")
    else:
        logger.info(f"Detector center: RA={result['detector_center_ra']:.6f}°, "
                    f"Dec={result['detector_center_dec']:.6f}°")
        logger.info(f"Targets observed cleanly: {result['n_clean']} of {result['n_targets']}")
    if result['exposure_time_s'] is not None:
        logger.info(f"Exposure time: {result['exposure_time_s']:.3g} s")
    logger.info(f"Distance from the closest target to a bad pixel or edge: {result['distance_to_hazard']:.1f} pixels\n")
    if dither:
        _show_positions(dither, names[dither['target_followed']])
        spare = result['distance_to_hazard'] - config['aperture']['radius_pixels']
        if dither['n_clean_observations']:
            logger.info(f"For these to stay clean, each must be accurate to {spare:.1f} pixels "
                        f"({spare * config['detector']['pixel_scale_arcsec']:.1f} arcsec).\n")

    has_noise, has_stars = result['exposure_time_s'] is not None, not result['absolute']
    logger.info(f"{'Target' if any(star['name'] for star in result['targets']) else 'Gaia ID':<{width}}{'X':>8}{'Y':>8}{config['band']:>8}" + (f"{'SNR':>8}" if has_noise else '')
                + (f"{'Comp. stars':>13}" if has_stars else '') + (f"{'Precision':>11}" if has_stars and has_noise else '')
                + '  Status')
    for star in result['targets']:
        on = star['status'] != OFF
        line = f"{names[star['gaia_id']]:<{width}}" + (f"{star['x']:>8.1f}{star['y']:>8.1f}" if on else f"{'-':>8}{'-':>8}")
        line += f"{star['mag']:>8.2f}"
        if has_noise:
            line += f"{star['snr']:>8.0f}" if on and star['status'] != TOO_BRIGHT else f"{'-':>8}"
        if has_stars:
            line += f"{star['n_comparison_stars']:>13}"
            if has_noise:
                line += f"{star['precision']:>11.6f}" if star['precision'] is not None else f"{'-':>11}"
        status = star['status']
        problems = _list_problems(dither, star['gaia_id']) if dither else None
        if problems:
            status = problems
        elif star['status'] == BAD_PIXELS:
            status += f" (about {star['light_on_bad_pixels']:.1%} of its light)"
        elif star['status'] == TOO_BRIGHT:
            status += f" (brightest pixel at {star['fill']:.0%} of saturation)"
        logger.info(f"{line}  {status}")

    if has_noise:
        logger.info(f"\nThe SNR is for {result['bin_minutes']:g} min. It does not include errors in the calibration, "
                    f"such as the zero point and flat field.")
    if (dither['n_clean_observations'] if dither else result['n_clean']) == 0:
        logger.warning("WARNING: no target can be observed cleanly. This is the pointing that loses the least.")
    if has_stars:
        alone = [names[star['gaia_id']] for star in result['targets']
                 if star['status'] == CLEAN and star['n_comparison_stars'] == 0]
        if alone:
            logger.warning(f"WARNING: no usable comparison stars for {', '.join(alone)}")
    for star in result['targets']:
        if star['status'] == TOO_BRIGHT and star['fill'] >= 1:
            logger.warning(f"WARNING: target {names[star['gaia_id']]} would fill its brightest pixel to {star['fill']:.1f} "
                           f"times the level where it saturates, which could spoil any targets close to it")
    if config['detector'].get('flips_at_meridian'):
        other_side = 'without --rotate' if config.get('rotate_deg') else 'with --rotate 180'
        logger.warning(f"This mount turns the image by 180 degrees at the meridian, so this pointing is only right "
                       f"on one side of it. Run again {other_side} for the other side.")


def _show_positions(dither, followed):
    """Show where to point for each position of a dither, and the pixels that one of the targets falls on."""
    logger.info(f"--- Positions (X and Y are for target {followed}) ---")
    logger.info(f"{'':>3}{'RA (deg)':>13}{'Dec (deg)':>12}{'East (arcsec)':>15}{'North (arcsec)':>16}{'X':>8}{'Y':>8}"
                f"{'Clean':>7}")
    for number, position in enumerate(dither['positions'], 1):
        target = next(target for target in position['targets'] if target['gaia_id'] == dither['target_followed'])
        logger.info(f"{number:>3}{position['detector_center_ra']:>13.6f}{position['detector_center_dec']:>12.6f}"
                    f"{position['telescope_east_arcsec']:>15.1f}{position['telescope_north_arcsec']:>16.1f}"
                    f"{target['x']:>8.1f}{target['y']:>8.1f}"
                    f"{sum(target['status'] == CLEAN for target in position['targets']):>7}")
    logger.info("RA and Dec are for the detector center. East and north are how far to move the telescope from "
                "position 1.")


def _list_problems(dither, gaia_id):
    """Describe what happens to a target at each position of a dither, or return None if it is always the same."""
    problems = {}
    for number, position in enumerate(dither['positions'], 1):
        status = next(target['status'] for target in position['targets'] if target['gaia_id'] == gaia_id)
        problems.setdefault(status, []).append(str(number))
    if len(problems) == 1:
        return None
    clean = len(problems.pop(CLEAN, []))
    return f"clean at {clean} of {dither['n_positions']} positions (" + '; '.join(
        f"{status} at {', '.join(numbers)}" for status, numbers in problems.items()) + ')'


def run_group(arguments, config, bad_pixel_map, absolute=False, exposure=None, snr_needed=None,
              save_results=False, create_viz=False, output_dir=None, dither=None, dither_step=None):
    """
    Find the best pointing for a group, and save the results.

    Args:
        arguments: As for read_group
        config, bad_pixel_map, absolute, exposure, snr_needed, dither, dither_step: As for optimize_group
        save_results: Save the results to a JSON file
        create_viz: Save a picture of the detector
        output_dir: Directory for the files (if None, creates one)

    Returns:
        Dictionary of results
    """
    name, targets = read_group(arguments, config)
    start = datetime.now()
    result = optimize_group(targets, config, bad_pixel_map, absolute, exposure, snr_needed, dither, dither_step)
    result = {'name': name, 'timestamp': start.isoformat(), **result,
              'processing_time_seconds': (datetime.now() - start).total_seconds()}
    if save_results or create_viz:
        output_dir = create_run_directory(f'group_{safe_name(name)}', output_dir=output_dir, config=config)
    if save_results:
        path = output_dir / f'group_{safe_name(name)}.json'
        path.write_text(json.dumps(result, indent=2) + '\n')
        logger.info(f"\nResults saved to: {path}")
    if create_viz:
        from .visualization import create_group_visualization
        path = output_dir / f'group_{safe_name(name)}.png'
        create_group_visualization(result, config, bad_pixel_map, path)
        logger.info(f"Picture saved to: {path}")
    return result
