"""
Tests for placing several targets at once. The search looks at many pointings together, so most of these
compare it with the simpler code for one target and one position. They need no network, server or Gaia
database. From the top of the repository, run:

    pip install -e ".[image]"
    python -m unittest discover tests
"""
import contextlib
import io
import json
import logging
import sqlite3
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fieldplacer import HEIGHT, TARGET, WIDTH, FieldplacerTestCase
from test_instruments import InstrumentTestCase

from fieldplacer import bad_pixel_handling, blends, coordinate_utils, dither, gaia_queries, group, optimization
from fieldplacer import predict_target_precision
from fieldplacer.bad_pixel_handling import BadPixels
from fieldplacer.comparison_star_selection import select_comparison_stars, stars_in_magnitude_range
from fieldplacer.noise_model import MphotNoise


def no_noise(n):
    """Exposures for n targets when there is no noise model, so only positions matter."""
    return group.plan_exposures(None, np.ones(n))


class TestManyPointings(InstrumentTestCase):

    def test_star_pixels_match_the_wcs(self):
        config = self.load_config()
        for dec in (0.0, -60.0, 88.0, -89.8):
            x, y = np.array([16.0, 500, 1000, -300]), np.array([16.0, 900, 30, 1500])
            centers = coordinate_utils.find_detector_centers(self.ra, dec, x, y, config)
            ra, star_dec = coordinate_utils.offset_to_sky(0.03, -0.02, self.ra, dec)
            found = coordinate_utils.star_pixels(ra, star_dec, *centers, config)
            for i in range(len(x)):
                with self.subTest(dec=dec, x=x[i]):
                    wcs = coordinate_utils.create_wcs(self.ra, dec, x[i], y[i], config)
                    np.testing.assert_allclose((found[0][i], found[1][i]),
                                               coordinate_utils.sky_to_pixel(ra, star_dec, wcs), atol=1e-5)

    def test_unreachable_pointings_have_no_pixels(self):
        config = self.load_config()
        centers = coordinate_utils.find_detector_centers(self.ra, -89.999, np.array([16, WIDTH / 2]),
                                                         np.array([16, HEIGHT / 2]), config)
        x, _ = coordinate_utils.star_pixels(self.ra, -89.999, *centers, config)
        self.assertTrue(np.isnan(x[0]))
        self.assertAlmostEqual(x[1], WIDTH / 2, places=5)

    def test_bad_pixels_match_exact_checks(self):
        rng = np.random.default_rng(3)
        for fraction, radius in ((0, 5), (0.001, 6), (0.01, 3.3), (0.01, 0.5)):
            bad_pixel_map = rng.random((300, 400)) < fraction
            x, y = rng.uniform(15, 385, 3000), rng.uniform(15, 285, 3000)
            bad_pixels = BadPixels(bad_pixel_map)
            expected = [not bad_pixel_handling.aperture_contains_bad_pixels(a, b, radius, bad_pixel_map)
                        for a, b in zip(x, y)]
            self.assertEqual(bad_pixels.clean(x, y, radius).tolist(), expected)
            nearest = [bad_pixel_handling.distance_to_nearest_hazard(a, b, bad_pixel_map, 10**6, 10**6, -10**6)
                       for a, b in zip(x[:50], y[:50])]
            if fraction:
                np.testing.assert_allclose(bad_pixels.distance(x[:50], y[:50]), nearest)

    def test_light_on_bad_pixels(self):
        bad_pixel_map = np.zeros((100, 100), bool)
        bad_pixel_map[50, 50] = bad_pixel_map[20, 24] = True
        light = BadPixels(bad_pixel_map).light(np.array([50.0, 20, 80]), np.array([50.0, 20, 80]), 6, 4.4)
        # Compare with the middle pixel of a finely sampled star
        side = np.arange(-0.5 + 0.005, 0.5, 0.01)
        x, y = np.meshgrid(side, side)
        middle = blends.brightness(np.hypot(x, y), 4.4).mean() / blends.light_in_aperture(0, 6, 4.4)
        self.assertAlmostEqual(light[0], middle, delta=0.001)
        self.assertTrue(0 < light[1] < light[0] / 5)
        self.assertEqual(light[2], 0)

        bad_pixel_map[40:61, 40:61] = True
        self.assertAlmostEqual(BadPixels(bad_pixel_map).light(np.array([50.0]), np.array([50.0]), 6, 4.4)[0], 1, places=1)


class TestSearch(InstrumentTestCase):
    """The detector here is 900 by 500 pixels of 0.6 arcsec, with an aperture of 5 and edges of 10 pixels."""

    def search(self, east, north, weights=None, bad_pixel_map=None, exposures=None, every_time=False, pattern=None,
               **changes):
        """Set up a search for targets at offsets in pixels from the middle of the field."""
        config = self.profile_config(**changes)
        ra, dec = coordinate_utils.offset_to_sky(np.array(east) * 0.6 / 3600, np.array(north) * 0.6 / 3600,
                                                 self.ra, self.dec)
        if bad_pixel_map is None:
            bad_pixel_map = np.zeros((500, 900), bool)
        return group.Search(ra, dec, np.ones(len(ra)) if weights is None else weights,
                            exposures or no_noise(len(ra)), config, bad_pixel_map, every_time, pattern)

    def outcome(self, search, x, y):
        """Count the targets that are clean, and on the detector, at one pointing. Uses only the simpler code."""
        try:
            wcs = coordinate_utils.create_wcs(search.middle_ra, search.middle_dec, x, y, search.config)
        except coordinate_utils.UnreachablePositionError:
            return 0, 0
        clean = on = 0
        for px, py, weight in zip(*coordinate_utils.sky_to_pixel(search.ra, search.dec, wcs), search.weights):
            if 15 <= px <= 885 and 15 <= py <= 485:
                on += weight
                clean += weight * (not bad_pixel_handling.aperture_contains_bad_pixels(
                    px, py, 5, search.bad_pixels.from_centers == 0))
        return round(clean, 6), round(on, 6)

    def test_finds_every_best_pointing(self):
        rng = np.random.default_rng(8)
        for trial in range(6):
            n = int(rng.integers(1, 9))
            search = self.search(rng.uniform(-700, 700, n), rng.uniform(-400, 400, n), rng.integers(1, 4, n),
                                 rng.random((500, 900)) < 0.002, optimization__grid_spacing_pixels=40)
            grid = search.grid()
            outcomes = [self.outcome(search, x, y) for x, y in zip(*grid)]
            expected = [(x, y) for x, y, outcome in zip(*grid, outcomes) if outcome == max(outcomes)]
            x, y, _ = search.most_targets(*grid)
            self.assertEqual(sorted(zip(x, y)), sorted(expected))

    def test_finds_every_best_place_for_a_dither(self):
        rng = np.random.default_rng(10)
        pattern = np.array([[0, 0], [60, -20], [-35, 80]])
        for trial in range(3):
            n = int(rng.integers(1, 6))
            search = self.search(rng.uniform(-500, 500, n), rng.uniform(-300, 300, n), rng.integers(1, 4, n),
                                 rng.random((500, 900)) < 0.004, pattern=pattern, optimization__grid_spacing_pixels=40)
            grid = search.grid()
            outcomes = [tuple(np.round(np.sum([self.outcome(search, x + dx, y + dy) for dx, dy in pattern], axis=0), 6))
                        for x, y in zip(*grid)]
            expected = [(x, y) for x, y, outcome in zip(*grid, outcomes) if outcome == max(outcomes)]
            x, y, _ = search.most_targets(*grid)
            self.assertEqual(sorted(zip(x, y)), sorted(expected))

    def test_dithers_of_wide_groups_can_be_searched_quickly(self):
        rng = np.random.default_rng(11)
        search = self.search(rng.uniform(-1500, 1500, 12), rng.uniform(-1000, 1000, 12), None,
                             rng.random((500, 900)) < 0.001, pattern=[[0, 0], [90, 30], [40, 120]],
                             optimization__grid_spacing_pixels=9)
        everything = search.grid()
        with mock.patch.object(group, 'MANY_POINTINGS', 100):
            fewer = search.grid()
        self.assertLess(len(fewer[0]), len(everything[0]) / 2)
        self.assertEqual(sorted(zip(*search.most_targets(*fewer)[:2])),
                         sorted(zip(*search.most_targets(*everything)[:2])))

    def test_wide_groups_can_be_searched_quickly(self):
        # Leaving out blocks of pointings must not lose any of the best
        rng = np.random.default_rng(9)
        for trial, dec in enumerate((-60.5, 0.0, 80.0)):
            with mock.patch.object(type(self), 'dec', dec):
                search = self.search(rng.uniform(-1500, 1500, 12), rng.uniform(-1000, 1000, 12), rng.integers(1, 3, 12),
                                     rng.random((500, 900)) < 0.001, optimization__grid_spacing_pixels=9)
            everything = search.grid()
            with mock.patch.object(group, 'MANY_POINTINGS', 100):
                fewer = search.grid()
            self.assertLess(len(fewer[0]), len(everything[0]) / 2)
            self.assertEqual(sorted(zip(*search.most_targets(*fewer)[:2])),
                             sorted(zip(*search.most_targets(*everything)[:2])))

    def test_one_target_is_tested_at_the_usual_positions(self):
        x, y = self.search([0], [0]).grid()
        np.testing.assert_allclose(np.unique(x), np.arange(15, 885, 60), atol=1e-6)
        np.testing.assert_allclose(np.unique(y), np.arange(15, 485, 60), atol=1e-6)

    def test_bad_pixel_is_better_than_off_the_detector(self):
        # Two targets fit side by side, but one is always on a bad pixel if both are on the detector
        bad_pixel_map = np.zeros((500, 900), bool)
        bad_pixel_map[:, :450] = True
        search = self.search([-300, 300], [0, 0], bad_pixel_map=bad_pixel_map, optimization__grid_spacing_pixels=20)
        x, y, _ = search.most_targets(*search.grid())
        _, px, py, on = next(search.chunks(x, y))
        self.assertTrue(on.all())
        self.assertEqual(search.clean(px, py, on).sum(axis=1).tolist(), [1] * len(x))

    def test_weights(self):
        # Three targets close together, and one too far away to join them
        east, north = [-600, -590, -580, 600], [0, 30, 0, 0]
        for weights, expected in (([1, 1, 1, 2], [True, True, True, False]), ([1, 1, 1, 4], [False] * 3 + [True])):
            search = self.search(east, north, weights)
            _, _, _, on = next(search.chunks(*search.most_targets(*search.grid())[:2]))
            self.assertTrue((on == expected).all())

    def test_targets_too_far_apart(self):
        with self.assertRaisesRegex(ValueError, 'smaller groups'):
            self.search([0, 30000], [0, 0])

    def test_field_across_zero_ra(self):
        with mock.patch.object(type(self), 'ra', 0.0):
            search = self.search([-100, 100], [0, 0])
        self.assertLess(abs((search.middle_ra + 180) % 360 - 180), 1e-6)
        _, _, _, on = next(search.chunks(*search.most_targets(*search.grid())[:2]))
        self.assertTrue(on.all())


class TestExposures(FieldplacerTestCase):

    def setUp(self):
        super().setUp()
        self.config = self.load_config()
        self.noise = MphotNoise(self.config)
        self.mags = np.array([13.0, 9.0, 15.0, 12.0, 14.0, 17.0, 18.0])
        self.rates = self.noise.rates(self.mags, np.full(7, 3500.0))

    def test_each_time_suits_a_target(self):
        exposures = group.plan_exposures(self.noise, self.rates)
        # The last two can share the longest exposure allowed
        self.assertEqual(exposures.set_by, [1, 3, 0, 4, 2, 5])
        self.assertEqual(exposures.times[-1], 120)
        for time, i in zip(exposures.times, exposures.set_by):
            self.assertAlmostEqual(time, float(self.noise.star(float(self.rates[i]))[1]['t [s]']), places=6)
        self.assertEqual(exposures.too_bright.sum(axis=1).tolist(), [0, 1, 2, 3, 4, 5])
        self.assertAlmostEqual(exposures.fill[0, 1], self.noise.exposure['well_fill'], places=2)

    def test_signal_to_noise_matches_one_star_at_a_time(self):
        exposures = group.plan_exposures(self.noise, self.rates)
        for t in (0, 3):
            for i in (0, 1, 5):
                budget, _ = self.noise.star(float(self.rates[i]), float(exposures.times[t]))
                self.assertAlmostEqual(exposures.snr[t, i] * float(budget['All']), 1, places=6)
        # Longer exposures are always better, which is why so few need to be tested
        self.assertTrue((np.diff(exposures.snr, axis=0) > 0).all())

    def test_targets_that_reach_the_signal_to_noise_ratio(self):
        exposures = group.plan_exposures(self.noise, self.rates, 'most', 250)
        np.testing.assert_array_equal(exposures.good, ~exposures.too_bright & (exposures.snr >= 250))
        self.assertGreater(exposures.good[1].sum(), exposures.good[0].sum())

    def test_fixed_time(self):
        exposures = group.plan_exposures(self.noise, self.rates, 30.0)
        self.assertEqual((exposures.times.tolist(), exposures.set_by), ([30.0], [None]))
        saturates = 30 >= np.asarray(self.noise.saturation_time(self.rates))
        self.assertEqual(exposures.too_bright[0].tolist(), saturates.tolist())

    def test_every_target_saturates(self):
        self.noise.props['min_exp'] = 100.0
        with self.assertRaisesRegex(ValueError, 'shortest exposure'):
            group.plan_exposures(self.noise, self.rates[:2])


class TestComparisonStarsOfGroups(FieldplacerTestCase):

    def test_same_stars_as_for_one_target(self):
        rng = np.random.default_rng(4)
        config = self.load_config()
        bad_pixel_map = rng.random((HEIGHT, WIDTH)) < 0.002
        noise = MphotNoise(config)
        field = gaia_queries.get_field_jmag(TARGET, config, 2)
        # Put two pairs of stars so close together that their apertures overlap
        for i, j in ((3, 12), (20, 5)):
            field['ra'][i], field['dec'][i] = coordinate_utils.offset_to_sky(8e-4, 2e-4, field['ra'][j], field['dec'][j])
        chosen_targets = [10, 25, 40]
        ra, dec, mags = (np.asarray(field[name][chosen_targets], float) for name in ('ra', 'dec', 'mag'))
        ids = np.asarray(field['source_id'][chosen_targets])
        others = field[~np.isin(field['source_id'], ids)]
        rates = noise.rates(mags, np.full(3, 4000.0))
        exposures = group.plan_exposures(noise, rates)
        search = group.Search(ra, dec, np.ones(3), exposures, config, bad_pixel_map)
        comparisons = group.ComparisonStars(others, mags, search, noise, exposures)

        x, y = rng.uniform(300, 700, 40), rng.uniform(300, 900, 40)
        centers = search.centers(x, y)
        px, py = search.pixels(x, y)
        compared = 0
        for time in (0, len(exposures.times) - 1):
            number, score, chosen = comparisons.choose(centers, time, px, py)
            for i, mag in enumerate(mags):
                stars = stars_in_magnitude_range(others, 0, mag, config)
                star_rates = noise.rates(stars['mag'], stars['teff_val'])
                keep = exposures.times[time] < np.asarray(noise.saturation_time(star_rates))
                stars, star_rates = stars[keep], star_rates[keep]
                for p in range(len(x)):
                    wcs = coordinate_utils.create_wcs(search.middle_ra, search.middle_dec, x[p], y[p], config)
                    expected = select_comparison_stars(
                        px[p, i], py[p, i], *coordinate_utils.sky_to_pixel(stars['ra'], stars['dec'], wcs),
                        stars['mag'], bad_pixel_map, config)
                    found = [int(comparisons.ids[j]) for j, use in chosen[i].items() if use[p]]
                    self.assertEqual(found, [int(stars['source_id'][j]) for j in expected['selected_stars']])
                    self.assertEqual(number[p, i], expected['n_valid'])
                    compared += len(found)
        self.assertGreater(compared, 300)


class GroupTestCase(FieldplacerTestCase):

    def setUp(self):
        super().setUp()
        self.good = np.zeros((HEIGHT, WIDTH), bool)

    def run_quietly(self, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return group.optimize_group(*args, **kwargs)

    def field(self, n, config):
        """Get the IDs of the n stars closest to the target, which are all on the detector together."""
        stars = gaia_queries.get_field_jmag(TARGET, config, 2)
        ra, dec = coordinate_utils.propagate_to_now(gaia_queries.get_target_properties(TARGET, config))
        distance = np.hypot(*coordinate_utils.sky_to_offset(np.asarray(stars['ra']), np.asarray(stars['dec']), ra, dec))
        return [int(star) for star in stars['source_id'][np.argsort(distance)[:n]]]

    def set_mags(self, mags):
        conn = sqlite3.connect(self.dir / 'gaia.db')
        for star, mag in mags.items():
            for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall():
                conn.execute(f"UPDATE '{table}' SET j_m = ?, teff_gspphot = 3500 WHERE source_id = ?", (mag, star))
        conn.commit()
        conn.close()


class TestGroups(GroupTestCase):

    def test_one_target_matches_the_usual_search(self):
        config = self.load_config(optimization={'grid_spacing_pixels': 40})
        bad_pixel_map = np.random.default_rng(2).random(self.good.shape) < 0.001
        usual = optimization.optimize_target_position(TARGET, config, bad_pixel_map, n_jobs=1)
        result = self.run_quietly({TARGET: 1.0}, config, bad_pixel_map)
        (star,) = result['targets']
        self.assertEqual(star['status'], 'clean')
        # Both accept 1% more noise than the best, for a safer position
        self.assertLess(abs(star['precision'] / usual['precision'] - 1), 0.011)
        self.assertAlmostEqual(result['exposure_time_s'], usual['exposure_time_s'], places=6)
        # The predictions agree exactly at the same position
        target = gaia_queries.get_target_properties(TARGET, config)
        ra, dec = coordinate_utils.propagate_to_now(target)
        stars = stars_in_magnitude_range(gaia_queries.get_field_jmag(TARGET, config, 2), TARGET, 12.0, config)
        model, stars = optimization.prepare_model(target, stars, config)
        same = optimization.test_single_position(star['x'], star['y'], ra, dec, stars, config, bad_pixel_map,
                                                 WIDTH, HEIGHT, 6, 10, model)
        self.assertAlmostEqual(star['precision'] / same['precision'], 1, places=6)
        self.assertAlmostEqual(star['combined_mag'], same['combined_mag'], places=6)
        self.assertEqual(star['comparison_star_ids'], [int(stars['source_id'][j]) for j in same['selected_stars']])
        np.testing.assert_allclose(result['distance_to_hazard'], bad_pixel_handling.distance_to_nearest_hazard(
            star['x'], star['y'], bad_pixel_map, WIDTH, HEIGHT, 10))

    def test_pointing_puts_targets_where_it_says(self):
        config = self.load_config()
        ids = self.field(5, config)
        result = self.run_quietly(dict.fromkeys([TARGET, *ids], 1.0), config, self.good, absolute=True)
        self.assertEqual((result['n_clean'], result['n_targets']), (6, 6))
        wcs = coordinate_utils.create_wcs(result['detector_center_ra'], result['detector_center_dec'],
                                          WIDTH / 2, HEIGHT / 2, config)
        truth = self.true_target_position()
        np.testing.assert_allclose(coordinate_utils.sky_to_pixel(truth.ra.deg, truth.dec.deg, wcs),
                                   (result['targets'][0]['x'], result['targets'][0]['y']), atol=0.05)
        for star in result['targets']:
            self.assertNotIn('precision', star)
            room = min(star['x'], WIDTH - star['x'], star['y'], HEIGHT - star['y']) - 10
            self.assertGreaterEqual(room, result['distance_to_hazard'] - 1e-6)

    def test_targets_are_not_each_others_comparison_stars(self):
        config = self.load_config()
        ids = self.field(4, config)
        result = self.run_quietly(dict.fromkeys([TARGET, *ids], 1.0), config, self.good)
        used = {star for target in result['targets'] for star in target['comparison_star_ids']}
        self.assertTrue(used)
        self.assertFalse(used & {TARGET, *ids})

    def test_exposure_time_rules(self):
        config = self.load_config()
        ids = [TARGET, *self.field(4, config)]
        self.set_mags(dict(zip(ids, (9, 12, 13, 14, 15))))
        targets = dict.fromkeys(ids, 1.0)

        def run(*args):
            result = self.run_quietly(targets, config, self.good, True, *args)
            return result, [star['status'] for star in result['targets']]

        result, statuses = run()
        self.assertEqual((result['exposure_set_by'], result['exposure_rule']), (TARGET, 'brightest'))
        self.assertEqual(statuses, ['clean'] * 5)
        result, statuses = run('brightest', 250)
        self.assertEqual(statuses, ['clean'] * 3 + ['SNR too low'] * 2)
        # Giving up the brightest gets four targets to this SNR instead of three
        result, statuses = run('most', 250)
        self.assertEqual(statuses, ['too bright'] + ['clean'] * 4)
        self.assertEqual(result['exposure_set_by'], ids[1])
        self.assertEqual([star['snr'] is None for star in result['targets']], [True] + [False] * 4)
        self.assertEqual(len(result['exposure_choices']), 5)
        # If it does not help, the bright target is kept
        self.assertEqual(run('most', 20)[0]['exposure_set_by'], TARGET)
        result, statuses = run(60.0)
        self.assertEqual((result['exposure_time_s'], result['exposure_rule']), (60.0, 'fixed'))
        self.assertEqual(statuses[3:], ['clean'] * 2)
        # The others saturate, so they do not need to be on the detector
        self.assertTrue(set(statuses[:3]) <= {'too bright', 'off the detector'})

        # A fixed time in the profile is used unless another is chosen
        config['exposure']['time_s'] = 2.0
        self.assertEqual(run()[0]['exposure_time_s'], 2.0)
        self.assertEqual(run('brightest')[0]['exposure_rule'], 'brightest')

    def test_bright_target_off_the_detector_does_not_limit_the_exposure(self):
        conn = sqlite3.connect(self.dir / 'gaia.db')
        for i, (east, mag) in enumerate(((0.0, 14.0), (0.01, 14.0), (0.2, 8.0))):
            ra, dec = coordinate_utils.offset_to_sky(east, 0.0, self.ra, self.dec)
            conn.execute("INSERT INTO '-61_-60' VALUES (?, ?, ?, ?, 0, 0, 16, 3500, ?)", (50 + i, str(50 + i), ra, dec, mag))
        conn.commit()
        conn.close()
        result = self.run_quietly({50: 1.0, 51: 1.0, 52: 1.0}, self.load_config(), self.good, absolute=True)
        self.assertEqual([star['status'] for star in result['targets']], ['clean', 'clean', 'off the detector'])
        self.assertIn(result['exposure_set_by'], (50, 51))

    def test_faint_targets_still_avoid_bad_pixels(self):
        # Neither position of the faint target lets it reach the SNR, but one of them has no bad pixels
        config = self.load_config(optimization={'grid_spacing_pixels': 10})
        ids = [TARGET, *self.field(1, config)]
        self.set_mags(dict(zip(ids, (9, 15))))
        bad_pixel_map = np.random.default_rng(6).random(self.good.shape) < 0.015
        result = self.run_quietly(dict.fromkeys(ids, 1.0), config, bad_pixel_map, True, 'brightest', 250)
        self.assertEqual([star['status'] for star in result['targets']], ['clean', 'SNR too low'])

    def test_nothing_clean_still_gives_the_best_pointing(self):
        config = self.load_config()
        bad_pixel_map = ~self.good
        bad_pixel_map[:, ::2] = False
        logging.disable(logging.NOTSET)
        with self.assertLogs(group.logger, 'WARNING') as logs:
            result = self.run_quietly({TARGET: 1.0}, config, bad_pixel_map, absolute=True)
        self.assertIn('no target can be observed cleanly', logs.output[0])
        (star,) = result['targets']
        self.assertEqual(star['status'], 'bad pixels')
        self.assertTrue(0.4 < star['light_on_bad_pixels'] < 0.6)

    def test_without_a_noise_model(self):
        config = self.load_config()
        config['precision_model'] = 'ranking'
        ids = self.field(3, config)
        for absolute in (True, False):
            result = self.run_quietly(dict.fromkeys(ids, 1.0), config, self.good, absolute)
            self.assertEqual((result['n_clean'], result['exposure_time_s']), (3, None))
            json.dumps(result)
        self.assertTrue(all(star['n_comparison_stars'] == 4 for star in result['targets']))
        with self.assertRaisesRegex(ValueError, 'need the mphot'):
            self.run_quietly({TARGET: 1.0}, config, self.good, exposure='brightest')

    def test_missing_targets_are_all_listed(self):
        with self.assertRaisesRegex(ValueError, '(?s)7 not found.*8 not found'):
            self.run_quietly({7: 1.0, TARGET: 1.0, 8: 1.0}, self.load_config(), self.good)

    def test_command(self):
        config = self.load_config()
        ids = [TARGET, *self.field(2, config)]
        output = self.run_main('--group', *map(str, ids), '--absolute', '--save', '--viz', '--verbosity', '0')
        self.assertIn('3 of 3 targets', output)
        folder = f'group_{TARGET}_{self.today}_absolute'
        self.assertEqual(self.files(), [f'{folder}/group_{TARGET}.json', f'{folder}/group_{TARGET}.png'])
        result = json.loads((self.runs / folder / f'group_{TARGET}.json').read_text())
        self.assertEqual([star['gaia_id'] for star in result['targets']], ids)

        # With comparison stars, a file of targets and bad pixels
        targets = self.dir / 'cluster.txt'
        targets.write_text(f'# targets\n{ids[0]} 3\n{ids[1]}\n{ids[2]}, 0.5\n')
        self.run_main('--group', str(targets), '--save', '--viz', '--bad-pixel-map', '1_BadPixelMap_20251217.fits')
        result = json.loads((self.runs / f'group_cluster_{self.today}' / 'group_cluster.json').read_text())
        self.assertEqual([star['weight'] for star in result['targets']], [3, 1, 0.5])
        self.assertTrue(all(star['precision'] > 1 / star['snr'] for star in result['targets']))

    def test_options_that_do_not_work_together(self):
        for arguments, message in ((['--group', '1', '--map'], '--map does not work with --group'),
                                   (['--group', '1', '--centered'], '--centered does not work'),
                                   (['--group', '1', '--exposure', 'most'], 'also needs --snr'),
                                   (['--group', '1', '--exposure', '-3'], 'number of seconds'),
                                   (['--group', '1', '--snr', '0'], 'greater than 0'),
                                   (['--target', '1', '--absolute'], '--absolute needs --group'),
                                   (['--group', '1', 'stars.txt'], 'IDs or one file'),
                                   (['--group', 'stars.txt'], 'Target list not found'),
                                   (['--group', '5'], 'not found in local')):
            error = io.StringIO()
            with self.subTest(arguments), contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                self.run_main(*arguments)
            self.assertIn(message, error.getvalue())


class TestDitherPatterns(InstrumentTestCase):

    def test_no_shared_rows_or_columns_or_repeated_steps(self):
        for n in range(2, 31):
            with self.subTest(n=n):
                dots = dither.costas_array(n)
                self.assertEqual(dots.shape, (n, 2))
                self.assertEqual([len(set(axis)) for axis in dots.T.tolist()], [n, n])
                steps = {tuple(b - a) for i, a in enumerate(dots) for b in dots[i + 1:]}
                self.assertEqual(len(steps), n * (n - 1) // 2)
                self.assertLess(dots.max(), 1.3 * n + 2)

    def test_default_step(self):
        config = self.profile_config()  # 0.6 arcsec pixels and an aperture of 5 pixels
        for seeing, closest in ((1.0, 11 * 2 ** 0.5), (4.0, 4 * 4 / 0.6)):
            config['conditions']['seeing_arcsec'] = seeing
            pattern = dither.dither_pattern(5, config)
            self.assertEqual(pattern[0].tolist(), [0, 0])
            self.assertAlmostEqual(dither.separations(pattern).min(), closest)
            for axis in pattern.T:
                # An aperture is 10 pixels across, so a bad row or column only affects one position
                self.assertGreaterEqual(np.diff(np.sort(axis)).min(), 11 - 1e-9)

    def test_chosen_step(self):
        pattern = dither.dither_pattern(9, self.profile_config(), 30.0)
        self.assertAlmostEqual(dither.separations(pattern).min() * 0.6, 30.0)
        with self.assertRaisesRegex(ValueError, 'does not fit on the detector'):
            dither.dither_pattern(9, self.profile_config(), 60.0)


class TestDithers(GroupTestCase):

    def test_positions_are_where_they_say(self):
        config = self.load_config()
        bad_pixel_map = np.random.default_rng(4).random(self.good.shape) < 0.002
        ids = [TARGET, *self.field(3, config)]
        result = self.run_quietly(dict.fromkeys(ids, 1.0), config, bad_pixel_map, absolute=True, dither=5)
        pattern = result['dither']
        self.assertEqual((pattern['n_positions'], pattern['n_observations'], len(pattern['positions'])), (5, 20, 5))
        self.assertEqual((pattern['n_clean_observations'], result['n_clean']), (20, 4))
        self.assertEqual(pattern['target_followed'], TARGET)
        truth = self.true_target_position()
        first = SkyCoord(result['detector_center_ra'], result['detector_center_dec'], unit='deg')
        places = []
        for position in pattern['positions']:
            ra, dec = position['detector_center_ra'], position['detector_center_dec']
            wcs = coordinate_utils.create_wcs(ra, dec, WIDTH / 2, HEIGHT / 2, config)
            x, y = coordinate_utils.sky_to_pixel(truth.ra.deg, truth.dec.deg, wcs)
            target = position['targets'][0]
            np.testing.assert_allclose((x, y), (target['x'], target['y']), atol=0.05)
            self.assertFalse(bad_pixel_handling.aperture_contains_bad_pixels(
                target['x'], target['y'], config['aperture']['radius_pixels'], bad_pixel_map))
            # An observer who offsets the telescope from the first position gets to the same place
            moved = first.spherical_offsets_by(position['telescope_east_arcsec'] * u.arcsec,
                                               position['telescope_north_arcsec'] * u.arcsec)
            self.assertLess(moved.separation(SkyCoord(ra, dec, unit='deg')).arcsec, 0.05)
            places.append((target['x'], target['y']))
        self.assertAlmostEqual(pattern['step_arcsec'], dither.separations(np.array(places)).min()
                               * config['detector']['pixel_scale_arcsec'], delta=0.02)
        self.assertEqual(result['targets'][0]['x'], places[0][0])
        self.assertLessEqual(result['distance_to_hazard'], result['targets'][0]['distance_to_hazard'])

    def test_targets_that_are_only_clean_at_some_positions(self):
        config = self.load_config()
        # Bad columns are too close together for a whole dither to miss them, but one position can
        bad_pixel_map = self.good.copy()
        bad_pixel_map[:, ::30] = True
        output = io.StringIO()
        logging.disable(logging.NOTSET)
        with self.assertLogs(group.logger, 'INFO') as logs, contextlib.redirect_stdout(output):
            result = group.optimize_group({TARGET: 1.0}, config, bad_pixel_map, absolute=True, dither=5)
        (star,) = result['targets']
        clean = result['dither']['n_clean_observations']
        self.assertTrue(0 < clean < 5)
        self.assertEqual((star['status'], result['n_clean']), ('partly clean', 0))
        self.assertGreater(star['light_on_bad_pixels'], 0)
        self.assertEqual([position['targets'][0]['status'] for position in result['dither']['positions']].count('clean'),
                         clean)
        messages = '\n'.join(logs.output)
        self.assertIn(f'clean at {clean} of 5 positions (bad pixels at ', messages)
        self.assertNotIn('no target can be observed cleanly', messages)

    def test_exposure_suits_every_position(self):
        # A bright star that is on the detector at any position limits the exposure time of them all
        config = self.load_config()
        exposures = group.plan_exposures(MphotNoise(config), MphotNoise(config).rates(np.array([9.0, 13.0]), [3500.0] * 2))
        search = group.Search([self.ra] * 2, [self.dec] * 2, [1, 1], exposures, config, self.good, False, [[0, 0], [20, 30]])
        on = np.array([[False, True, True, True], [False, True, False, True], [True, True, False, True]])
        self.assertEqual(np.nonzero(search._allowed(on))[1].tolist(), [0, 1, 0])

    def test_dither_command(self):
        config = self.load_config()
        ids = [TARGET, *self.field(2, config)]
        output = self.run_main('--group', *map(str, ids), '--absolute', '--dither', '4', '--dither-step', '8', '--save',
                               '--viz', '--verbosity', '0')
        self.assertIn('for the first of 4 positions', output)
        folder = f'group_{TARGET}_{self.today}_absolute_dither4'
        self.assertEqual(self.files(), [f'{folder}/group_{TARGET}.json', f'{folder}/group_{TARGET}.png'])
        result = json.loads((self.runs / folder / f'group_{TARGET}.json').read_text())
        self.assertEqual((len(result['dither']['positions']), result['dither']['step_arcsec']), (4, 8.0))

    def test_dither_options_that_do_not_work_together(self):
        for arguments, message in ((['--group', '1', '--dither', '5'], '--dither needs --absolute'),
                                   (['--group', '1', '--absolute', '--dither', '1'], 'at least 2 positions'),
                                   (['--group', '1', '--absolute', '--dither-step', '5'], '--dither-step needs --dither'),
                                   (['--group', '1', '--absolute', '--dither', '5', '--dither-step', '0'], 'greater than 0'),
                                   (['--target', '1', '--dither', '5'], '--dither needs --group'),
                                   (['--target', '1', '--dither-step', '5'], '--dither-step needs --group'),
                                   (['--group', str(TARGET), '--absolute', '--dither', '300'], 'does not fit')):
            error = io.StringIO()
            with self.subTest(arguments), contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                self.run_main(*arguments)
            self.assertIn(message, error.getvalue())


class TestTargetLists(FieldplacerTestCase):

    def read(self, text):
        path = self.dir / 'list.txt'
        path.write_text(text)
        return group.read_group([str(path)])

    def test_formats(self):
        self.assertEqual(group.read_group(['12', '34']), ('12', {12: 1, 34: 1}))
        self.assertEqual(self.read('12\n# no\n\n34 2.5\n'), ('list', {12: 1, 34: 2.5}))
        self.assertEqual(self.read('a b 12 0.1 -2\nc d 34 0.2 -3\n')[1], {12: 1, 34: 1})  # as for --batch
        self.assertEqual(self.read('| OBJECT | GAIA_ID | WEIGHT |\n|---|---|---|\n| x | 12 | 2 |\n| y | 34 | |\n')[1],
                         {12: 2, 34: 1})
        self.assertEqual(self.read('| GAIA_ID | OBJECT |\n| 12 | x |\n')[1], {12: 1})

    def test_mistakes(self):
        for text, message in (('12\n12\n', 'twice'), ('12 -1\n', 'found: 12 -1'), ('12 nan\n', 'found: 12'),
                              ('TRAPPIST-1\n', 'found: TRAPPIST-1'), ('# nothing\n', 'No targets'),
                              ('| NAME |\n| x |\n', 'no GAIA_ID'), ('| A | GAIA_ID |\n| x | |\n', r'\(no ID\)')):
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                self.read(text)


class TestOnline(FieldplacerTestCase):

    def test_archive_is_asked_once_for_all_targets(self):
        queries = []

        def launch(adql):
            queries.append(adql)
            if ' OR ' in adql:  # stars close to each target. Both have the same G magnitude.
                stars = {'source_id': [12, 11, 7], 'ra': [self.ra + 0.01, self.ra, self.ra + 0.01],
                         'dec': [self.dec, self.dec, self.dec + 1e-4], 'j_m': [13.0, 12.0, 16.0]}
            elif 'BETWEEN' in adql:
                stars = {'source_id': [1, 2, 11], 'ra': [self.ra + 0.02, self.ra - 0.02, self.ra],
                         'dec': [self.dec + 0.01, self.dec + 0.01, self.dec], 'j_m': [12.5, 13.0, 12.0]}
            else:
                stars = {'source_id': [12, 11], 'ra': [self.ra + 0.01, self.ra], 'dec': [self.dec] * 2, 'j_m': [13.0, 12.0]}
            n = len(stars['source_id'])
            return Table({**stars, 'pmra': [0.0] * n, 'pmdec': [0.0] * n, 'ref_epoch': [2015.5] * n,
                          'phot_g_mean_mag': [15.0] * n, 'teff_val': [4000.0] * n})

        config = self.load_config(use_local_db=False)
        with mock.patch.object(gaia_queries, 'launch_job_async_with_retry', launch):
            result = group.optimize_group({11: 1.0, 12: 1.0}, config, np.zeros((HEIGHT, WIDTH), bool))
            with self.assertRaisesRegex(ValueError, '99 not found'):
                gaia_queries.get_group_properties([11, 99], config, False)
        self.assertEqual([star['mag'] for star in result['targets']], [12.0, 13.0])
        # One query each for the targets, the field, and stars close to targets, then the one that fails
        self.assertEqual(len(queries), 4)
        self.assertEqual([[close['gaia_id'] for close in star['blended_stars']] for star in result['targets']], [[], [7]])
        self.assertIn('IN (11, 12)', queries[0])
        # The first target is in the field too, but must not be used as a comparison star
        self.assertEqual(result['targets'][1]['comparison_star_ids'], [1, 2])


class TestCentredWarning(FieldplacerTestCase):

    def test_bad_pixels_at_the_centre(self):
        config = self.load_config()
        for bad, expected in ((False, 0), (True, 1)):
            bad_pixel_map = np.zeros((HEIGHT, WIDTH), bool)
            bad_pixel_map[HEIGHT // 2 + 3, WIDTH // 2] = bad
            with mock.patch.object(predict_target_precision.logger, 'warning') as warning:
                predict_target_precision.predict(TARGET, config, bad_pixel_map)
            messages = [call.args[0] for call in warning.call_args_list if 'bad pixels' in call.args[0]]
            self.assertEqual(len(messages), expected)


if __name__ == '__main__':
    unittest.main()
