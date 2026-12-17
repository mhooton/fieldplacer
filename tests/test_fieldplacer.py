"""
Tests for fieldplacer, using an invented star field. They need no network, server or
Gaia database. From the top of the repository, run:

    pip install -e ".[image]"
    python -m unittest discover tests
"""
import contextlib
import csv
import io
import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from datetime import datetime
from pathlib import Path
from unittest import mock

import matplotlib
matplotlib.use('Agg')
import numpy as np
import requests
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import MaskedColumn, Table
from astropy.time import Time
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parent.parent
SPIRIT_IMAGE = ROOT / 'tests' / 'data' / 'spirit.fits'
SUPPLIED_MAP = '1_BadPixelMap_20251217.fits'

import fieldplacer
from fieldplacer import (cli, coordinate_utils, gaia_queries, names, noise_model, optimization, predict_target_precision,
                         visualization)
from fieldplacer.bad_pixel_handling import load_bad_pixel_map
from fieldplacer.comparison_star_selection import calculate_expansion_factor
from fieldplacer.config import load_config
from fieldplacer.paths import DATA_DIR, get_runs_dir, short_path
from fieldplacer.precision_models import prepare_model

TARGET = 111
WIDTH, HEIGHT = 1024, 1280  # SPIRIT
SCALE = 8.59e-5  # degrees per pixel
CORNERS = [(x, y) for x in (16, WIDTH - 17) for y in (16, HEIGHT - 17)]
DECLINATIONS = [0.0, -5.0, -60.0, 60.0, -85.0, -88.0, -89.5, 89.5, -89.9]


def make_database(path, ra, dec, pmra=0.0, pmdec=0.0, teff=3000.0, n_stars=120):
    """Write a local Gaia database with one target and comparison stars within 9 arcmin of it."""
    rng = np.random.default_rng(1)
    conn = sqlite3.connect(path)
    for floor in range(max(int(np.floor(dec)) - 1, -90), min(int(np.floor(dec)) + 2, 90)):
        conn.execute(f"CREATE TABLE '{floor}_{floor + 1}' (source_id INTEGER, dr2_source_id TEXT, ra, dec, pmra, "
                     f"pmdec, phot_g_mean_mag, teff_gspphot, j_m)")

    def insert(star_id, star_ra, star_dec, *rest):
        floor = int(np.floor(star_dec))
        conn.execute(f"INSERT INTO '{floor}_{floor + 1}' VALUES (?,?,?,?,?,?,?,?,?)",
                     (star_id, str(star_id), star_ra % 360, star_dec, *rest))

    insert(TARGET, ra, dec, pmra, pmdec, 15.0, teff, 12.0)
    east, north = rng.uniform(-0.15, 0.15, (2, n_stars)) * u.deg
    stars = SkyCoord(ra, dec, unit='deg').spherical_offsets_by(east, north)
    for i, star in enumerate(zip(stars.ra.deg, stars.dec.deg)):
        insert(1000 + i, *star, 0.0, 0.0, 14.0, 5000.0, rng.uniform(11.6, 15.5))
    conn.commit()
    conn.close()


def assert_offset_matches_astropy(result):
    """Check the reported offset against the angle on the sky from the detector centre to the target."""
    centre = SkyCoord(result['detector_center_ra'], result['detector_center_dec'], unit='deg')
    east, north = centre.spherical_offsets_to(SkyCoord(result['target_ra'], result['target_dec'], unit='deg'))
    np.testing.assert_allclose((result['target_offset_ra_arcsec'], result['target_offset_dec_arcsec']),
                               (east.arcsec, north.arcsec), atol=0.01)


class FieldplacerTestCase(unittest.TestCase):
    """Sets up a temporary directory with a database, a clean bad pixel map and a config."""

    ra, dec = 150.0, -60.5

    def offline(self):
        """Stand in for the requests package, so that names are never looked up on the network."""
        return mock.Mock(RequestException=requests.RequestException,
                         post=mock.Mock(side_effect=requests.ConnectionError('offline')),
                         get=mock.Mock(side_effect=requests.ConnectionError('offline')))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.runs = self.dir / 'runs'
        self.today = datetime.now().strftime('%Y%m%d')

        make_database(self.dir / 'gaia.db', self.ra, self.dec, pmra=1000.0, pmdec=-500.0)
        self.clean_bpm = self.dir / 'clean.fits'
        fits.writeto(self.clean_bpm, np.zeros((HEIGHT, WIDTH), dtype='i2'))

        patches = [
            mock.patch.dict(os.environ, {'GAIADATABASEPATH': str(self.dir / 'gaia.db'), 'N_CORES': '1',
                                         'FIELDPLACER_HOME': str(self.dir / 'home')}),
            # Shared by all tests, as these files take a while to make
            mock.patch.object(noise_model, 'mphot_cache_dir', lambda: ROOT / '.mphot_cache'),
            mock.patch.object(visualization.SkyView, 'get_images', side_effect=ConnectionError('offline')),
            mock.patch.object(names, 'requests', self.offline()),
            mock.patch.dict(names.SIMBAD_SITES),
            warnings.catch_warnings(),
        ]
        for patch in patches:
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)
        gaia_queries._recent_query.cache_clear()
        warnings.simplefilter('ignore')
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def write_config(self, **changes):
        config = {'runs_dir': str(self.runs), 'use_local_db': True, 'reference_image': str(SPIRIT_IMAGE),
                  'detector': {'bad_pixel_map_path': str(self.clean_bpm)}, 'optimization': {'grid_spacing_pixels': 80}}
        config.update(changes)
        path = self.dir / 'config.json'
        path.write_text(json.dumps(config))
        return path

    def load_config(self, **changes):
        with contextlib.redirect_stdout(io.StringIO()):
            return load_config(self.write_config(**changes))

    def run_main(self, *args, **config_changes):
        """Run the command line program, returning what it printed."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.main(['--config', str(self.write_config(**config_changes)), *args])
        return output.getvalue()

    def files(self):
        return sorted(str(p.relative_to(self.runs)) for p in self.runs.rglob('*') if p.is_file())

    def true_target_position(self):
        epoch = Time(coordinate_utils.get_current_julian_year(), format='jyear')
        return SkyCoord(self.ra * u.deg, self.dec * u.deg, distance=10 * u.pc,
                        pm_ra_cosdec=1000 * u.mas / u.yr, pm_dec=-500 * u.mas / u.yr,
                        obstime=Time(2016.0, format='jyear')).apply_space_motion(epoch)


class TestCoordinates(FieldplacerTestCase):

    def test_proper_motion_matches_astropy(self):
        epoch = coordinate_utils.get_current_julian_year()
        ra, dec = coordinate_utils.propagate_position(self.ra, self.dec, 1000.0, -500.0, 2016.0, epoch)
        error = SkyCoord(ra, dec, unit='deg').separation(self.true_target_position())
        self.assertLess(error.arcsec, 0.01)

    def test_proper_motion_near_pole_matches_astropy(self):
        start = SkyCoord(self.ra * u.deg, -89.999 * u.deg, distance=10 * u.pc, pm_ra_cosdec=1000 * u.mas / u.yr,
                         pm_dec=-500 * u.mas / u.yr, obstime=Time(2016.0, format='jyear'))
        ra, dec = coordinate_utils.propagate_position(self.ra, -89.999, 1000.0, -500.0, 2016.0, 2027.0)
        error = SkyCoord(ra, dec, unit='deg').separation(start.apply_space_motion(Time(2027.0, format='jyear')))
        self.assertLess(error.arcsec, 0.01)

    def test_proper_motion_wraps_at_zero_ra(self):
        ra, _ = coordinate_utils.propagate_position(359.9999, 0.0, 1000.0, 0.0, 2016.0, 2026.0)
        self.assertAlmostEqual(ra, 359.9999 + 10 / 3600 - 360)

    def test_target_lands_on_requested_pixel(self):
        config = self.load_config()
        for dec in DECLINATIONS:
            for pixel in CORNERS:
                with self.subTest(dec=dec, pixel=pixel):
                    wcs = coordinate_utils.create_wcs(self.ra, dec, *pixel, config)
                    np.testing.assert_allclose(coordinate_utils.sky_to_pixel(self.ra, dec, wcs), pixel, atol=1e-5)

                    # Point a detector with the reference image's angle to north at the reported centre
                    pointed = WCS(naxis=2)
                    pointed.wcs.ctype = ['RA---TAN', 'DEC--TAN']
                    pointed.wcs.crpix = [WIDTH / 2 + 1, HEIGHT / 2 + 1]
                    pointed.wcs.crval = coordinate_utils.pixel_to_sky(WIDTH / 2, HEIGHT / 2, wcs)
                    pointed.wcs.cdelt = [1, 1]
                    pointed.wcs.pc = [[config['wcs']['pc1_1'], config['wcs']['pc1_2']],
                                      [config['wcs']['pc2_1'], config['wcs']['pc2_2']]]
                    np.testing.assert_allclose(pointed.world_to_pixel_values(self.ra, dec), pixel, atol=1e-5)

    def test_search_limits_cover_the_detector(self):
        config = self.load_config()
        expansion = calculate_expansion_factor(config)
        half_width = config['field_of_view']['width_arcmin'] / 60 * expansion / 2
        half_height = config['field_of_view']['height_arcmin'] / 60 * expansion / 2
        x, y = np.linspace(16, WIDTH - 16, 30), np.linspace(16, HEIGHT - 16, 30)
        edge_x = np.concatenate([x, x, np.full(30, 16), np.full(30, WIDTH - 16)])
        edge_y = np.concatenate([np.full(30, 16), np.full(30, HEIGHT - 16), y, y])

        for dec in DECLINATIONS + [-89.8, -89.86, -89.94, 89.94, -89.98]:
            with self.subTest(dec=dec):
                ra_half_width, min_dec, max_dec = gaia_queries._search_limits(self.ra, dec, half_width, half_height)
                n_reachable = 0
                for pixel in [(x, y) for x in np.linspace(16, WIDTH - 17, 7) for y in np.linspace(16, HEIGHT - 17, 7)]:
                    try:
                        wcs = coordinate_utils.create_wcs(self.ra, dec, *pixel, config)
                    except coordinate_utils.UnreachablePositionError:
                        continue
                    n_reachable += 1
                    ra, star_dec = coordinate_utils.pixel_to_sky(edge_x, edge_y, wcs)
                    self.assertGreaterEqual(star_dec.min(), min_dec)
                    self.assertLessEqual(star_dec.max(), max_dec)
                    self.assertLessEqual(np.abs((ra - self.ra + 180) % 360 - 180).max(), ra_half_width)
                self.assertGreater(n_reachable, 0)

    def test_unreachable_positions_at_the_pole(self):
        # Only a detector pointing beyond the pole could put this target on these pixels
        config = self.load_config()
        for pixel in CORNERS:
            with self.subTest(pixel=pixel), self.assertRaises(coordinate_utils.UnreachablePositionError):
                coordinate_utils.create_wcs(self.ra, -89.999, *pixel, config)

    def test_field_query_returns_every_star_that_can_be_on_the_detector(self):
        config = self.load_config()
        expansion = calculate_expansion_factor(config)
        for dec in DECLINATIONS:
            with self.subTest(dec=dec):
                path = self.dir / f'gaia{dec}.db'
                make_database(path, self.ra, dec, n_stars=3000)
                with mock.patch.dict(os.environ, {'GAIADATABASEPATH': str(path)}):
                    field = gaia_queries.get_field_jmag(TARGET, config, expansion)
                found = set(field['source_id'])
                distance = SkyCoord(self.ra, dec, unit='deg').separation(SkyCoord(field['ra'], field['dec'], unit='deg'))
                self.assertLess(distance.arcmin.max(), 9)
                conn = sqlite3.connect(path)
                stars = np.array([row for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall()
                                  for row in conn.execute(f"SELECT source_id, ra, dec FROM '{table}'")])
                conn.close()
                for pixel in CORNERS:
                    wcs = coordinate_utils.create_wcs(self.ra, dec, *pixel, config)
                    x, y = coordinate_utils.sky_to_pixel(stars[:, 1], stars[:, 2], wcs)
                    visible = (x > 16) & (x < WIDTH - 16) & (y > 16) & (y < HEIGHT - 16)
                    self.assertGreater(visible.sum(), 100)
                    self.assertLessEqual(set(stars[visible, 0].astype(int)) - {TARGET}, found)

    def test_optimization_moves_target_to_current_epoch(self):
        config = self.load_config()
        result = optimization.optimize_target_position(TARGET, config, np.zeros((HEIGHT, WIDTH), bool), n_jobs=1)
        truth = self.true_target_position()
        target = SkyCoord(result['target_ra'], result['target_dec'], unit='deg')
        self.assertLess(target.separation(truth).arcsec, 0.01)

        # The reported detector centre should put the true position on the optimal pixel
        wcs = coordinate_utils.create_wcs(result['detector_center_ra'], result['detector_center_dec'],
                                          WIDTH / 2, HEIGHT / 2, config)
        pixel = coordinate_utils.sky_to_pixel(truth.ra.deg, truth.dec.deg, wcs)
        np.testing.assert_allclose(pixel, (result['optimal_x'], result['optimal_y']), atol=0.05)


class TestFieldAcrossZeroRA(FieldplacerTestCase):

    ra, dec = 0.001, -30.5

    def test_returns_stars_on_both_sides(self):
        config = self.load_config()
        stars = gaia_queries.get_field_jmag(TARGET, config, expansion_factor=2)

        half_width = config['field_of_view']['width_arcmin'] / 60
        half_height = config['field_of_view']['height_arcmin'] / 60
        conn = sqlite3.connect(self.dir / 'gaia.db')
        position = self.true_target_position()
        centre = SkyCoord(position.ra, position.dec)
        expected = set()
        for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall():
            for star_id, ra, dec in conn.execute(f"SELECT source_id, ra, dec FROM '{table}'"):
                east, north = centre.spherical_offsets_to(SkyCoord(ra, dec, unit='deg'))
                if star_id != TARGET and abs(east.deg) < half_width and abs(north.deg) < half_height:
                    expected.add(star_id)
        conn.close()

        self.assertGreater(len(expected), 20)
        self.assertLessEqual(expected, set(stars['source_id']))
        self.assertTrue(np.any(stars['ra'] > 180) and np.any(stars['ra'] < 180))

    def test_offset_from_detector_centre(self):
        # Block each side of the detector in turn, so the centre falls on both sides of RA = 0
        config = self.load_config()
        centres = []
        for blocked in (slice(0, WIDTH // 2), slice(WIDTH // 2, WIDTH)):
            bad_pixel_map = np.zeros((HEIGHT, WIDTH), bool)
            bad_pixel_map[:, blocked] = True
            result = optimization.optimize_target_position(TARGET, config, bad_pixel_map, n_jobs=1)
            centres.append(result['detector_center_ra'])
            assert_offset_matches_astropy(result)
        self.assertTrue(min(centres) < 180 < max(centres))

    def test_visualization(self):
        with mock.patch.object(visualization.SkyView, 'get_images', side_effect=ConnectionError) as get_images:
            self.run_main('--target', str(TARGET), '--optimize', '--viz')
        self.assertLess(get_images.call_args.kwargs['width'], 1 * u.deg)


class TestNearPole(FieldplacerTestCase):

    ra, dec = 150.0, -89.9

    def test_offset_from_detector_centre(self):
        result = optimization.optimize_target_position(TARGET, self.load_config(), np.zeros((HEIGHT, WIDTH), bool),
                                                       n_jobs=1)
        assert_offset_matches_astropy(result)

    def test_all_outputs(self):
        with mock.patch.object(visualization.SkyView, 'get_images', side_effect=ConnectionError) as get_images:
            self.run_main('--target', str(TARGET), '--optimize', '--save', '--map', '--viz')
        self.assertLess(get_images.call_args.kwargs['width'], 1 * u.deg)
        self.assertEqual(len(self.files()), 4)

    def test_centred(self):
        self.run_main('--target', str(TARGET))


class TestAlmostAtPole(FieldplacerTestCase):

    ra, dec = 150.0, -89.96

    def test_optimization_skips_unreachable_positions(self):
        logging.disable(logging.NOTSET)
        with self.assertLogs(optimization.logger, 'INFO') as logs:
            result = optimization.optimize_target_position(TARGET, self.load_config(),
                                                           np.zeros((HEIGHT, WIDTH), bool), n_jobs=1)
        self.assertTrue(any('Too close to the pole to reach' in line for line in logs.output))
        assert_offset_matches_astropy(result)


class TestReferenceImage(FieldplacerTestCase):

    # The same orientation and scale, written the three ways a plate solution can be
    matrices = {
        'PC': dict(PC1_1=-SCALE, PC1_2=1e-6, PC2_1=-1e-6, PC2_2=-SCALE),
        'PC with CDELT': dict(PC1_1=-1.0, PC1_2=1e-6 / SCALE, PC2_1=-1e-6 / SCALE, PC2_2=-1.0,
                              CDELT1=SCALE, CDELT2=SCALE),
        'CD': dict(CD1_1=-SCALE, CD1_2=1e-6, CD2_1=-1e-6, CD2_2=-SCALE),
    }

    def reference_image(self, **cards):
        header = fits.Header(cards)
        path = self.dir / 'reference.fits'
        fits.writeto(path, np.zeros((HEIGHT, WIDTH), dtype='i2'), header, overwrite=True)
        return str(path)

    def test_matrix_conventions_agree(self):
        for name, matrix in self.matrices.items():
            with self.subTest(name):
                config = self.load_config(reference_image=self.reference_image(
                    CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CRVAL1=10.0, CRVAL2=20.0, CRPIX1=512.0,
                    CRPIX2=640.0, **matrix))
                self.assertAlmostEqual(config['detector']['pixel_scale_arcsec'], SCALE * 3600, places=4)
                wcs = coordinate_utils.create_wcs(self.ra, self.dec, 500, 600, config)
                _, y = coordinate_utils.sky_to_pixel(self.ra, self.dec + 0.05, wcs)
                self.assertAlmostEqual(float(y), 600 - 0.05 / SCALE, delta=0.5)

    def test_unsolved_image_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'plate-solved'):
            self.load_config(reference_image=self.reference_image())


class TestModes(FieldplacerTestCase):

    def test_centred_is_default_and_prints_no_debug(self):
        logging.disable(logging.NOTSET)
        with self.assertLogs(predict_target_precision.logger, 'INFO') as logs:
            output = self.run_main('--target', str(TARGET))
        self.assertTrue(any('Precision: ' in line for line in logs.output))
        self.assertTrue(output.rstrip().endswith('=' * 60), output)

    def test_centred_matches_optimiser_at_centre(self):
        # Block the bottom of the detector, as bad pixels should rule out stars here too
        config = self.load_config()
        bad_pixel_map = np.zeros((HEIGHT, WIDTH), bool)
        bad_pixel_map[:400] = True
        target = gaia_queries.get_target_properties(TARGET, config)
        ra, dec = coordinate_utils.propagate_to_now(target)
        stars = gaia_queries.get_field_jmag(TARGET, config, calculate_expansion_factor(config))
        stars = stars[(stars['j_m'] > 12.0 - 0.6) & (stars['j_m'] < 12.0 + 4.2)]
        self.assertGreater(len(stars), 4)
        model, stars = prepare_model(target, stars, config)
        expected = optimization.test_single_position(
            WIDTH / 2, HEIGHT / 2, ra, dec, stars, config, bad_pixel_map, WIDTH, HEIGHT, 6, 10, model)
        self.assertEqual(expected['n_comp'], 4)

        logging.disable(logging.NOTSET)
        with self.assertLogs(predict_target_precision.logger, 'INFO') as logs, \
                mock.patch.object(predict_target_precision, 'create_wcs', wraps=coordinate_utils.create_wcs) as wcs:
            predict_target_precision.predict(TARGET, config, bad_pixel_map)
        np.testing.assert_allclose(wcs.call_args.args[:4], (ra, dec, WIDTH / 2, HEIGHT / 2), atol=1e-8)
        output = '\n'.join(logs.output)
        self.assertIn('Number of comparison stars: 4', output)
        self.assertIn(f"Precision: {expected['precision']:.6f} in 10 min", output)

    def test_map_and_viz_single(self):
        self.run_main('--target', str(TARGET), '--optimize', '--save', '--map', '--viz')
        folder = f'{TARGET}_{self.today}'
        self.assertEqual(self.files(), [
            f'{folder}/optimization_{TARGET}.json',
            f'{folder}/optimization_viz_{TARGET}_spirit_clean.png',
            f'{folder}/precision_map_{TARGET}_spirit_clean.fits',
            f'{folder}/precision_map_{TARGET}_spirit_clean.png',
        ])

    def test_viz_with_one_comparison_star(self):
        conn = sqlite3.connect(self.dir / 'gaia.db')
        for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall():
            conn.execute(f"DELETE FROM '{table}' WHERE source_id != {TARGET}")
        conn.execute("INSERT INTO '-61_-60' VALUES (1, '1', ?, ?, 0, 0, 14, 5000, 12.5)", (self.ra + 0.02, self.dec))
        conn.commit()
        conn.close()
        self.run_main('--target', str(TARGET), '--optimize', '--viz')
        self.assertEqual(len(self.files()), 1)

    def test_astroquery_imports_after_gaia_queries(self):
        # In a new process, as the failure depends on which module is imported first
        subprocess.run([sys.executable, '-c', 'import fieldplacer.gaia_queries; import astroquery.skyview'],
                       check=True, capture_output=True)


class TestOnlineGaia(FieldplacerTestCase):

    def setUp(self):
        super().setUp()
        os.environ['GAIADATABASEPATH'] = str(self.dir / 'missing' / 'gaia.db')

        target = Table({'source_id': [TARGET], 'ra': [self.ra], 'dec': [self.dec], 'pmra': [0.0],
                        'pmdec': [0.0], 'ref_epoch': [2015.5], 'phot_g_mean_mag': [15.0], 'j_m': [12.0]})
        target['teff_val'] = MaskedColumn([0.0], mask=[True])
        field = Table({'source_id': [1, 2], 'ra': [self.ra + 0.02, self.ra - 0.02],
                       'dec': [self.dec + 0.01] * 2, 'pmra': [0.0] * 2, 'pmdec': [0.0] * 2,
                       'ref_epoch': [2015.5] * 2, 'phot_g_mean_mag': [14.5, 15.0], 'j_m': [12.5, 13.0], 'teff_val': [5000.0] * 2},
                      masked=True)  # as the archive returns

        self.queries = []

        def launch_job_async(adql):
            self.queries.append(adql)
            table = field if 'BETWEEN' in adql else target
            return types.SimpleNamespace(get_results=lambda: table.copy())

        patch = mock.patch.dict(sys.modules, {
            'astroquery.gaia': types.SimpleNamespace(
                Gaia=types.SimpleNamespace(launch_job_async=launch_job_async))})
        patch.start()
        self.addCleanup(patch.stop)

    def test_all_outputs_without_local_database(self):
        self.run_main('--target', str(TARGET), '--optimize', '--save', '--map', '--viz', use_local_db=False)
        self.assertEqual(len(self.files()), 4)

    def test_online_archive_is_used_if_there_is_no_database(self):
        del os.environ['GAIADATABASEPATH']
        with mock.patch.object(gaia_queries, 'DEFAULT_DB_PATH', str(self.dir / 'missing.db')):
            output = self.run_main('--target', str(TARGET), '--optimize', use_local_db=None)
        self.assertIn('online Gaia archive', output)
        self.assertEqual(len(self.queries), 3)  # target, field, and stars close to the target

    def test_missing_database_is_explained(self):
        # The user expects the database, so the much slower archive must not be used without saying so
        for setting in (None, True):
            error = io.StringIO()
            with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                self.run_main('--target', str(TARGET), '--optimize', use_local_db=setting)
            self.assertIn('Gaia database was not found', error.getvalue())
        self.assertEqual(self.queries, [])

    def test_archive_is_asked_once_for_each_set_of_stars(self):
        self.run_main('--target', str(TARGET), '--optimize', '--viz', use_local_db=False)
        self.assertEqual(len(self.queries), len(set(self.queries)))
        self.assertEqual(len(self.queries), 3)

    def test_centred_without_local_database(self):
        logging.disable(logging.NOTSET)
        with self.assertLogs(predict_target_precision.logger, 'INFO') as logs:
            self.run_main('--target', str(TARGET), use_local_db=False)
        self.assertTrue(any('Precision: ' in line for line in logs.output))

    def test_missing_teff_uses_fallback(self):
        config = self.load_config(use_local_db=False, teff_fallback=2800.0)
        target = gaia_queries.get_target_properties(TARGET, config, use_local_db=False)
        self.assertEqual(target['teff_val'], 2800.0)


class TestSettings(FieldplacerTestCase):

    def test_named_bad_pixel_map_is_used(self):
        self.assertIn(f'Using: {self.clean_bpm}', self.run_main('--target', str(TARGET), '--optimize'))

    def test_bad_pixel_map_can_be_given_on_the_command_line(self):
        other = self.dir / 'other.fits'
        other.write_bytes(self.clean_bpm.read_bytes())
        self.assertIn(f'Using: {other}',
                      self.run_main('--target', str(TARGET), '--optimize', '--bad-pixel-map', str(other)))
        # Or by the name of a supplied one
        self.assertIn(f"Using: {DATA_DIR / 'bad_pixel_maps' / SUPPLIED_MAP}",
                      self.run_main('--target', str(TARGET), '--optimize', '--bad-pixel-map', SUPPLIED_MAP))
        # The user's own files are used before supplied ones
        own = self.dir / 'home' / 'bad_pixel_maps' / SUPPLIED_MAP
        own.parent.mkdir(parents=True)
        own.write_bytes(self.clean_bpm.read_bytes())
        self.assertIn(f'Using: {own}',
                      self.run_main('--target', str(TARGET), '--optimize', '--bad-pixel-map', SUPPLIED_MAP))

    def test_missing_bad_pixel_map_is_explained(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.run_main('--target', str(TARGET), '--optimize', '--bad-pixel-map', 'nosuch.fits')
        self.assertIn('not found', error.getvalue())

    def test_old_bad_pixel_map_setting_is_not_ignored_silently(self):
        self.assertIn('use_latest_BPM', self.run_main('--target', str(TARGET), use_latest_BPM=True))

    def test_where_results_go(self):
        with mock.patch.dict(os.environ, {'FIELDPLACER_RUNS_DIR': str(self.dir / 'elsewhere')}):
            self.assertEqual(get_runs_dir({}), self.dir / 'elsewhere')
            self.assertEqual(get_runs_dir({'runs_dir': str(self.runs)}), self.runs)
        self.assertEqual(get_runs_dir({}), Path.cwd() / 'fieldplacer_runs')

    def test_no_settings_file_is_needed(self):
        with contextlib.redirect_stdout(io.StringIO()):
            config = load_config()
        self.assertEqual((config['instrument'], config['precision_model']), ('spirit', 'mphot'))
        self.assertEqual(Path(config['detector']['bad_pixel_map_path']).name, SUPPLIED_MAP)
        self.assertEqual(load_bad_pixel_map(config).sum(), 1714)

    def test_settings_file_in_the_users_folder(self):
        self.write_config(aperture={'radius_pixels': 9})
        (self.dir / 'home').mkdir()
        (self.dir / 'config.json').rename(self.dir / 'home' / 'config.json')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(load_config()['aperture']['radius_pixels'], 9)


class TestCommand(unittest.TestCase):

    def test_version_and_help(self):
        for arguments, expected in ((['--version'], fieldplacer.__version__), (['--help'], 'fieldplacer setup'),
                                    (['setup', '--help'], 'usage: fieldplacer setup')):
            with self.subTest(arguments):
                result = subprocess.run([sys.executable, '-m', 'fieldplacer', *arguments], capture_output=True, text=True)
                self.assertEqual((result.returncode, result.stderr), (0, ''))
                self.assertIn(expected, result.stdout)


class TestBatch(FieldplacerTestCase):

    def setUp(self):
        super().setUp()
        self.target_list = self.dir / 'targets.txt'
        self.target_list.write_text(f'a b {TARGET:012}\n')

    def batch(self, *args, **config_changes):
        return self.run_main('--batch', str(self.target_list), '--optimize', '--save', '--viz', '--map',
                             *args, **config_changes)

    def start_batch_on(self, date):
        """Run a one-target batch, then rename it as if it had been started on another date."""
        self.batch()
        batch_dir = self.runs / f'batch_{date}'
        (self.runs / f'batch_{self.today}').rename(batch_dir)
        (batch_dir / f'batch_summary_{self.today}.csv').rename(batch_dir / f'batch_summary_{date}.csv')
        self.target_list.write_text(f'a b {TARGET:012}\na b 000001000\n')
        return batch_dir / f'batch_summary_{date}.csv'

    def test_files_go_in_target_folder(self):
        self.batch()
        self.assertEqual({str(Path(f).parent) for f in self.files()},
                         {f'{TARGET}_{self.today}', f'batch_{self.today}'})
        self.assertEqual(len(self.files()), 6)

    def test_resume_keeps_bad_pixel_map_and_folder(self):
        summary = self.start_batch_on('20260101')
        self.batch('--resume', '20260101', '--bad-pixel-map', SUPPLIED_MAP)
        with open(summary) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(row['gaia_id'], row['status'], row['bad_pixel_map']) for row in rows],
                         [(str(TARGET), 'SUCCESS', str(self.clean_bpm)), ('1000', 'SUCCESS', str(self.clean_bpm))])
        self.assertEqual(len(list((self.runs / '1000_20260101').iterdir())), 4)
        self.assertFalse((self.runs / f'1000_{self.today}').exists())

    def test_resume_finds_a_supplied_map(self):
        # Saved without the place where fieldplacer is installed, so that results can be moved and shared
        self.assertEqual(short_path(DATA_DIR / 'bad_pixel_maps' / SUPPLIED_MAP), SUPPLIED_MAP)
        self.batch('--bad-pixel-map', SUPPLIED_MAP)
        metadata = json.loads((self.runs / f'batch_{self.today}' / 'batch_metadata.json').read_text())
        self.assertEqual(metadata['bad_pixel_map'], SUPPLIED_MAP)
        self.target_list.write_text(f'a b {TARGET:012}\na b 000001000\n')
        self.assertIn(f"Using: {DATA_DIR / 'bad_pixel_maps' / SUPPLIED_MAP}", self.batch('--resume', self.today))

    def test_resume_stops_if_bad_pixel_map_is_missing(self):
        summary = self.start_batch_on('20260101')
        before = summary.read_text()
        self.clean_bpm.unlink()
        self.assertIn('Original bad pixel map not found', self.batch('--resume', '20260101'))
        self.assertEqual(summary.read_text(), before)


if __name__ == '__main__':
    unittest.main()
