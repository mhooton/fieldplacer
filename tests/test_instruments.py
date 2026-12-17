"""
Tests for using fieldplacer with any instrument: profiles, FITS headers, the setup program and the
precision models. They need no network, server or Gaia database. From the top of the repository, run:

    pip install -e ".[image]"
    python -m unittest discover tests

Tests that need mphot, twirl or photutils are skipped if they are not installed.
"""
import contextlib
import csv
import importlib.util
import io
import json
import logging
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fieldplacer import HEIGHT, TARGET, WIDTH, FieldplacerTestCase

from fieldplacer import (bad_pixel_handling, batch_processing, blends, coordinate_utils, fits_reader, gaia_queries,
                         image_analysis, instrument_profile, noise_model, observatories, optimization,
                         precision_models, predict_target_precision, setup_instrument)
from fieldplacer.comparison_star_selection import (aperture_on_detector, calculate_expansion_factor,
                                                   select_comparison_stars)
from fieldplacer.config import load_config
from fieldplacer.instrument_profile import MATRIX, describe_matrix, matrix_from_angles

HAS_MPHOT = importlib.util.find_spec('mphot') is not None
HAS_IMAGE_TOOLS = all(importlib.util.find_spec(name) for name in ('twirl', 'photutils'))

ORIENTATIONS = [(0, False), (0, True), (30, False), (90, True), (123, False), (180, True), (270, False)]


def make_profile(**changes):
    """Make a valid profile of an invented instrument. Changes are section__key=value."""
    profile = {
        'format_version': 1, 'name': 'test', 'band': 'RP',
        'detector': {'width_pixels': 900, 'height_pixels': 500, 'pixel_scale_arcsec': 0.6, 'rotation_deg': 0,
                     'mirrored': False},
        'aperture': {'radius_pixels': 5}, 'optimization': {'grid_spacing_pixels': 60},
        'telescope': {'primary_diameter_m': 1.0, 'secondary_diameter_m': 0.3, 'altitude_m': 2400},
        'camera': {'read_noise_e': 7, 'dark_current_e_per_s': 0.1, 'well_depth_e': 60000, 'readout_time_s': 10},
        'throughput': {'efficiency': 0.5, 'filter': 'r'}, 'conditions': {'seeing_arcsec': 1.5},
        'precision': {'model': 'ranking'},
    }
    for name, value in changes.items():
        instrument_profile.set_value(profile, name.replace('__', '.'), value)
    return profile


def standard_header(matrix=None, **cards):
    """Make a header with a plate solution."""
    header = fits.Header()
    if matrix is not None:
        header.update(CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CRVAL1=150.0, CRVAL2=-30.0, CRPIX1=450.0, CRPIX2=250.0,
                      CD1_1=matrix[0][0], CD1_2=matrix[0][1], CD2_1=matrix[1][0], CD2_2=matrix[1][1])
    header.update(cards)
    return header


class InstrumentTestCase(FieldplacerTestCase):
    """Adds Gaia colours to the database, and ways to use a profile."""

    def setUp(self):
        super().setUp()
        conn = sqlite3.connect(self.dir / 'gaia.db')
        for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall():
            conn.execute(f"ALTER TABLE '{table}' ADD COLUMN g_rp")
            conn.execute(f"ALTER TABLE '{table}' ADD COLUMN bp_rp")
            # Give each star a different RP magnitude, between 12.3 and 15.8
            conn.execute(f"UPDATE '{table}' SET phot_g_mean_mag = j_m + 1.2, g_rp = 0.5, bp_rp = 1.0")
        conn.commit()
        conn.close()

    def save_profile(self, profile, name='test'):
        path = self.dir / f'{name}.json'
        path.write_text(json.dumps(profile))
        return str(path)

    def profile_config(self, profile=None, **changes):
        path = self.save_profile(profile or make_profile(**changes))
        with contextlib.redirect_stdout(io.StringIO()):
            return load_config(self.write_config(), instrument=path)

    def optimise(self, config, bad_pixel_map=None):
        if bad_pixel_map is None:
            bad_pixel_map = bad_pixel_handling.load_bad_pixel_map(config)
        return optimization.optimize_target_position(TARGET, config, bad_pixel_map, n_jobs=1)


class TestOrientation(unittest.TestCase):

    def test_angles_describe_the_image_as_documented(self):
        centre = (450, 250)

        def direction(rotation, mirrored, east, north):
            """Which way an offset on the sky goes on the image."""
            matrix = matrix_from_angles(0.5, rotation, mirrored)
            wcs = WCS(standard_header(matrix))
            star = coordinate_utils.offset_to_sky(east / 3600, north / 3600, 150.0, -30.0)
            x, y = wcs.all_world2pix(*star, 1)
            return round(float(x) - centre[0]), round(float(y) - centre[1])

        # North up and east left, as on the sky
        self.assertEqual(direction(0, False, 0, 10), (0, 20))
        self.assertEqual(direction(0, False, 10, 0), (-20, 0))
        # Mirrored: east right
        self.assertEqual(direction(0, True, 10, 0), (20, 0))
        # Top of the image is east
        self.assertEqual(direction(90, False, 10, 0), (0, 20))
        self.assertEqual(direction(90, False, 0, 10), (20, 0))
        # Upside down
        self.assertEqual(direction(180, False, 0, 10), (0, -20))
        self.assertEqual(direction(180, False, 10, 0), (20, 0))

    def test_round_trip(self):
        for rotation, mirrored in ORIENTATIONS:
            with self.subTest(rotation=rotation, mirrored=mirrored):
                matrix = matrix_from_angles(0.7, rotation, mirrored)
                np.testing.assert_allclose(describe_matrix(matrix), (0.7, rotation, mirrored), atol=1e-9)
                turned = instrument_profile.rotate_matrix(matrix, 25)
                np.testing.assert_allclose(describe_matrix(turned), (0.7, (rotation + 25) % 360, mirrored), atol=1e-9)

    def test_field_of_view_encloses_a_turned_detector(self):
        box = instrument_profile.field_of_view(matrix_from_angles(0.6, 90, False), 900, 500)
        self.assertAlmostEqual(box['width_arcmin'], 5.0)
        self.assertAlmostEqual(box['height_arcmin'], 9.0)


class TestProfile(InstrumentTestCase):

    def test_supplied_profiles_are_valid(self):
        self.assertIn('spirit', instrument_profile.available_instruments())
        for name in instrument_profile.available_instruments():
            with self.subTest(name):
                profile = instrument_profile.load_profile(name)
                self.assertEqual(profile['name'], name)
                # They also have everything mphot needs
                instrument_profile.set_value(profile, 'precision.model', 'mphot')
                self.assertEqual(instrument_profile.find_problems(profile), [])

    def test_spirit_profile_matches_reference_image(self):
        expected = self.load_config()
        profile = instrument_profile.load_profile('spirit')
        instrument_profile.set_value(profile, 'optimization.grid_spacing_pixels', 80)
        config = self.profile_config(profile)
        self.assertEqual(config['wcs'], expected['wcs'])

        bad_pixel_map = np.zeros((HEIGHT, WIDTH), bool)
        bad_pixel_map[::97, ::89] = True
        before, after = self.optimise(expected, bad_pixel_map), self.optimise(config, bad_pixel_map)
        self.assertEqual(after['precision_model'], 'mphot')
        # The target moves between the two runs, though only in the last few digits
        moving = {'target_ra', 'target_dec', 'detector_center_ra', 'detector_center_dec'}
        for key in set(before) - {'precision_map'} - moving:
            self.assertEqual(before[key], after[key], key)
        for key in moving:
            self.assertAlmostEqual(float(before[key]), float(after[key]), places=9)

    def test_settings_in_config_file_do_not_affect_other_instruments(self):
        # config.json describes SPIRIT, so its aperture and limits must not be used
        config = self.profile_config()
        self.assertEqual(config['aperture']['radius_pixels'], 5)
        self.assertEqual(config['detector']['bad_pixel_map_path'], '')
        self.assertNotIn('reference_image', config)
        self.assertEqual(config['runs_dir'], str(self.runs))

    def test_instrument_can_be_named_in_config_file(self):
        with contextlib.redirect_stdout(io.StringIO()):
            config = load_config(self.write_config(instrument=self.save_profile(make_profile())))
        self.assertEqual((config['instrument'], config['band']), ('test', 'RP'))

    def test_every_problem_is_reported(self):
        profile = make_profile(detector__width_pixels=-5, aperture__radius_pixels='big', band='K',
                               camera__readnoise=3, precision__model='mphot')
        del profile['telescope']['altitude_m'], profile['detector']['mirrored']
        problems = '\n'.join(instrument_profile.find_problems(profile))
        for expected in ('Detector width', 'must be a number', 'must be one of J, G, BP, RP', 'camera.readnoise',
                         'telescope.altitude_m is missing', 'detector.mirrored is missing'):
            self.assertIn(expected, problems)

    def test_inconsistent_settings_are_rejected(self):
        cases = {
            'smaller than the primary': dict(telescope__secondary_diameter_m=1.5),
            'no room': dict(aperture__radius_pixels=245),
            'not both': dict(detector__matrix_deg_per_pixel=[[1e-4, 0], [0, 1e-4]]),
            'longer than the longest': dict(exposure__min_s=50, exposure__max_s=10),
            'must be one of mphot, ranking': dict(precision__model='spirit_tree'),
            'format_version': dict(format_version=99),
        }
        for message, changes in cases.items():
            with self.subTest(message):
                self.assertIn(message, '\n'.join(instrument_profile.find_problems(make_profile(**changes))))

    def test_values_edited_by_hand_are_converted(self):
        path = self.save_profile(make_profile(detector__mirrored='no', detector__flips_at_meridian='No',
                                              detector__width_pixels=900.0, detector__pixel_scale_arcsec='0.6',
                                              throughput__efficiency='0.5'))
        profile = instrument_profile.load_profile(path)
        self.assertIs(profile['detector']['mirrored'], False)
        self.assertIs(profile['detector']['flips_at_meridian'], False)
        self.assertIs(type(profile['detector']['width_pixels']), int)
        self.assertEqual((profile['detector']['pixel_scale_arcsec'], profile['throughput']['efficiency']), (0.6, 0.5))
        self.assertIn('must be text', str(instrument_profile.find_problems(make_profile(throughput__filter=3))))

    def test_copied_profile_takes_its_new_name(self):
        # Otherwise its results would overwrite those of the original
        path = self.save_profile(make_profile(), name='copy')
        self.assertEqual(instrument_profile.load_profile(path)['name'], 'copy')

    def test_unknown_instrument_lists_those_available(self):
        with self.assertRaisesRegex(FileNotFoundError, 'spirit'):
            instrument_profile.load_profile('nosuch')

    def test_default_grid_is_manageable(self):
        self.assertEqual(instrument_profile.default_grid_spacing(WIDTH, HEIGHT), 3)
        spacing = instrument_profile.default_grid_spacing(9000, 9000)
        self.assertLessEqual((9000 / spacing) ** 2, instrument_profile.MAX_DEFAULT_POSITIONS)


class TestFitsReader(FieldplacerTestCase):

    matrix = matrix_from_angles(0.5, 12, True)

    def write(self, *hdus, name='image.fits'):
        path = self.dir / name
        fits.HDUList(list(hdus)).writeto(path, overwrite=True)
        return path

    def read(self, header, shape=(500, 900)):
        return fits_reader.read_header(fits_reader.find_image(self.write(fits.PrimaryHDU(np.zeros(shape), header)))[0])

    def test_image_is_found_wherever_it_is(self):
        data = np.arange(500 * 900, dtype='f4').reshape(500, 900)
        header = standard_header(self.matrix)
        primary = fits.PrimaryHDU(header=fits.Header({'APTDIA': 400.0}))
        files = {
            'primary': [fits.PrimaryHDU(data, standard_header(self.matrix, APTDIA=400.0))],
            'extension': [primary, fits.ImageHDU(data, header)],
            'compressed': [primary, fits.CompImageHDU(data, header, quantize_level=0)],
            'science and mask': [primary, fits.ImageHDU(np.zeros((500, 900)), name='MASK'),
                                 fits.ImageHDU(data, header, name='SCI')],
            'cube': [fits.PrimaryHDU(np.stack([data, data * 0]), standard_header(self.matrix, APTDIA=400.0))],
        }
        for name, hdus in files.items():
            with self.subTest(name):
                found, image, _ = fits_reader.find_image(self.write(*hdus))
                np.testing.assert_array_equal(image, data)
                draft = fits_reader.read_header(found)
                self.assertEqual((draft.values['detector.width_pixels'], draft.values['detector.height_pixels']),
                                 (900, 500))
                np.testing.assert_allclose(describe_matrix(draft.values[MATRIX]), (0.5, 12, True), atol=1e-4)
                self.assertEqual(draft.values['telescope.primary_diameter_m'], 0.4)

    def test_several_images_need_a_choice(self):
        path = self.write(fits.PrimaryHDU(), fits.ImageHDU(np.zeros((50, 60)), name='CHIP1'),
                          fits.ImageHDU(np.ones((70, 80)), name='CHIP2'))
        with self.assertRaisesRegex(ValueError, 'CHIP1.*CHIP2'):
            fits_reader.find_image(path)
        for extension in ('2', 'chip2'):
            self.assertEqual(fits_reader.find_image(path, extension)[1].shape, (70, 80))
        with self.assertRaisesRegex(ValueError, 'no image extension'):
            fits_reader.find_image(path, 'CHIP9')

    def test_file_without_an_image(self):
        with self.assertRaisesRegex(ValueError, 'no image'):
            fits_reader.find_image(self.write(fits.PrimaryHDU()))

    def test_units_are_recognised(self):
        # SPECULOOS has recorded the same focal length in millimetres and in metres
        for focal, diameter in ((8000.0, 1000.0), (8.0, 1.0)):
            with self.subTest(focal=focal):
                draft = self.read(standard_header(XPIXSZ=12.0, FOCALLEN=focal, APTDIA=diameter))
                self.assertAlmostEqual(draft.values['detector.pixel_scale_arcsec'], 0.3094, places=4)
                self.assertEqual(draft.values['telescope.primary_diameter_m'], 1.0)

    def test_blank_values_are_ignored(self):
        draft = self.read(standard_header(FOCALLEN=0.0, XPIXSZ=12.0, APTDIA=0, RDNOISE='unknown', SITEELEV=True))
        self.assertEqual(set(draft.values), {'detector.width_pixels', 'detector.height_pixels'})

    def test_diameter_of_very_large_and_very_small_telescopes(self):
        draft = self.read(standard_header(TELDIAM=10.4))
        self.assertEqual(draft.values['telescope.primary_diameter_m'], 10.4)
        # 10.4 m or 10.4 mm, and 36 m or 36 mm, are both possible
        self.assertIn('telescope.primary_diameter_m', draft.doubts)
        self.assertIn('telescope.primary_diameter_m', self.read(standard_header(TELDIAM=36.0)).doubts)
        self.assertNotIn('telescope.primary_diameter_m', self.read(standard_header(TELDIAM=3.6)).doubts)

    def test_largest_value_in_the_image_is_not_the_saturation_level(self):
        self.assertNotIn('camera.well_depth_e', self.read(standard_header(EGAIN=1.5, DATAMAX=3210.7)).values)

    def test_unusual_axes(self):
        # The same orientation, described with the axes swapped, and in galactic coordinates
        (a, b), (c, d) = self.matrix
        usual = WCS(standard_header(self.matrix))
        swapped = WCS(standard_header([[c, d], [a, b]], CTYPE1='DEC--TAN', CTYPE2='RA---TAN', CRVAL1=-30.0,
                                      CRVAL2=150.0))
        centre = SkyCoord(150.0, -30.0, unit='deg')
        turn = centre.position_angle(SkyCoord(0, 90, unit='deg', frame='galactic').icrs).deg
        matrix = instrument_profile.rotate_matrix(self.matrix, -turn)
        galactic = WCS(standard_header(matrix, CTYPE1='GLON-TAN', CTYPE2='GLAT-TAN', CRVAL1=centre.galactic.l.deg,
                                       CRVAL2=centre.galactic.b.deg))
        for name, wcs in (('usual', usual), ('swapped', swapped), ('galactic', galactic)):
            with self.subTest(name):
                matrix, error = fits_reader.matrix_from_wcs(wcs, 900, 500)
                np.testing.assert_allclose(describe_matrix(matrix), (0.5, 12, True), atol=0.01)
                self.assertLess(error, 0.1)
                self.assertEqual(fits_reader.has_ra_dec_axes(wcs), name == 'usual')

    def test_missing_and_placeholder_solutions_are_not_used(self):
        headers = {
            'none': standard_header(),
            # As written by SPECULOOS before plate-solving
            'pixels': standard_header(CTYPE1='PIXEL', CTYPE2='PIXEL', CD1_1=1.0, CD1_2=0.0, CD2_1=0.0, CD2_2=1.0),
            'one degree per pixel': standard_header([[1, 0], [0, 1]]),
            'no scale': standard_header(CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CRVAL1=1.0, CRVAL2=1.0),
        }
        for name, header in headers.items():
            with self.subTest(name):
                self.assertNotIn(MATRIX, self.read(header).values)

    def test_solution_that_disagrees_with_the_optics_is_doubted(self):
        good = self.read(standard_header(self.matrix, XPIXSZ=12.0, FOCALLEN=4950.0))
        self.assertNotIn(MATRIX, good.doubts)
        bad = self.read(standard_header(self.matrix, XPIXSZ=12.0, FOCALLEN=4000.0))
        self.assertIn(MATRIX, bad.doubts)

    def test_rectangular_pixels(self):
        matrix = np.array([[-1e-4, 0], [0, 2e-4]])
        draft = self.read(standard_header(matrix))
        box = instrument_profile.field_of_view(draft.values[MATRIX], 900, 500)
        self.assertAlmostEqual(box['width_arcmin'], 900 * 1e-4 * 60)
        self.assertAlmostEqual(box['height_arcmin'], 500 * 2e-4 * 60)

    def test_distortion_is_fitted_and_reported(self):
        header = standard_header(self.matrix, CTYPE1='RA---TAN-SIP', CTYPE2='DEC--TAN-SIP', A_ORDER=2, B_ORDER=2,
                                 A_2_0=2e-5, A_1_1=0.0, A_0_2=0.0, B_2_0=0.0, B_1_1=0.0, B_0_2=2e-5)
        draft = self.read(header)
        self.assertTrue(any('distortion' in note for note in draft.notes))
        wcs = fits_reader.read_wcs(fits_reader.find_image(self.dir / 'image.fits')[0])
        _, error = fits_reader.matrix_from_wcs(wcs, 900, 500)
        self.assertTrue(2 < error < 6, error)
        self.assertFalse(any('distortion' in note for note in self.read(standard_header(self.matrix)).notes))

    def test_distant_reference_pixel(self):
        # One chip of a mosaic, where north at the reference pixel is not north at the chip
        header = standard_header(self.matrix, CRPIX1=9000.0, CRVAL2=-75.0)
        wcs = WCS(header)
        matrix, error = fits_reader.matrix_from_wcs(wcs, 900, 500)
        self.assertLess(error, 0.2)
        ra, dec = wcs.all_pix2world([450, 450], [250, 350], 0)
        east, north = coordinate_utils.sky_to_offset(ra[1], dec[1], ra[0], dec[0])
        np.testing.assert_allclose(matrix @ [0, 100], [east, north], rtol=2e-3, atol=1e-6)
        self.assertGreater(abs(describe_matrix(matrix)[1] - 12), 1)

    def test_position_formats(self):
        for cards in (dict(RA=150.5, DEC=-30.25), dict(OBJCTRA='10 02 00', OBJCTDEC='-30 15 00'),
                      dict(RA='10:02:00.0', DEC='-30:15:00'), dict(RA='150.5', DEC='-30.25'),
                      dict(RA='', DEC='', TELRA='10:02:00', TELDEC='-30:15:00')):
            with self.subTest(cards):
                np.testing.assert_allclose(fits_reader.read_pointing(fits.Header(cards)), (150.5, -30.25))
        self.assertIsNone(fits_reader.read_pointing(fits.Header({'RA': 0.0, 'DEC': 0.0})))
        self.assertIsNone(fits_reader.read_pointing(fits.Header({'RA': 'unknown', 'DEC': 'unknown'})))

    def test_gain(self):
        draft = self.read(standard_header(GAIN=2.0, SATURATE=50000.0))
        self.assertEqual(draft.values['camera.well_depth_e'], 100000.0)
        self.assertIn('camera.well_depth_e', draft.doubts)
        draft = self.read(standard_header(EGAIN=1.5, GAIN=100, SATURATE=50000.0))
        self.assertEqual(draft.values['camera.well_depth_e'], 75000.0)
        self.assertNotIn('camera.well_depth_e', draft.doubts)

    def test_filters(self):
        for name, curve in (('zYJ', 'zYJ'), ('I+z', 'I+z'), ("g'", 'g'), ('SDSS r', 'r'), ('ip', 'i'), ('Clear', 'clear'),
                            ('r.MP9601', 'r'), ('HSC-i', 'i'), ('z#623', 'z'), ('r DECam SDSS c0002 6415.0 1480.0', 'r'),
                            # Johnson-Cousins filters are not the same as the Sloan ones with the same letter
                            ('R', 'Generic/Bessell.R'), ('I', 'Generic/Bessell.I'), ('V', 'Generic/Bessell.V'),
                            ('R#642', 'Generic/Bessell.R'), ('Rc', 'Generic/Cousins.R')):
            with self.subTest(name):
                draft = self.read(standard_header(FILTER=name))
                self.assertEqual(draft.values.get('throughput.filter'), curve)
                self.assertEqual('throughput.filter' in draft.doubts, name != curve and curve != 'clear')
        # zs is narrower than z, so must not be taken for it, and nor must VISTA's Z
        for name in ('zs', 'Z', 'G', 'Halpha', 'NB_659', 'Luminance'):
            with self.subTest(name):
                draft = self.read(standard_header(FILTER=name))
                self.assertNotIn('throughput.filter', draft.values)
                self.assertTrue(any(name in note for note in draft.notes))

    def test_filter_wheels(self):
        for cards, curve in ((dict(FILTER1='open1-6', FILTER2='r_G0303'), 'r'), (dict(FILTER='rp', FILTER1='air'), 'r'),
                             (dict(FILTER1='Clear', FILTER2='Empty'), 'clear')):
            with self.subTest(cards):
                self.assertEqual(self.read(standard_header(**cards)).values.get('throughput.filter'), curve)

    def test_units_in_comments(self):
        for keyword, value, comment, setting, expected in (
                ('DARKCUR', 3.6, 'Dark current (e-/pixel/hour)', 'camera.dark_current_e_per_s', 0.001),
                ('DARKCUR', 3.6, '[electrons/s/pixel] Dark current', 'camera.dark_current_e_per_s', 3.6),
                ('RDNOISE', 4.0, '[ADU] Read noise', 'camera.read_noise_e', 8.0),
                ('RDNOISE', 4.0, 'Read noise (electrons)', 'camera.read_noise_e', 4.0)):
            with self.subTest(comment):
                header = standard_header(EGAIN=2.0)
                header[keyword] = (value, comment)
                self.assertAlmostEqual(self.read(header).values[setting], expected)
        for comment, expected, doubted in (('[e-/ADU] Gain', 4.0, False), ('electrons per ADU', 4.0, False),
                                           ('ADU/e-', 0.25, False), ('Gain', 4.0, True)):
            with self.subTest(comment):
                gain, _, doubt = fits_reader.read_gain(fits.Header([('GAIN', 4.0, comment)]))
                self.assertAlmostEqual(gain, expected)
                self.assertEqual(bool(doubt), doubted)

    def test_camera_gain_settings_are_not_gains(self):
        for cards in (dict(GAIN=100), dict(GAIN=0, SWCREATE='N.I.N.A. 3.1.2.9001 (x64)'),
                      dict(GAIN=26, SWCREATE="N.I.N.A. 3.1.2.9001 (x64)")):
            with self.subTest(cards):
                self.assertIsNone(fits_reader.read_gain(fits.Header(cards))[0])
        self.assertTrue(any('camera setting' in note for note in self.read(standard_header(GAIN=100)).notes))
        self.assertEqual(fits_reader.read_gain(fits.Header(dict(GAIN=26, EGAIN=0.8, SWCREATE='N.I.N.A.')))[0], 0.8)

    def test_several_amplifiers(self):
        draft = self.read(standard_header(GAINA=4.0, GAINB=5.0, RDNOISEA=7.0, RDNOISEB=8.0, SATURATA=44000.0,
                                          SATURATB=40000.0))
        self.assertEqual(draft.values['camera.read_noise_e'], 7.5)
        self.assertEqual(draft.values['camera.well_depth_e'], 4.5 * 40000)  # the first amplifier to saturate
        self.assertEqual(fits_reader.read_gain(fits.Header(dict(GAIN=0.0, T_GAIN1=3.0, T_GAIN2=4.0)))[0], 3.5)

    def test_binned_pixels(self):
        # XPIXSZ includes the binning, and PIXSIZE1 does not
        for cards in (dict(XPIXSZ=24.0), dict(PIXSIZE1=12.0), dict(XPIXSZ=24.0, PIXSIZE1=12.0), dict(CCDXPIXE=12e-6)):
            for binning in (dict(XBINNING=2, YBINNING=2), dict(CCDSUM='2 2')):
                with self.subTest(cards | binning):
                    scale, _ = fits_reader.read_pixel_scale(fits.Header(dict(FOCALLEN=8000.0, **cards, **binning)))
                    self.assertAlmostEqual(scale, 0.6188, places=4)
        # A header can also give the scale before binning
        self.assertNotIn(MATRIX, self.read(standard_header(self.matrix, PIXSCALE=0.25, CCDSUM='2 2')).doubts)
        self.assertIn(MATRIX, self.read(standard_header(self.matrix, PIXSCALE=0.25)).doubts)

    def test_orientation_that_was_not_measured(self):
        # Raw images can have a solution from where the telescope was told to point
        for rotation in (0, 90, 180, 270):
            self.assertIn(MATRIX, self.read(standard_header(matrix_from_angles(0.5, rotation, False))).doubts)
        self.assertNotIn(MATRIX, self.read(standard_header(matrix_from_angles(0.5, 0.2, False))).doubts)
        # SPECULOOS marks these axes as pixels, although the matrix is in degrees
        (a, b), (c, d) = matrix_from_angles(0.3094, 179.4, True)
        cards = dict(CTYPE1='PIXEL', CTYPE2='PIXEL', PC1_1=a, PC1_2=b, PC2_1=c, PC2_2=d, XPIXSZ=12.0)
        draft = self.read(standard_header(**cards, FOCALLEN=8000.0))
        np.testing.assert_allclose(describe_matrix(draft.values[MATRIX]), (0.3094, 179.4, True), atol=1e-3)
        self.assertIn(MATRIX, draft.doubts)
        self.assertNotIn(MATRIX, self.read(standard_header(**cards, FOCALLEN=4000.0)).values)

    def test_broken_distortion_terms(self):
        # Without its PV keywords, this kind of solution puts every pixel in the same place
        self.assertNotIn(MATRIX, self.read(standard_header(self.matrix, CTYPE1='RA---TPV', CTYPE2='DEC--TPV',
                                                           PV1_0=0.0, PV1_1=0.0, PV2_0=0.0, PV2_1=0.0)).values)

    def test_trimmed_images(self):
        # DATASEC is not always updated when an image is trimmed
        notes = self.read(standard_header(DATASEC='[1:850,1:500]', TRIMSEC='[1:900,1:500]')).notes
        self.assertFalse(any('see the sky' in note for note in notes))

    def test_known_telescopes(self):
        for cards, diameter, obstruction in (
                (dict(TELID='1m0a'), 1.0, None), (dict(TELID='0m4c', INSTRUME='sq35'), 0.35, 0.196),
                (dict(TELID='0m4a', INSTRUME='kb26'), 0.4, None), (dict(TELESCOP='ESO-NTT'), 3.58, 0.875),
                (dict(TELESCOP='ESO-VLT-U4'), 8.2, 0.94), (dict(TELESCOP='CTIO 4.0-m telescope'), 4.0, None),
                (dict(TELESCOP='1m0-06'), None, None), (dict(TELESCOP='Planewave CDK24'), None, None),
                (dict(FOCALLEN=800.0, FOCRATIO=4.0), 0.2, None)):
            with self.subTest(cards):
                values = self.read(standard_header(**cards)).values
                self.assertEqual(values.get('telescope.primary_diameter_m'), diameter)
                self.assertEqual(values.get('telescope.secondary_diameter_m'), obstruction)

    def test_altitude_from_position(self):
        sites = {'La Silla Observatory': (-29.257, -70.73, 2347.0), 'greenwich': (51.477, 0.0, 46.0)}
        def of_site(name):
            return EarthLocation.from_geodetic(sites[name][1], sites[name][0], sites[name][2])
        with mock.patch.object(observatories.EarthLocation, 'get_site_names', return_value=[*sites, '']), \
                mock.patch.object(observatories.EarthLocation, 'of_site', side_effect=of_site):
            for cards, expected in ((dict(SITELAT='-29 15 25', SITELONG='-70 43 48'), 2347),
                                    (dict(SITELAT=-29.257, SITELONG=289.27), 2347), (dict(OBSERVAT='greenwich'), 46),
                                    (dict(SITELAT=-33.0, SITELONG=-70.73), None), (dict(OBSERVAT='my garden'), None),
                                    (dict(OBSERVAT='greenwich', SITEELEV=60.0), 60)):
                with self.subTest(cards):
                    self.assertEqual(self.read(standard_header(**cards)).values.get('telescope.altitude_m'), expected)
        with mock.patch.object(observatories.EarthLocation, 'get_site_names', side_effect=OSError('offline')):
            self.assertNotIn('telescope.altitude_m', self.read(standard_header(OBSERVAT='greenwich')).values)

    def test_central_obstruction_from_collecting_area(self):
        area = np.pi / 4 * (1000.0 ** 2 - 280.0 ** 2)
        self.assertAlmostEqual(self.read(standard_header(APTDIA=1000.0, APTAREA=area))
                               .values['telescope.secondary_diameter_m'], 0.28, places=4)
        # The SPIRIT header gives the area of the whole mirror, which says nothing about the obstruction
        self.assertNotIn('telescope.secondary_diameter_m',
                         self.read(standard_header(APTDIA=1000.0, APTAREA=785000.0)).values)

    def test_binning_and_overscan_are_noted(self):
        notes = ' '.join(self.read(standard_header(XBINNING=2, YBINNING=2, DATASEC='[51:900,1:500]')).notes)
        self.assertIn('binned 2x2', notes)
        self.assertIn('850x500', notes)


class TestRealHeaders(FieldplacerTestCase):
    """
    Headers from well-used observatories, cameras and software.

    tests/data/headers.json holds only the keywords that describe the instrument. They are from the
    public Las Cumbres and ESO archives, astro_metadata_translator (CTIO, CFHT and Subaru), and
    SPECULOOS (MaxIm DL, Astra and Voyager, whose pointings have been replaced).
    """
    # Name: (scale, diameter, obstruction, altitude, read noise, dark current, saturation in electrons, filter)
    expected = {
        'LCO 2 m': (0.267, 2.0, None, 3051, 12.65, None, 120320, 'LasCumbres/LasCumbres.SDSS_rp'),
        'LCO 2 m raw': (0.267, 2.0, None, 3051, 12.65, None, 120320, 'LasCumbres/LasCumbres.SDSS_rp'),
        'LCO 1 m': (0.390, 1.0, None, 2030, 8.0, None, 127600, 'LasCumbres/LasCumbres.SDSS_rp'),
        'LCO 1 m raw': (0.389, 1.0, None, 2030, 8.0, None, None, 'LasCumbres/LasCumbres.SDSS_rp'),
        'LCO 0.35 m': (0.736, 0.35, 0.196, 2042, 3.15, 0.01, 46800, 'LasCumbres/LasCumbres.SDSS_rp'),
        'LCO 0.4 m': (0.573, 0.4, None, 2201, 14.5, None, 102400, 'LasCumbres/LasCumbres.SDSS_rp'),
        'ESO EFOSC': (0.241, 3.58, 0.875, 2377, 7.8, None, None, 'z'),
        'ESO FORS2': (0.252, 8.2, 0.94, 2648, 3.6, None, None, 'Generic/Bessell.I'),
        'ESO HAWKI': (0.106, 8.2, 0.94, 2648, None, None, 25000, None),
        'ESO OMEGACAM': (0.213, 2.61, 0.938, 2648, None, None, None, None),
        'ESO SOFI': (0.288, 3.58, 0.875, 2377, None, None, None, None),
        'ESO VIMOS': (0.205, 8.2, 0.94, 2648, 3.53, None, None, 'Generic/Bessell.R'),
        'ESO VIRCAM': (0.337, 4.1, 1.24, 2530, None, None, None, None),
        'ESO WFI': (None, None, None, None, None, None, None, None),
        'ESO SPECULOOS1': (0.345, 1.0, None, 2495, None, None, None, 'r'),
        'CTIO DECam': (0.263, 4.0, None, 2215, 7.098, None, 194586, None),
        'CFHT MegaCam': (0.187, 3.6, None, None, 4.0, 3.2 / 3600, 106167, 'i'),
        'Subaru HSC': (0.170, None, None, None, None, None, None, 'r'),
        'MaxIm DL and ACP': (0.348, 1.0, None, 2390, None, None, None, 'I+z'),
        'Astra': (0.309, 1.0, None, 2497, None, None, None, 'zYJ'),
        'Voyager': (0.699, None, None, None, None, None, None, 'r'),
    }

    def read(self, cards):
        header = fits.Header()
        for keyword, (value, comment) in cards.items():
            header[f'HIERARCH {keyword}' if len(keyword) > 8 else keyword] = (value, comment)
        with mock.patch.object(fits_reader, 'site_altitude', return_value=(None, None)):  # needs the internet
            return fits_reader.read_header(header)

    def test_documented_headers(self):
        """Headers made from the documentation of N.I.N.A. and the source code of INDI, which KStars uses."""
        nina = dict(GAIN=100, OFFSET=50, EGAIN=0.25, XPIXSZ=7.52, YPIXSZ=7.52, XBINNING=2, YBINNING=2, FOCALLEN=1200.0,
                    FOCRATIO=6.0, SITEELEV=250.0, FILTER='V', SWCREATE='N.I.N.A. 3.1.2.9001 (x64)')
        indi = dict(GAIN=100.0, PIXSIZE1=3.76, XPIXSZ=7.52, XBINNING=2, YBINNING=2, FOCALLEN=1200.0, APTDIA=200.0,
                    SCALE=1.2926, FILTER='V')
        for name, cards in (('N.I.N.A.', nina), ('INDI', indi)):
            with self.subTest(name):
                header = standard_header(NAXIS1=900, NAXIS2=500, **cards)
                with mock.patch.object(fits_reader, 'site_altitude', return_value=(None, None)):
                    values = fits_reader.read_header(header).values
                self.assertAlmostEqual(values['detector.pixel_scale_arcsec'], 1.2926, places=3)
                self.assertEqual(values['telescope.primary_diameter_m'], 0.2)
                self.assertEqual(values['throughput.filter'], 'Generic/Bessell.V')
                self.assertEqual(fits_reader.read_gain(header)[0], cards.get('EGAIN'))

    def test_every_header(self):
        headers = json.loads((Path(__file__).parent / 'data' / 'headers.json').read_text())
        self.assertEqual(set(headers), set(self.expected))
        names = ('telescope.primary_diameter_m', 'telescope.secondary_diameter_m', 'telescope.altitude_m',
                 'camera.read_noise_e', 'camera.dark_current_e_per_s', 'camera.well_depth_e', 'throughput.filter')
        for name, (scale, *expected) in self.expected.items():
            with self.subTest(name):
                values = self.read(headers[name]).values
                found = describe_matrix(values[MATRIX])[0] if MATRIX in values else \
                    values.get('detector.pixel_scale_arcsec')
                for label, value, wanted in zip(('scale', *names), (found, *map(values.get, names)), (scale, *expected)):
                    if isinstance(wanted, float) or (isinstance(wanted, int) and value is not None):
                        self.assertIsNotNone(value, label)
                        self.assertAlmostEqual(value / wanted, 1, delta=0.005, msg=label)
                    else:
                        self.assertEqual(value, wanted, label)


class TestAnyOrientation(InstrumentTestCase):

    def test_field_query_returns_every_star_that_can_be_on_the_detector(self):
        conn = sqlite3.connect(self.dir / 'gaia.db')
        stars = np.array([row for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall()
                          for row in conn.execute(f"SELECT source_id, ra, dec FROM '{table}'")])
        conn.close()
        for rotation, mirrored in ORIENTATIONS:
            with self.subTest(rotation=rotation, mirrored=mirrored):
                # A long, thin detector, for which the orientation matters most
                config = self.profile_config(detector__rotation_deg=rotation, detector__mirrored=mirrored,
                                             detector__height_pixels=200)
                field = gaia_queries.get_field_jmag(TARGET, config, calculate_expansion_factor(config))
                target = gaia_queries.get_target_properties(TARGET, config)
                for pixel in ((15, 15), (884, 15), (15, 184), (884, 184)):
                    wcs = coordinate_utils.create_wcs(*coordinate_utils.propagate_to_now(target), *pixel, config)
                    x, y = coordinate_utils.sky_to_pixel(stars[:, 1], stars[:, 2], wcs)
                    visible = aperture_on_detector(x, y, 5, 900, 200, 10)
                    self.assertLessEqual(set(stars[visible, 0].astype(int)) - {TARGET}, set(field['source_id']))

    def test_chosen_stars_are_on_the_detector(self):
        # Check against a plate solution made independently of fieldplacer
        for rotation, mirrored in ORIENTATIONS:
            with self.subTest(rotation=rotation, mirrored=mirrored):
                config = self.profile_config(detector__rotation_deg=rotation, detector__mirrored=mirrored)
                result = self.optimise(config)
                header = standard_header(matrix_from_angles(0.6, rotation, mirrored), CRPIX1=451.0, CRPIX2=251.0,
                                         CRVAL1=float(result['detector_center_ra']),
                                         CRVAL2=float(result['detector_center_dec']))
                pointed = WCS(header)
                np.testing.assert_allclose(pointed.all_world2pix(result['target_ra'], result['target_dec'], 0),
                                           (result['optimal_x'], result['optimal_y']), atol=1e-3)
                field = gaia_queries.get_field_jmag(TARGET, config, 2)
                used = field[np.isin(field['source_id'], result['comparison_star_ids'])]
                self.assertEqual(len(used), result['n_comparison_stars'])
                x, y = pointed.all_world2pix(used['ra'], used['dec'], 0)
                self.assertTrue(aperture_on_detector(x, y, 5, 900, 500, 10).all())

    def test_rotating_by_180_degrees_mirrors_the_answer(self):
        path = self.save_profile(make_profile())
        with contextlib.redirect_stdout(io.StringIO()):
            normal = load_config(self.write_config(), instrument=path)
            turned = load_config(self.write_config(), instrument=path, rotate=180)
        for pixel, opposite in (((100, 200), (800, 300)), ((700, 50), (200, 450))):
            one = coordinate_utils.create_wcs(self.ra, self.dec, *pixel, normal)
            other = coordinate_utils.create_wcs(self.ra, self.dec, *opposite, turned)
            np.testing.assert_allclose(one.wcs.crval, other.wcs.crval, atol=1e-9)
        self.assertNotEqual(normal['run_label'], turned['run_label'])


class TestGaiaBands(InstrumentTestCase):

    def test_magnitudes(self):
        expected = {'J': 12.0, 'G': 13.2, 'RP': 12.7, 'BP': 13.7}
        for band, mag in expected.items():
            with self.subTest(band):
                target = gaia_queries.get_target_properties(TARGET, {'band': band})
                self.assertAlmostEqual(target['mag'], mag)
                self.assertEqual(target['j_m'], 12.0)

    def test_stars_without_2mass_or_dr2_counterparts(self):
        config = self.profile_config()
        conn = sqlite3.connect(self.dir / 'gaia.db')
        conn.execute("INSERT INTO '-61_-60' (source_id, dr2_source_id, ra, dec, phot_g_mean_mag, g_rp, bp_rp) "
                     "VALUES (5, NULL, ?, ?, 13.0, 0.5, 1.0)", (self.ra + 0.01, self.dec))
        conn.commit()
        conn.close()
        self.assertIn(5, gaia_queries.get_field_jmag(TARGET, config)['source_id'])
        self.assertNotIn(TARGET, gaia_queries.get_field_jmag(TARGET, config)['source_id'])
        self.assertNotIn(5, gaia_queries.get_field_jmag(TARGET, {**config, 'band': 'J'})['source_id'])

    def test_spirit_still_leaves_out_stars_without_dr2_counterparts(self):
        config = self.load_config()
        everything = set(gaia_queries.get_field_jmag(TARGET, config, 2)['source_id'])
        conn = sqlite3.connect(self.dir / 'gaia.db')
        conn.execute("UPDATE '-61_-60' SET dr2_source_id = NULL WHERE source_id >= 1060")
        conn.commit()
        conn.close()
        self.assertEqual(set(gaia_queries.get_field_jmag(TARGET, config, 2)['source_id']),
                         {star for star in everything if star < 1060})

    def test_database_without_colours(self):
        conn = sqlite3.connect(self.dir / 'gaia.db')
        for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall():
            conn.execute(f"ALTER TABLE '{table}' DROP COLUMN g_rp")
        conn.commit()
        conn.close()
        with self.assertRaisesRegex(ValueError, 'no RP magnitudes'):
            gaia_queries.get_target_properties(TARGET, {'band': 'RP'})
        self.assertEqual(gaia_queries.get_target_properties(TARGET, {'band': 'J'})['mag'], 12.0)

    def test_target_needs_no_j_magnitude_in_other_bands(self):
        conn = sqlite3.connect(self.dir / 'gaia.db')
        conn.execute("UPDATE '-61_-60' SET j_m = NULL, teff_gspphot = NULL WHERE source_id = ?", (TARGET,))
        conn.commit()
        conn.close()
        result = self.optimise(self.profile_config())
        self.assertIsNone(result['target_jmag'])
        self.assertAlmostEqual(result['target_mag'], 12.7)
        with self.assertRaisesRegex(ValueError, 'Cannot determine J'):
            gaia_queries.get_target_properties(TARGET, {'band': 'J'})

    def test_magnitude_limit(self):
        stars = gaia_queries.get_field_jmag(TARGET, self.profile_config(), 2, max_mag=14.0)
        self.assertTrue(0 < len(stars) < 100)
        self.assertLessEqual(stars['mag'].max(), 14.0)

    def test_archive_queries(self):
        queries = []

        def launch(adql):
            queries.append(adql)
            return Table({'source_id': [1], 'ra': [self.ra], 'dec': [self.dec], 'pmra': [0.0], 'pmdec': [0.0],
                          'ref_epoch': [2015.5], 'teff_val': [5000.0], 'phot_rp_mean_mag': [13.0], 'j_m': [12.0]})

        with mock.patch.object(gaia_queries, 'launch_job_async_with_retry', launch):
            for band, mag in (('RP', 13.0), ('J', 12.0)):
                stars = gaia_queries.get_bright_stars(self.ra, self.dec, 0.1, 0.1, band, 50, 2020.0, False)
                self.assertEqual(stars['mag'][0], mag)
        self.assertIn('TOP 50', queries[0])
        self.assertNotIn('tmass', queries[0])  # the slow join with 2MASS is only needed for J
        self.assertIn('tmass', queries[1])


class TestBadPixelMaps(InstrumentTestCase):

    def test_no_map_means_no_bad_pixels(self):
        # In particular, a SPIRIT map must not be used for another instrument
        bad_pixel_map = bad_pixel_handling.load_bad_pixel_map(self.profile_config())
        self.assertEqual(bad_pixel_map.shape, (500, 900))
        self.assertFalse(bad_pixel_map.any())

    def test_unusable_maps_are_rejected(self):
        path = self.dir / 'map.fits'
        config = self.profile_config(detector__bad_pixel_map=str(path))
        with self.assertRaisesRegex(FileNotFoundError, 'not found'):
            bad_pixel_handling.load_bad_pixel_map(config)
        fits.writeto(path, np.zeros((900, 500), 'u1'))
        with self.assertRaisesRegex(ValueError, '500x900 pixels, but the detector is 900x500'):
            bad_pixel_handling.load_bad_pixel_map(config)
        fits.writeto(path, np.ones((500, 900), 'u1'), overwrite=True)
        with self.assertRaisesRegex(ValueError, '0 for good'):
            bad_pixel_handling.load_bad_pixel_map(config)

    def test_wrong_size_is_rejected_for_spirit_too(self):
        fits.writeto(self.clean_bpm, np.zeros((100, 100), 'i2'), overwrite=True)
        with self.assertRaisesRegex(ValueError, 'but the detector is 1024x1280'):
            bad_pixel_handling.load_bad_pixel_map(self.load_config())

    def test_map_in_an_extension(self):
        path = self.dir / 'map.fits'
        data = np.zeros((500, 900), 'u1')
        data[10, 20] = 1
        fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data)]).writeto(path)
        bad_pixel_map = bad_pixel_handling.load_bad_pixel_map(self.profile_config(detector__bad_pixel_map=str(path)))
        self.assertEqual(list(zip(*np.nonzero(bad_pixel_map))), [(10, 20)])

    def test_fast_distances_match_exact_ones(self):
        rng = np.random.default_rng(3)
        for fraction in (0, 0.001, 0.05):
            bad_pixel_map = rng.random((300, 400)) < fraction
            distances = bad_pixel_handling.distance_to_bad_pixels(bad_pixel_map)
            for x, y in rng.integers((10, 10), (390, 290), (50, 2)):
                args = x, y, bad_pixel_map, 400, 300, 10
                self.assertEqual(bad_pixel_handling.distance_to_nearest_hazard(*args, distances),
                                 bad_pixel_handling.distance_to_nearest_hazard(*args))


class TestComparisonStars(InstrumentTestCase):

    def test_selects_the_brightest_usable_stars(self):
        rng = np.random.default_rng(5)
        config = self.profile_config()
        for trial in range(30):
            n = int(rng.integers(0, 60))
            x, y, mags = rng.uniform(-100, 1000, n), rng.uniform(-100, 600, n), rng.uniform(10, 15, n)
            bad_pixel_map = rng.random((500, 900)) < 0.003
            usable = [j for j in range(n) if 15 <= x[j] <= 885 and 15 <= y[j] <= 485 and
                      not bad_pixel_handling.aperture_contains_bad_pixels(x[j], y[j], 5, bad_pixel_map)]
            # Neither the target's aperture nor a brighter star's may overlap it
            expected = []
            for j in sorted(usable, key=lambda j: mags[j]):
                others = [(450, 250), *((x[k], y[k]) for k in expected)]
                if len(expected) < 4 and all(np.hypot(x[j] - a, y[j] - b) >= 10 for a, b in others):
                    expected.append(j)
            result = select_comparison_stars(450, 250, x, y, mags, bad_pixel_map, config)
            self.assertEqual(result['selected_stars'], expected)
            self.assertEqual(result['n_valid'], len(expected))
            if expected:
                flux = np.sum(10 ** (-0.4 * mags[expected]))
                self.assertAlmostEqual(result['combined_mag'], -2.5 * np.log10(flux))

    def test_overlapping_stars_are_not_used(self):
        config, good = self.profile_config(), np.zeros((500, 900), bool)  # the aperture radius is 5 pixels
        for distance, expected in ((4, [1]), (9.9, [1]), (10, [0, 1])):
            with self.subTest('close to the target', distance=distance):
                result = select_comparison_stars(450, 250, [450 + distance, 100], [250, 100], [11.0, 12.0], good, config)
                self.assertEqual(result['selected_stars'], expected)
            with self.subTest('close to each other', distance=distance):
                result = select_comparison_stars(450, 250, [100 + distance, 100], [100, 100], [12.0, 11.0], good, config)
                self.assertEqual(result['selected_stars'], [1] if distance < 10 else [1, 0])

    def test_number_of_stars_can_be_changed(self):
        config = self.profile_config(comparison_star_limits__max_stars=9)
        self.assertEqual(self.optimise(config)['n_comparison_stars'], 9)


class TestBlends(InstrumentTestCase):
    """Stars that put light in the target's aperture, which has a radius of 3 arcsec in these profiles."""

    def add_star(self, east, north=0.0, g=16.2, star_id=5, pmra=1000.0, pmdec=-500.0):
        """Add a star at an offset from the target in arcseconds, moving with it by default. The target has G = 13.2."""
        ra, dec = coordinate_utils.offset_to_sky(east / 3600, north / 3600, self.ra, self.dec)
        conn = sqlite3.connect(self.dir / 'gaia.db')
        conn.execute("INSERT INTO '-61_-60' VALUES (?, ?, ?, ?, ?, ?, ?, 3000, NULL, 0.5, 1.0)",
                     (star_id, str(star_id), float(ra), float(dec), pmra, pmdec, g))
        conn.commit()
        conn.close()

    def find(self, **changes):
        config = self.profile_config(**changes)
        return blends.find_blended_stars(TARGET, gaia_queries.get_target_properties(TARGET, config), config)

    def test_light_in_aperture_matches_a_finely_sampled_star(self):
        x, y = np.meshgrid(*[np.arange(-60, 60, 0.02)] * 2)
        core = 1.5 / (2 * np.sqrt(2 ** (1 / 2.5) - 1))
        star = (1 + (x ** 2 + y ** 2) / core ** 2) ** -2.5
        star /= star.sum()
        for distance in (0, 2, 3, 5, 10):
            expected = star[np.hypot(x - distance, y) <= 3].sum()
            self.assertAlmostEqual(blends.light_in_aperture(distance, 3, 1.5) / expected, 1, delta=0.01)

    def test_close_star_is_reported(self):
        self.assertEqual(self.find(), [])
        # 3 mag fainter (6.3%), then 2 mag fainter (15.8%). The position is the current one, not the catalogue's.
        self.add_star(0.5)
        self.add_star(-0.2, 0.3, g=15.2, star_id=6)
        brightest, other = self.find()
        self.assertEqual((brightest['gaia_id'], other['gaia_id']), (6, 5))
        self.assertAlmostEqual(brightest['distance_arcsec'], 0.36, delta=0.011)
        self.assertAlmostEqual(other['light_fraction'], 0.063, delta=0.002)
        self.assertAlmostEqual(brightest['light_fraction'], 0.158, delta=0.003)

    def test_only_stars_that_matter_are_reported(self):
        self.add_star(1.0, g=18.5)  # inside, but too faint
        self.add_star(9.0, star_id=6)  # bright, but too far away
        self.assertEqual(self.find(), [])
        self.add_star(-9.0, g=7.2, star_id=7)  # so bright that its faint edges matter
        (star,) = self.find()
        self.assertEqual(star['gaia_id'], 7)

    def test_star_that_the_target_is_moving_towards(self):
        # The target moves by 1 arcsec/yr east and 0.5 south, so it was over 10 arcsec away from this star in 2016
        years = coordinate_utils.get_current_julian_year() - 2016.0
        self.add_star(years, -0.5 * years, pmra=0, pmdec=0)
        (star,) = self.find()
        self.assertLess(star['distance_arcsec'], 0.05)

    def test_results_and_warning(self):
        self.add_star(0.5)
        path = self.save_profile(make_profile())
        logging.disable(logging.NOTSET)
        with self.assertLogs('fieldplacer.blends', 'WARNING') as logs:
            self.run_main('--instrument', path, '--target', str(TARGET), '--optimize', '--save')
        self.assertIn('inside the aperture', logs.output[0])
        self.assertIn('6% to the target', logs.output[0])
        result = json.loads((self.runs / f'{TARGET}_{self.today}_test' / f'optimization_{TARGET}.json').read_text())
        self.assertEqual([star['gaia_id'] for star in result['blended_stars']], [5])
        self.assertNotIn(5, result['comparison_star_ids'])
        with self.assertLogs('fieldplacer.blends', 'WARNING'):
            self.run_main('--instrument', path, '--target', str(TARGET), '--centered')

    def test_field_with_no_stars_is_explained(self):
        conn = sqlite3.connect(self.dir / 'gaia.db')
        for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall():
            conn.execute(f"DELETE FROM '{table}' WHERE source_id != {TARGET}")
        conn.commit()
        conn.close()
        with self.assertRaisesRegex(ValueError, 'No comparison stars with RP magnitudes'):
            self.optimise(self.profile_config())

    def test_failed_check_does_not_stop_the_run(self):
        with mock.patch.object(blends, 'get_nearby_stars', side_effect=ConnectionError('offline')):
            self.assertIsNone(self.find())
            self.assertIsNone(self.optimise(self.profile_config())['blended_light'])


class TestRanking(InstrumentTestCase):

    def test_chooses_the_brightest_comparison_stars(self):
        config = self.profile_config(detector__width_pixels=400, detector__height_pixels=300)
        result = self.optimise(config)
        self.assertIsNone(result['precision'])
        bad_pixel_map = np.zeros((300, 400), bool)
        target = gaia_queries.get_target_properties(TARGET, config)
        stars = gaia_queries.get_field_jmag(TARGET, config, 3)
        stars = stars[(stars['mag'] > 12.7 - 0.6) & (stars['mag'] < 12.7 + 4.2)]
        ra, dec = coordinate_utils.propagate_to_now(target)
        best = min(optimization.test_single_position(
            x, y, ra, dec, stars, config, bad_pixel_map, 400, 300, 5, 10, model=precision_models.Ranking()
        ).get('combined_mag', np.inf) for x in range(15, 385, 60) for y in range(15, 285, 60))
        self.assertLessEqual(result['combined_mag'], best + 0.01)

    def test_prefers_safer_of_equally_good_positions(self):
        # One bright star close to the target can be used from nearly everywhere
        conn = sqlite3.connect(self.dir / 'gaia.db')
        for (table,) in conn.execute("SELECT name FROM sqlite_master").fetchall():
            conn.execute(f"DELETE FROM '{table}' WHERE source_id != {TARGET}")
        conn.execute("INSERT INTO '-61_-60' VALUES (1, '1', ?, ?, 0, 0, 13.5, 5000, 12.3, 0.5, 1.0)",
                     (self.ra + 0.002, self.dec))
        conn.commit()
        conn.close()
        result = self.optimise(self.profile_config(optimization__grid_spacing_pixels=10))
        self.assertGreater(result['distance_to_hazard'], 225)

    def test_outputs(self):
        path = self.save_profile(make_profile())
        self.run_main('--instrument', path, '--target', str(TARGET), '--optimize', '--save', '--map', '--viz')
        folder = f'{TARGET}_{self.today}_test'
        self.assertEqual(self.files(), [f'{folder}/optimization_{TARGET}.json',
                                        f'{folder}/optimization_viz_{TARGET}_test_nobadpixelmap.png',
                                        f'{folder}/precision_map_{TARGET}_test_nobadpixelmap.fits',
                                        f'{folder}/precision_map_{TARGET}_test_nobadpixelmap.png'])
        result = json.loads((self.runs / folder / f'optimization_{TARGET}.json').read_text())
        self.assertIsNone(result['precision'])
        self.assertEqual((result['instrument'], result['precision_model'], result['band']), ('test', 'ranking', 'RP'))
        self.assertEqual(len(result['comparison_star_ids']), result['n_comparison_stars'])
        header = fits.getheader(self.runs / folder / f'precision_map_{TARGET}_test_nobadpixelmap.fits')
        self.assertEqual((header['BUNIT'], header['INSTRUME'], header['BAND']), ('mag', 'test', 'RP'))

    def test_centred(self):
        logging.disable(logging.NOTSET)
        with self.assertLogs(predict_target_precision.logger, 'INFO') as logs:
            self.run_main('--instrument', self.save_profile(make_profile()), '--target', str(TARGET))
        self.assertTrue(any('combined magnitude' in line for line in logs.output))


@unittest.skipUnless(HAS_MPHOT, 'needs mphot')
class TestMphot(InstrumentTestCase):

    def noise_model(self, **changes):
        return noise_model.MphotNoise(self.profile_config(precision__model='mphot', **changes))

    def test_brightness_of_the_sun(self):
        # Absolute magnitudes of the Sun (Vega): J from Willmer (2018), RP from Casagrande & VandenBerg (2018)
        in_rp = self.noise_model()
        in_j = self.noise_model(band='J')
        rates = in_rp.rates([4.19], [5772])[0], in_j.rates([3.67], [5772])[0]
        self.assertAlmostEqual(rates[0] / rates[1], 1, delta=0.05)
        # mphot's own prediction for such a star at 10 pc
        _, _, components = in_rp.mphot.get_precision(in_rp.props, in_rp.sky, 5772, 10.0, h=2400)
        self.assertAlmostEqual(rates[0] / components['N_star [e/s]'], 1, delta=0.05)

    def test_rates_scale_with_the_instrument(self):
        base = self.noise_model().rates([12.0], [5000])[0]
        self.assertAlmostEqual(self.noise_model().rates([14.5], [5000])[0] / base, 0.1)
        self.assertAlmostEqual(self.noise_model(throughput__efficiency=0.25).rates([12.0], [5000])[0] / base, 0.5)
        self.assertAlmostEqual(self.noise_model(throughput__scale=0.5).rates([12.0], [5000])[0] / base, 0.5)
        self.assertAlmostEqual(self.noise_model(telescope__primary_diameter_m=2.0, telescope__secondary_diameter_m=0.6)
                               .rates([12.0], [5000])[0] / base, 4)

    def test_missing_temperatures(self):
        model = self.noise_model()
        usual = model.rates([12.0], [noise_model.DEFAULT_COMPARISON_TEFF])[0]
        rates = model.rates([12.0] * 3, np.ma.masked_array([np.nan, 0, 4000], [False, False, True]))
        np.testing.assert_allclose(rates, usual)

    def test_other_stars_match_mphot(self):
        model = self.noise_model()
        budget, components = model.star(2e4)
        rates = np.geomspace(10, 1e6, 12)
        expected = [model.star(rate, components['t [s]'])[0]['All'] for rate in rates]
        np.testing.assert_allclose(model.other_stars(rates, 2e4, budget), expected, rtol=1e-12)

    def test_curves_do_not_continue_beyond_their_ends(self):
        # The sky is far brighter beyond 1.1 microns, so treating a curve as continuing is a large error
        sky = []
        for name, end in (('open', ''), ('closed', '1.101,0\n3.0,0\n')):
            curve = self.dir / f'{name}.csv'
            curve.write_text('0.4,0.5\n0.9,0.5\n1.1,0.03\n' + end)
            model = self.noise_model(throughput__efficiency=str(curve), throughput__filter='clear')
            sky.append(model.sky_rate)
        self.assertAlmostEqual(sky[0] / sky[1], 1, delta=0.01)
        # Supplied filters are only known up to 2 microns
        self.assertLess(self.noise_model(throughput__filter='J', band='J').sky_rate, 600)

    def test_sky_matches_mphot(self):
        model = self.noise_model()
        _, _, components = model.mphot.get_precision(model.props, model.sky, 5000.0, 10.0, h=2400, N_star=1e4)
        self.assertAlmostEqual(model.sky_rate / components['N_sky [e/pix/s]'], 1, places=9)

    def test_any_altitude_and_airmass(self):
        # mphot's atmosphere does not go below airmass 1 at Paranal, or above 3
        for altitude, airmass in ((4205, 1.0), (4205, 1.2), (2485, 1.0), (5600, 1.0), (0, 2.9)):
            with self.subTest(altitude=altitude, airmass=airmass):
                result = self.optimise(self.profile_config(
                    precision__model='mphot', telescope__altitude_m=altitude, conditions__airmass=airmass))
                self.assertTrue(1e-4 < result['precision'] < 0.01)

    def test_ensemble_noise(self):
        # Four identical stars are twice as good as one
        self.assertAlmostEqual(noise_model.ensemble_noise([5.0] * 4, [0.01] * 4), 0.005)
        # A noisy faint star hardly changes the sum
        self.assertAlmostEqual(noise_model.ensemble_noise([1e6, 1.0], [0.001, 1.0]), 0.001, places=6)
        rng = np.random.default_rng(1)
        rates, noises = np.array([100.0, 40.0, 10.0]), np.array([0.01, 0.02, 0.05])
        total = (rates * (1 + noises * rng.standard_normal((200_000, 3)))).sum(axis=1)
        self.assertAlmostEqual(noise_model.ensemble_noise(rates, noises) / (total.std() / total.mean()), 1, delta=0.01)

    def test_optimisation(self):
        result = self.optimise(self.profile_config(precision__model='mphot'))
        budget = result['noise_budget']
        self.assertAlmostEqual(np.sqrt(sum(value ** 2 for value in budget.values())), result['precision'])
        self.assertTrue(1e-4 < result['precision'] < 0.01)
        self.assertEqual(result['bin_minutes'], 10)

    def test_saturated_comparison_stars_are_not_used(self):
        # The exposure fills the target to 70%, so stars more than 0.39 mag brighter saturate
        config = self.profile_config(precision__model='mphot')
        stars = Table({'mag': [12.0, 12.2, 12.4, 13.0], 'teff_val': [3000.0] * 4})
        model, usable = precision_models.Mphot.prepare({'mag': 12.7, 'teff_val': 3000.0}, stars, config)
        self.assertEqual(list(usable['mag']), [12.4, 13.0])
        self.assertEqual(len(model.rates), 2)

    def test_fixed_exposure_time(self):
        result = self.optimise(self.profile_config(precision__model='mphot', exposure__time_s=3.0))
        self.assertEqual(result['exposure_time_s'], 3.0)

    def test_saturated_target_is_reported(self):
        logging.disable(logging.NOTSET)
        with self.assertLogs(precision_models.logger, 'WARNING') as logs:
            self.optimise(self.profile_config(precision__model='mphot', exposure__time_s=300.0,
                                              camera__well_depth_e=2e6, throughput__efficiency=0.9,
                                              telescope__primary_diameter_m=4.0))
        self.assertIn('will saturate', logs.output[0])

    def test_edited_curve_is_not_confused_with_the_old_one(self):
        curve = self.dir / 'mine.csv'
        rates = []
        for value in (0.8, 0.4):
            curve.write_text(f'0.3,{value}\n1.1,{value}\n')
            rates.append(self.noise_model(throughput__efficiency=str(curve)).rates([12.0], [5000])[0])
        self.assertAlmostEqual(rates[1] / rates[0], 0.5)

    def test_outputs_and_centred(self):
        path = self.save_profile(make_profile())
        self.run_main('--instrument', path, '--precision', 'mphot', '--target', str(TARGET), '--optimize', '--save',
                      '--map', '--viz')
        self.assertEqual({Path(f).parent.name for f in self.files()}, {f'{TARGET}_{self.today}_test_mphot'})
        logging.disable(logging.NOTSET)
        with self.assertLogs(predict_target_precision.logger, 'INFO') as logs:
            self.run_main('--instrument', path, '--precision', 'mphot', '--target', str(TARGET), '--centered')
        self.assertTrue(any('Sources of noise' in line for line in logs.output))


class TestWithoutMphot(InstrumentTestCase):

    def test_error_says_what_to_do(self):
        with mock.patch.dict(sys.modules, {'mphot': None}), self.assertRaisesRegex(ImportError, 'pip install mphot'):
            self.optimise(self.profile_config(precision__model='mphot'))

    def test_spirit_stops_before_the_first_target(self):
        error = io.StringIO()
        with mock.patch.dict(sys.modules, {'mphot': None}), contextlib.redirect_stderr(error), \
                self.assertRaises(SystemExit):
            self.run_main('--target', str(TARGET), '--optimize')
        self.assertIn('pip install mphot', error.getvalue())

    def test_other_models_still_work(self):
        with mock.patch.dict(sys.modules, {'mphot': None}):
            self.optimise(self.profile_config())
            self.run_main('--target', str(TARGET), '--optimize', '--precision', 'ranking')


class TestSpirit(InstrumentTestCase):
    """SPIRIT is used when no instrument is chosen, with the settings in config.json."""

    def result(self, *args, label='', **config_changes):
        self.run_main('--target', str(TARGET), '--optimize', '--save', *args, **config_changes)
        return json.loads((self.runs / f'{TARGET}_{self.today}{label}' / f'optimization_{TARGET}.json').read_text())

    def test_uses_mphot(self):
        result = self.result()
        self.assertEqual((result['instrument'], result['precision_model'], result['band']), ('spirit', 'mphot', 'J'))
        self.assertGreater(result['exposure_time_s'], 0)
        noise = np.sqrt(sum(value ** 2 for value in result['noise_budget'].values()))
        self.assertAlmostEqual(result['precision'], noise, delta=1e-3 * noise)

    def test_settings_in_config_file_are_used(self):
        config = self.load_config(aperture={'radius_pixels': 9}, camera={'read_noise_e': 50},
                                  comparison_star_limits={'fainter_limit': 3.0})
        self.assertEqual(config['aperture']['radius_pixels'], 9)
        self.assertEqual(config['optimization']['grid_spacing_pixels'], 80)
        self.assertEqual(config['detector']['bad_pixel_map_path'], str(self.clean_bpm))
        self.assertEqual(config['comparison_star_limits'],
                         {'fainter_limit': 3.0, 'brighter_limit': -0.6, 'max_stars': 4})
        # Everything else comes from the profile
        spirit = instrument_profile.load_profile('spirit')
        self.assertEqual(config['camera'], {**spirit['camera'], 'read_noise_e': 50})
        self.assertEqual(config['telescope'], spirit['telescope'])

    def test_bad_settings_in_config_file_are_explained(self):
        with self.assertRaisesRegex(ValueError, 'config.json.*\n.*aperture radius'):
            self.load_config(aperture={'radius_pixels': -3})


class TestCurves(FieldplacerTestCase):

    def test_mistakes_are_explained(self):
        cases = {'microns': '500,0.5\n900,0.5\n', 'percentage': '0.5,50\n0.9,50\n', 'two-column': 'wavelength,qe\n',
                 'two columns': '0.5\n0.6\n'}
        for message, text in cases.items():
            with self.subTest(message):
                path = self.dir / 'curve.csv'
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, message):
                    noise_model.read_curve(path)

    def test_supplied_curves_can_be_read(self):
        for kind in ('filters', 'systems'):
            for name in noise_model.supplied_curves(kind):
                with self.subTest(name):
                    noise_model.read_curve(noise_model.find_curve(name, kind))

    def test_downloaded_filters(self):
        table = Table({'Wavelength': [8000.0, 8500.0, 9000.0], 'Transmission': [-0.001, 0.9, 0.1]})
        table['Wavelength'].unit = 'AA'
        with mock.patch('astroquery.svo_fps.SvoFps.get_transmission_data', return_value=table) as download:
            for _ in range(2):
                path = noise_model.find_curve('LasCumbres/LasCumbres.PS_z', 'filters')
            np.testing.assert_allclose(noise_model.read_curve(path), [[0.8, 0], [0.85, 0.9], [0.9, 0.1]])
            download.assert_called_once()  # and kept after that
        with mock.patch('astroquery.svo_fps.SvoFps.get_transmission_data', side_effect=IndexError('No filter')):
            with self.assertRaisesRegex(FileNotFoundError, 'Nowhere/Nothing.x.*No filter'):
                noise_model.find_curve('Nowhere/Nothing.x', 'filters')
            with self.assertRaisesRegex(FileNotFoundError, 'No throughput curve'):
                noise_model.find_curve('Nowhere/Nothing.x', 'systems')

    def test_suggested_band(self):
        for name, band in (('g', 'BP'), ('r', 'G'), ('i', 'RP'), ('I+z', 'RP'), ('J', 'J'), ('zYJ', 'J')):
            with self.subTest(name):
                self.assertEqual(setup_instrument.suggest_band({'throughput.filter': name}), band)
        self.assertIsNone(setup_instrument.suggest_band({'throughput.filter': 'clear'}))
        # Gaia G is unfiltered light on a CCD
        self.assertEqual(setup_instrument.suggest_band({
            'throughput.filter': 'clear', 'throughput.efficiency': 'speculoos_Andor_iKon-L-936_-60'}), 'G')


def make_image(matrix, fwhm=3.5, n_stars=80, width=900, height=500, seed=7, sky_level=200.0, counts=3e5):
    """
    Make an image of invented stars.

    Returns:
        data, stars, wcs: Image in ADU, table of star positions and magnitudes, and plate solution
    """
    rng = np.random.default_rng(seed)
    wcs = WCS(standard_header(matrix, CRPIX1=width / 2 + 7, CRPIX2=height / 2 - 11))
    # Include stars outside the image, as a catalogue would
    x, y = rng.uniform(-0.3 * width, 1.3 * width, n_stars), rng.uniform(-0.3 * height, 1.3 * height, n_stars)
    mags = np.sort(rng.uniform(10, 15, n_stars))
    data = rng.normal(sky_level, 5.0, (height, width))
    rows, columns = np.mgrid[:height, :width]
    sigma = fwhm / 2.3548
    for star_x, star_y, mag in zip(x, y, mags):
        if -20 < star_x < width + 20 and -20 < star_y < height + 20:
            flux = counts * 10 ** (-0.4 * (mag - 10))
            data += flux / (2 * np.pi * sigma ** 2) * np.exp(
                -((columns - star_x) ** 2 + (rows - star_y) ** 2) / (2 * sigma ** 2))
    ra, dec = wcs.all_pix2world(x, y, 0)
    return data, Table({'ra': ra, 'dec': dec, 'mag': mags, 'teff_val': np.full(n_stars, 5000.0)}), wcs


@unittest.skipUnless(HAS_IMAGE_TOOLS, 'needs twirl and photutils')
class TestImageAnalysis(FieldplacerTestCase):

    def test_plate_solving_recovers_orientation(self):
        for rotation, mirrored in ((0, False), (37, True), (200, False)):
            with self.subTest(rotation=rotation, mirrored=mirrored):
                data, stars, wcs = make_image(matrix_from_angles(0.8, rotation, mirrored))
                # The scale given is 3% wrong
                solution = image_analysis.solve(data, (150.0, -30.0), 0.824, sky=stars)
                scale, angle, flipped = describe_matrix(
                    fits_reader.matrix_from_wcs(solution.wcs, 900, 500)[0])
                self.assertAlmostEqual(scale, 0.8, delta=0.001)
                self.assertLess(abs((angle - rotation + 180) % 360 - 180), 0.1)
                self.assertEqual(flipped, mirrored)
                np.testing.assert_allclose(solution.wcs.all_pix2world(450, 250, 0), wcs.all_pix2world(450, 250, 0),
                                           atol=0.3 / 3600)

    def test_wrong_field_is_not_solved(self):
        data, _, _ = make_image(matrix_from_angles(0.8, 0, False))
        for seed in (20, 21, 22):
            _, elsewhere, _ = make_image(matrix_from_angles(0.8, 0, False), seed=seed)
            with self.subTest(seed=seed), self.assertRaises(image_analysis.PlateSolvingError):
                image_analysis.solve(data, (150.0, -30.0), 0.8, sky=elsewhere)

    def test_empty_image_is_not_solved(self):
        noise = np.random.default_rng(1).normal(100, 5, (500, 900))
        for data in (noise, np.zeros((500, 900))):
            with self.assertRaisesRegex(image_analysis.PlateSolvingError, 'stars were found'):
                image_analysis.solve(data, (150.0, -30.0), 0.8, sky=Table({'ra': [1.0] * 9, 'dec': [1.0] * 9}))

    def test_star_width(self):
        for fwhm in (2.5, 4.0, 7.0):
            with self.subTest(fwhm=fwhm):
                data, _, _ = make_image(matrix_from_angles(0.8, 0, False), fwhm=fwhm, counts=1e6)
                measured, n_stars = image_analysis.measure_fwhm(data)
                self.assertAlmostEqual(measured / fwhm, 1, delta=0.1)
                self.assertGreaterEqual(n_stars, 3)

    def test_hot_pixels_and_bad_values_are_ignored(self):
        data, _, _ = make_image(matrix_from_angles(0.8, 0, False))
        clean = image_analysis.detect_stars(data)
        rng = np.random.default_rng(2)
        data[rng.integers(0, 500, 300), rng.integers(0, 900, 300)] = 60000
        data[100:105, 200:300] = np.nan
        dirty = image_analysis.detect_stars(data)
        self.assertLess(abs(len(dirty) - len(clean)), 0.3 * len(clean))

    def test_epoch(self):
        for cards in ({'DATE-OBS': '2020-07-02T00:00:00'}, {'MJD-OBS': 59032.0}, {'DATE-OBS': '', 'JD-OBS': 2459032.5}):
            self.assertAlmostEqual(image_analysis.image_epoch(fits.Header(cards)), 2020.5, places=2)


class TestSetup(FieldplacerTestCase):
    """The setup program, without using the image itself."""

    complete = dict(APTDIA=400.0, SITEELEV=1500.0, RDNOISE=8.0, DARKCUR=0.1, EGAIN=1.5, SATURATE=40000.0, FILTER='r')
    extra = ['--set', 'telescope.secondary_diameter_m=0.1', '--set', 'camera.readout_time_s=5',
             '--set', 'throughput.efficiency=0.4', '--set', 'conditions.seeing_arcsec=2',
             '--set', 'aperture.radius_pixels=6']

    def setUp(self):
        super().setUp()
        self.profile = self.dir / 'mine.json'

    def write_image(self, matrix=matrix_from_angles(0.8, 12, True), **cards):
        path = self.dir / 'image.fits'
        fits.writeto(path, np.zeros((500, 900), 'f4'), standard_header(matrix, **cards), overwrite=True)
        return str(path)

    def setup(self, *args, answers=None):
        """Run the setup program, returning its exit status and everything it printed."""
        answers = iter(answers) if answers is not None else None

        def ask(question):
            print(question, end='')
            if answers is None:
                raise AssertionError(f'Asked: {question}')
            try:
                return next(answers)
            except StopIteration:
                raise EOFError from None

        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = setup_instrument.main([str(self.profile), *args], ask)
        return status, output.getvalue()

    def saved(self):
        return instrument_profile.load_profile(self.profile)

    def test_instrument_is_saved_and_used_by_name(self):
        image, self.profile = self.write_image(**self.complete), 'mycamera'
        status, output = self.setup('--fits', image, '--yes', *self.extra)
        self.assertEqual(status, 0, output)
        self.assertIn('fieldplacer --instrument mycamera', output)
        path = self.dir / 'home' / 'instruments' / 'mycamera.json'
        self.assertTrue(path.is_file())
        self.assertIn('mycamera', instrument_profile.available_instruments())
        self.assertEqual(self.saved()['name'], 'mycamera')
        self.assertIn('already exists', self.setup('--fits', image, '--yes', *self.extra)[1])

    def test_name_of_a_supplied_instrument(self):
        image, self.profile = self.write_image(**self.complete), 'spirit'
        status, output = self.setup('--fits', image, '--yes', *self.extra)
        self.assertEqual(status, 1)
        self.assertIn('supplied with fieldplacer', output)
        status, output = self.setup('--fits', image, '--yes', '--overwrite', *self.extra)
        self.assertEqual(status, 0, output)
        self.assertEqual(self.saved()['detector']['width_pixels'], 900)

    def test_other_files_in_the_current_folder_are_not_instruments(self):
        (self.dir / 'spirit.json').write_text('{}')
        with contextlib.chdir(self.dir):
            self.assertEqual(instrument_profile.load_profile('spirit')['name'], 'spirit')

    def test_downloaded_filter_is_saved_by_name(self):
        table = Table({'Wavelength': [5000.0, 6000.0, 7000.0], 'Transmission': [0.0, 0.9, 0.0]})
        table['Wavelength'].unit = 'AA'
        with mock.patch('astroquery.svo_fps.SvoFps.get_transmission_data', return_value=table):
            status, output = self.setup('--fits', self.write_image(**self.complete), '--yes', *self.extra,
                                        '--set', 'throughput.filter=Generic/Johnson.R')
        self.assertEqual(status, 0, output)
        self.assertEqual(self.saved()['throughput']['filter'], 'Generic/Johnson.R')

    def test_complete_image(self):
        status, output = self.setup('--fits', self.write_image(**self.complete), '--yes', *self.extra)
        self.assertEqual(status, 0, output)
        profile = self.saved()
        self.assertEqual(profile['precision']['model'], 'mphot')
        self.assertEqual(profile['band'], 'G')
        self.assertEqual(profile['camera']['well_depth_e'], 60000.0)
        np.testing.assert_allclose(describe_matrix(profile['detector']['matrix_deg_per_pixel']), (0.8, 12, True),
                                   atol=1e-4)
        # Where each value came from is recorded, including whether anyone checked it
        self.assertEqual(profile['sources']['telescope.primary_diameter_m'], 'header APTDIA')
        self.assertEqual(profile['sources']['camera.read_noise_e'], 'header RDNOISE (not confirmed)')
        self.assertIn('have not been confirmed', output)

    def test_header_without_camera_details_gives_ranking(self):
        status, output = self.setup('--fits', self.write_image(), '--yes', '--set', 'band=RP',
                                    '--set', 'aperture.radius_pixels=5')
        self.assertEqual(status, 0, output)
        self.assertEqual(self.saved()['precision']['model'], 'ranking')
        self.assertIn('will not be predicted', output)

    def test_missing_values_are_listed_without_asking(self):
        status, output = self.setup('--fits', self.write_image(matrix=None), '--yes')
        self.assertEqual(status, 1)
        for name in ('detector.rotation_deg', 'detector.mirrored', 'band'):
            self.assertIn(f'--set {name}=VALUE', output)
        self.assertIn('--position RA DEC', output)
        self.assertFalse(self.profile.exists())

    def test_assumptions_are_stated_if_nobody_is_asked(self):
        args = '--fits', self.write_image(), '--yes', '--overwrite', '--set', 'band=RP', '--set', \
            'aperture.radius_pixels=5'
        self.assertIn('same orientation on both sides of the meridian', self.setup(*args)[1])
        self.assertNotIn('both sides', self.setup(*args, '--set', 'detector.flips_at_meridian=yes')[1])

    def test_given_pixel_scale_is_used_for_plate_solving(self):
        path = self.write_image(matrix=None, XPIXSZ=12.0, FOCALLEN=30940.0, RA=150.0, DEC=-30.0)
        for settings, expected in (((), 0.08), (('--set', 'detector.pixel_scale_arcsec=0.8'), 0.8)):
            with mock.patch.object(image_analysis, 'solve', side_effect=image_analysis.PlateSolvingError) as solve:
                self.setup('--fits', path, '--yes', *settings)
            self.assertAlmostEqual(solve.call_args.args[2], expected, places=3)

    def test_doubtful_values_are_asked_about(self):
        answers = ['', '',  # no flip, no bad pixel map
                   'yes',  # predict precision
                   '9.5',  # read noise corrected
                   '',  # dark current accepted
                   'yes']
        status, output = self.setup('--fits', self.write_image(**self.complete), *self.extra, answers=answers)
        self.assertEqual(status, 0, output)
        profile = self.saved()
        self.assertEqual(profile['camera']['read_noise_e'], 9.5)
        self.assertEqual(profile['sources']['camera.read_noise_e'], 'given by user')
        self.assertEqual(profile['sources']['camera.dark_current_e_per_s'], 'header DARKCUR, checked by user')
        self.assertFalse(profile['detector']['flips_at_meridian'])

    def test_manual_entry(self):
        answers = ['2048', '1024', '0.35', '90', 'no', '', 'rp', 'yes', '',  # detector
                   'y', '0.6', '0.2', '2300', '5', '0.01', '65000', '12', '0.5', 'i', '1.2',  # for mphot
                   'y']
        status, output = self.setup('--manual', answers=answers)
        self.assertEqual(status, 0, output)
        profile = self.saved()
        self.assertEqual(profile['detector'], {'width_pixels': 2048, 'height_pixels': 1024, 'pixel_scale_arcsec': 0.35,
                                               'rotation_deg': 90.0, 'mirrored': False, 'flips_at_meridian': True})
        self.assertEqual(profile['aperture']['radius_pixels'], 6.0)  # suggested from the pixel scale
        self.assertEqual(profile['throughput'], {'efficiency': 0.5, 'filter': 'i'})
        self.assertEqual(profile['precision']['model'], 'mphot')

    def test_manual_entry_without_precision(self):
        status, output = self.setup('--manual', answers=['2048', '1024', '0.35', '0', 'no', '', 'RP', '', '', 'n', 'y'])
        self.assertEqual(status, 0, output)
        self.assertEqual(self.saved()['precision']['model'], 'ranking')

    def test_invalid_answers_are_asked_again(self):
        answers = ['wide', '-3', '20.5', '', '2048', '1024', '0.35', '0', 'maybe', 'no', '', 'K', 'J', '', 'nosuch.fits',
                   '', 'n', 'perhaps', 'y']
        status, output = self.setup('--manual', answers=answers)
        self.assertEqual(status, 0, output)
        for message in ('must be a number', 'must be between', 'must be a whole number', 'A value is needed',
                        'must be yes or no', 'must be one of', 'Bad pixel map not found', 'Please answer yes or no'):
            self.assertIn(message, output)

    def test_nothing_is_saved_if_interrupted_or_declined(self):
        for answers in (['2048'], ['2048', '1024', '0.35', '0', 'no', '', 'RP', '', '', 'n', 'n']):
            status, output = self.setup('--manual', answers=answers)
            self.assertEqual(status, 1)
            self.assertIn('Nothing was saved', output)
            self.assertFalse(self.profile.exists())

    def test_rejected_plate_solution_is_replaced(self):
        path = self.write_image(XPIXSZ=12.0, FOCALLEN=5000.0)  # 0.5 arcsec/pixel, not 0.8
        answers = ['n', '0.5', '180', 'no', '', 'RP', '', '', 'n', 'y']
        status, output = self.setup('--fits', path, '--solve', 'never', answers=answers)
        self.assertEqual(status, 0, output)
        detector = self.saved()['detector']
        self.assertNotIn('matrix_deg_per_pixel', detector)
        self.assertEqual((detector['pixel_scale_arcsec'], detector['rotation_deg']), (0.5, 180))

    def test_existing_profile_is_not_overwritten(self):
        self.profile.write_text('precious')
        status, output = self.setup('--manual', answers=[])
        self.assertEqual((status, self.profile.read_text()), (1, 'precious'))
        self.assertIn('--overwrite', output)

    def test_mistakes_on_the_command_line(self):
        cases = {"Did you mean camera.read_noise_e": 'camera.readnoise=3', 'NAME=VALUE': 'band',
                 'must be one of': 'band=K', 'No throughput curve': 'throughput.filter=nosuch',
                 'fraction between 0 and 1': 'throughput.efficiency=50'}
        for message, setting in cases.items():
            with self.subTest(setting):
                status, output = self.setup('--manual', '--yes', '--set', setting)
                self.assertEqual(status, 1)
                self.assertIn(message, output)

    def test_unreadable_files(self):
        text = self.dir / 'notes.txt'
        text.write_text('not an image')
        for path in (text, self.dir / 'missing.fits'):
            status, output = self.setup('--fits', str(path), '--yes')
            self.assertEqual(status, 1)
            self.assertIn('Could not read', output)

    def test_bad_pixel_map_must_fit(self):
        path = self.dir / 'map.fits'
        fits.writeto(path, np.zeros((10, 10), 'u1'))
        status, output = self.setup('--fits', self.write_image(), '--yes', '--bad-pixel-map', str(path))
        self.assertEqual(status, 1)
        self.assertIn('but the detector is 900x500', output)

    def test_single_throughput_is_not_enough_for_red_filters(self):
        for name, warned in (('z', True), ('r', False)):
            _, output = self.setup('--fits', self.write_image(**{**self.complete, 'FILTER': name}), '--yes',
                                   '--overwrite', *self.extra)
            self.assertEqual('light beyond 1 micron' in output, warned)

    def test_profile_can_be_used(self):
        self.setup('--fits', self.write_image(), '--yes', '--set', 'band=J', '--set', 'aperture.radius_pixels=5',
                   '--set', 'optimization.grid_spacing_pixels=80')
        self.run_main('--instrument', str(self.profile), '--target', str(TARGET), '--optimize', '--save')
        self.assertEqual(len(self.files()), 1)


@unittest.skipUnless(HAS_IMAGE_TOOLS and HAS_MPHOT, 'needs mphot, twirl and photutils')
class TestSetupFromImage(TestSetup):
    """The parts of the setup program that use the image itself. Also repeats TestSetup."""

    def image_of_real_brightness(self, gain_in_header, **cards):
        """Write an image of stars as bright as mphot predicts, taken with a gain of 1.5 electrons/ADU."""
        matrix = matrix_from_angles(0.8, 12, True)
        config = instrument_profile.profile_to_config(make_profile(
            detector__pixel_scale_arcsec=0.8, band='G', telescope__primary_diameter_m=0.4,
            telescope__secondary_diameter_m=0.1, telescope__altitude_m=1500.0, throughput__efficiency=0.4), {})
        rate = noise_model.MphotNoise(config).rates([10.0], [5000.0])[0]
        data, stars, wcs = make_image(matrix, counts=rate * 2.0 / 1.5)
        header = wcs.to_header() if cards.pop('solved', True) else fits.Header({'RA': 150.0, 'DEC': -30.0})
        header.update({**self.complete, 'EXPTIME': 2.0, 'AIRMASS': 1.2, 'EGAIN': gain_in_header,
                       'SATURATE': 1e6, **cards})
        path = self.dir / 'stars.fits'
        fits.writeto(path, data, header, overwrite=True)
        patches = [mock.patch.object(image_analysis, 'get_bright_stars', lambda *args, **kwargs: stars)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return str(path)

    def test_unsolved_image_is_solved(self):
        path = self.image_of_real_brightness(1.5, solved=False, XPIXSZ=12.0, FOCALLEN=3094.0)
        status, output = self.setup('--fits', path, '--yes', *self.extra)
        self.assertEqual(status, 0, output)
        profile = self.saved()
        np.testing.assert_allclose(describe_matrix(profile['detector']['matrix_deg_per_pixel']), (0.8, 12, True),
                                   atol=0.1)
        self.assertIn('plate-solved by fieldplacer', profile['sources'][MATRIX])

    def test_star_width_gives_seeing_and_aperture(self):
        path = self.image_of_real_brightness(1.5)
        status, output = self.setup('--fits', path, '--yes', *self.extra[:6])
        self.assertEqual(status, 0, output)
        self.assertAlmostEqual(self.saved()['conditions']['seeing_arcsec'], 3.5 * 0.8, delta=0.3)
        self.assertEqual(self.saved()['aperture']['radius_pixels'], 5)

    def test_throughput_is_measured(self):
        # The throughput given is 0.4, as is the true value, so the correction should be 1
        path = self.image_of_real_brightness(1.5)
        status, output = self.setup('--fits', path, '--yes', *self.extra)
        self.assertEqual(status, 0, output)
        self.assertAlmostEqual(self.saved()['throughput']['scale'], 1.0, delta=0.05)

    def test_wrong_gain_is_noticed(self):
        # As in the SPIRIT reference image, the header gives a gain that is too low
        path = self.image_of_real_brightness(1.5 / 4.6)
        status, output = self.setup('--fits', path, '--yes', *self.extra)
        self.assertEqual(status, 0, output)
        self.assertIn('too different to be real', output)
        self.assertIn('not confirmed', self.saved()['sources']['camera.read_noise_e'])
        self.assertNotIn('scale', self.saved()['throughput'])


class TestCommandLine(InstrumentTestCase):

    def assert_refused(self, message, *args):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.run_main('--target', str(TARGET), '--optimize', *args)
        self.assertIn(message, error.getvalue())

    def test_mistakes_are_explained(self):
        path = self.save_profile(make_profile())
        self.assert_refused("No instrument called 'nosuch'", '--instrument', 'nosuch')
        self.assert_refused('not found', '--instrument', path, '--bad-pixel-map', 'nosuch.fits')

    @unittest.skipUnless(HAS_MPHOT, 'needs mphot')
    def test_missing_curve_is_found_at_the_start(self):
        path = self.save_profile(make_profile(precision__model='mphot', throughput__filter='nosuch'))
        self.assert_refused("No throughput curve called 'nosuch'", '--instrument', path)

    def test_meridian_flip_is_mentioned(self):
        logging.disable(logging.NOTSET)
        for flips in (True, False):
            path = self.save_profile(make_profile(detector__flips_at_meridian=flips))
            with self.assertLogs(level='INFO') as logs:
                self.run_main('--instrument', path, '--target', str(TARGET), '--optimize')
            self.assertEqual(any('--rotate 180' in line for line in logs.output), flips)

    def test_rotated_reference_image(self):
        self.run_main('--target', str(TARGET), '--optimize', '--save')
        self.run_main('--target', str(TARGET), '--optimize', '--save', '--rotate', '180')
        self.assertEqual({Path(f).parent.name for f in self.files()},
                         {f'{TARGET}_{self.today}', f'{TARGET}_{self.today}_rot180'})


class TestInstrumentBatch(InstrumentTestCase):

    def setUp(self):
        super().setUp()
        self.target_list = self.dir / 'targets.txt'
        self.target_list.write_text(f'a b {TARGET:012}\na b 000999999\n')

    def batch(self, profile, *args):
        return self.run_main('--instrument', self.save_profile(profile), '--batch', str(self.target_list), '--optimize',
                             '--save', *args)

    def rows(self):
        with open(self.runs / f'batch_{self.today}_test' / f'batch_summary_{self.today}.csv') as f:
            return list(csv.DictReader(f))

    def test_batch_and_resume(self):
        output = self.batch(make_profile())
        self.assertIn('comp mag=', output)
        good, failed = self.rows()
        self.assertEqual((good['status'], good['precision'], good['instrument'], good['band']),
                         ('SUCCESS', '', 'test', 'RP'))
        self.assertEqual((good['blended_light'], failed['blended_light']), ('0', ''))
        self.assertEqual((failed['status'], failed['instrument']), ('FAILED', 'test'))

        self.target_list.write_text(f'a b {TARGET:012}\na b 000001000\n')
        self.batch(make_profile(), '--resume', self.today)
        self.assertEqual([(row['gaia_id'], row['status']) for row in self.rows()],
                         [(str(TARGET), 'SUCCESS'), ('999999', 'FAILED'), ('1000', 'SUCCESS')])

    def test_resume_refuses_a_changed_instrument(self):
        self.batch(make_profile())
        changed = make_profile(conditions__seeing_arcsec=3.0)
        self.assertIn('conditions', self.batch(changed, '--resume', self.today))
        self.assertEqual(len(self.rows()), 2)

    def test_batch_from_before_mphot(self):
        # These have fewer columns, and no instrument settings
        folder = self.runs / f'batch_{self.today}'
        summary, metadata = folder / f'batch_summary_{self.today}.csv', folder / 'batch_metadata.json'
        self.run_main('--batch', str(self.target_list), '--optimize')
        old = json.loads(metadata.read_text())
        self.assertEqual(old.pop('instrument_settings')['precision_model'], 'mphot')
        metadata.write_text(json.dumps(old))
        columns = batch_processing.CSV_COLUMNS[:batch_processing.CSV_COLUMNS.index('instrument')]
        summary.write_text(','.join(columns) + '\n')

        # Its precisions are from the decision tree, so they must not be mixed with those from mphot
        output = self.run_main('--batch', str(self.target_list), '--optimize', '--resume', self.today)
        self.assertIn('precision_model: mphot vs decision tree', output)
        self.assertEqual(len(summary.read_text().splitlines()), 1)

        self.run_main('--batch', str(self.target_list), '--optimize', '--resume', self.today, '--force-config')
        with open(summary) as f:
            reader = csv.DictReader(f)
            row = next(reader)
        self.assertEqual(reader.fieldnames, columns)
        self.assertEqual((row['status'], row['error_message']), ('SUCCESS', ''))


if __name__ == '__main__':
    unittest.main()
