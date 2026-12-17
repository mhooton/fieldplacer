"""
Tests for databases and IDs from different releases of Gaia. They need no network. From the top of the repository, run:

    pip install -e ".[image]"
    python -m unittest discover tests
"""
import contextlib
import io
import json
import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fieldplacer import TARGET, FieldplacerTestCase

from fieldplacer import blends, coordinate_utils, gaia_queries, group, optimization

# The target's ID is different in each release. Its DR2 ID now belongs to another star, which was 1004 in DR2 and DR3.
DR3_TARGET, DR4_TARGET = 3001, 4001
OLDER_IDS = [(2, TARGET, DR4_TARGET), (3, DR3_TARGET, DR4_TARGET), (2, 1004, TARGET), (3, 1004, TARGET)]
NO_DR2_ID = 1005

COLUMNS = ['ra', 'dec', 'pmra', 'pmdec', 'phot_g_mean_mag', 'g_rp', 'bp_rp', 'teff_gspphot', 'source_id', 'j_m']
SCALES = {'pmra': 10, 'pmdec': 10, 'phot_g_mean_mag': 1000, 'g_rp': 1000, 'bp_rp': 1000, 'teff_gspphot': 1,
          'j_m': 1000}


def make_dr4_database(dr3_path, path, small):
    """
    Write a Gaia DR4 database with the same stars as one from DR3, in the layouts that gaia-tmass-sqlite makes.

    Args:
        dr3_path, path: Databases to read and write
        small: Use the layout of its make_small_db.py, rather than the one of build_gaia_dr4.py
    """
    old, conn = sqlite3.connect(dr3_path), sqlite3.connect(path)
    new_ids = {TARGET: DR4_TARGET, 1004: TARGET}
    for table, in old.execute('SELECT name FROM sqlite_master').fetchall():
        name_used = f'{table}_packed' if small else table
        columns = ', '.join(f"{name} {'INTEGER' if 'source_id' in name or small and name in SCALES else 'REAL'}"
                            for name in COLUMNS + ([] if small else ['dr2_source_id', 'parallax']))
        conn.execute(f'CREATE TABLE "{name_used}" ({columns})')
        for star_id, ra, dec, pmra, pmdec, g, teff, j in old.execute(
                f'SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, teff_gspphot, j_m FROM "{table}"').fetchall():
            ra, dec = coordinate_utils.propagate_position(ra, dec, pmra, pmdec, 2016.0, 2017.5)
            values = [ra, dec, pmra, pmdec, g, 0.5, 1.0, teff, new_ids.get(star_id, star_id), j]
            if small:
                values = [round(value * SCALES[name]) if name in SCALES else value
                          for name, value in zip(COLUMNS, values)]
            else:
                values += [None if star_id == NO_DR2_ID else star_id, 1.0]
            conn.execute(f'INSERT INTO "{name_used}" VALUES ({", ".join("?" * len(values))})', values)
        if small:
            values = ', '.join(f'{name} / {SCALES[name]}.0 AS {name}' if name in SCALES else name for name in COLUMNS)
            conn.execute(f'CREATE VIEW "{table}" AS SELECT {values} FROM "{name_used}"')
    conn.execute('CREATE TABLE older_ids (release INTEGER, old_id INTEGER, source_id INTEGER, '
                 'PRIMARY KEY (old_id, release)) WITHOUT ROWID')
    conn.executemany('INSERT INTO older_ids VALUES (?, ?, ?)', OLDER_IDS)
    conn.execute('CREATE TABLE catalogue_info (gaia_release TEXT, ref_epoch REAL)')
    conn.execute("INSERT INTO catalogue_info VALUES ('DR4', 2017.5)")
    conn.commit()
    conn.close()


class ReleasesTestCase(FieldplacerTestCase):

    def setUp(self):
        super().setUp()
        # As the real DR3 database: the target has a different ID from DR2, and the IDs are text
        conn = sqlite3.connect(self.dir / 'gaia.db')
        self.dr3 = self.dir / 'dr3.db'
        new = sqlite3.connect(self.dr3)
        for table, sql in conn.execute('SELECT name, sql FROM sqlite_master').fetchall():
            new.execute(sql.replace('source_id INTEGER', 'source_id TEXT'))
            for star_id, *rest in conn.execute(f'SELECT * FROM "{table}"').fetchall():
                new.execute(f'INSERT INTO "{table}" VALUES (?,?,?,?,?,?,?,?,?)',
                            (DR3_TARGET if star_id == TARGET else star_id, *rest))
        new.commit()
        new.close()
        conn.close()
        self.dr4 = {layout: self.dir / f'{layout}.db' for layout in ('full', 'small')}
        for layout, path in self.dr4.items():
            make_dr4_database(self.dir / 'gaia.db', path, layout == 'small')

    def use(self, path):
        # This is put back at the end of the test
        gaia_queries.os.environ['GAIADATABASEPATH'] = str(path)

    def get_target(self, gaia_id, release):
        return gaia_queries.get_target_properties(gaia_id, {'target_releases': {gaia_id: release}})


class TestReleases(ReleasesTestCase):

    def test_ids_from_each_release(self):
        targets = []
        for path, ids in ((self.dr3, ((TARGET, 2), (DR3_TARGET, 3))),
                          *((path, ((TARGET, 2), (DR3_TARGET, 3), (DR4_TARGET, 4))) for path in self.dr4.values())):
            self.use(path)
            for gaia_id, release in ids:
                targets.append(self.get_target(gaia_id, release))
                with self.subTest(path.name, release=release):
                    self.assertEqual(targets[-1]['source_id'], DR3_TARGET if path == self.dr3 else DR4_TARGET)
                    self.assertEqual(targets[-1]['ref_epoch'], 2016.0 if path == self.dr3 else 2017.5)
                    self.assertEqual((targets[-1]['pmra'], targets[-1]['g_mag'], targets[-1]['mag']), (1000, 15, 12))
        # The star has moved by 1.7 arcsec between the two epochs, but its present position is the same in all of them
        now = np.array([coordinate_utils.propagate_to_now(target) for target in targets])
        self.assertLess(np.ptp(now, axis=0).max() * 3.6e6, 0.5)  # mas

    def test_id_that_now_belongs_to_another_star(self):
        for path in self.dr4.values():
            self.use(path)
            other = self.get_target(TARGET, 4)
            self.assertEqual(other['source_id'], TARGET)
            self.assertEqual(self.get_target(1004, 3), other)
            # It can be a comparison star, and so can one that is not in DR2
            stars = set(gaia_queries.get_field_jmag(TARGET, self.load_config(), 2)['source_id'])
            self.assertIn(TARGET, stars)
            self.assertIn(NO_DR2_ID, stars)
            self.assertNotIn(DR4_TARGET, stars)

    def test_same_result_from_each_database(self):
        config = self.load_config()
        bad_pixel_map = np.zeros((1280, 1024), bool)
        bad_pixel_map[500:700, 400:600] = True
        results = {}
        for name, path in {'dr3': self.dr3, **self.dr4}.items():
            self.use(path)
            results[name] = optimization.optimize_target_position(TARGET, config, bad_pixel_map, n_jobs=1)
        expected = results['dr3']
        self.assertEqual(expected['catalogue'], 'Gaia DR3')
        new_ids = {1004: TARGET}
        for layout in self.dr4:
            result = results[layout]
            self.assertEqual(result['catalogue'], 'Gaia DR4')
            self.assertEqual((result['optimal_x'], result['optimal_y']), (expected['optimal_x'], expected['optimal_y']))
            self.assertEqual(result['comparison_star_ids'],
                             [new_ids.get(star, star) for star in expected['comparison_star_ids']])
            self.assertAlmostEqual(result['precision'] / expected['precision'], 1, places=3)

    def test_target_is_not_its_own_blended_star(self):
        config = self.load_config()
        for path in (self.dr3, *self.dr4.values()):
            self.use(path)
            target = gaia_queries.get_target_properties(TARGET, config)
            blended = [star['gaia_id'] for star in blends.find_blended_stars(TARGET, target, config)]
            self.assertNotIn(target['source_id'], blended)

    def test_release_that_the_database_does_not_know(self):
        self.use(self.dr3)
        with self.assertRaisesRegex(ValueError, 'from Gaia DR3, so it cannot be searched for Gaia DR4 5'):
            self.get_target(5, 4)

    def test_unknown_id(self):
        for path in (self.dr3, *self.dr4.values()):
            self.use(path)
            with self.assertRaisesRegex(ValueError, 'not found'):
                self.get_target(5, 3)

    def test_newest_ids(self):
        self.use(self.dr4['small'])
        self.assertEqual(gaia_queries.newest_ids([TARGET, 1004, 1003], 2), [DR4_TARGET, TARGET, 1003])
        self.use(self.dr3)
        self.assertEqual(gaia_queries.newest_ids([1004, 1003], 3), [1004, 1003])
        self.assertEqual(gaia_queries.newest_ids([1004], 2, use_local_db=False), [1004])


class TestResults(ReleasesTestCase):

    def run_main(self, *args, **config_changes):
        self.use(self.dr4['small'])
        return super().run_main(*args, **config_changes)

    def read(self, pattern):
        (path,) = self.runs.glob(pattern)
        return path

    def test_release_is_recorded(self):
        self.run_main('--target', 'Gaia', 'DR3', str(DR3_TARGET), '--optimize', '--save', '--map')
        result = json.loads(self.read('*/optimization_*.json').read_text())
        self.assertEqual((result['gaia_id'], result['gaia_release'], result['catalogue'], result['name']),
                         (DR3_TARGET, 3, 'Gaia DR4', None))
        header = fits.getheader(self.read('*/precision_map_*.fits'))
        self.assertEqual((header['GAIA_ID'], header['GAIA_DR']), (str(DR3_TARGET), 3))

    def test_batch(self):
        path = self.dir / 'list.txt'
        path.write_text(f'{TARGET}\nGaia DR4 1003\nGaia DR3 5\n')
        self.run_main('--batch', str(path), '--optimize')
        lines = self.read('batch_*/batch_summary_*.csv').read_text().splitlines()
        self.assertTrue(lines[0].endswith(',gaia_release'))
        self.assertEqual([(line.split(',')[0], line.split(',')[1], line[-1]) for line in lines[1:]],
                         [(str(TARGET), 'SUCCESS', '2'), ('1003', 'SUCCESS', '4'), ('5', 'FAILED', '3')])

    def test_group(self):
        self.run_main('--group', str(TARGET), 'Gaia DR3 1003', '--save')
        result = json.loads(self.read('*/group_*.json').read_text())
        self.assertEqual([(star['gaia_id'], star['gaia_release']) for star in result['targets']],
                         [(TARGET, 2), (1003, 3)])
        self.assertEqual(result['catalogue'], 'Gaia DR4')
        # Neither target is a comparison star for the other
        used = {star for target in result['targets'] for star in target['comparison_star_ids']}
        self.assertFalse(used & {DR4_TARGET, 1003})

    def test_same_star_twice_in_a_group(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.run_main('--group', str(TARGET), f'Gaia DR3 {DR3_TARGET}')
        self.assertRegex(error.getvalue(), f'Gaia DR2 {TARGET} and Gaia DR3 {DR3_TARGET} are the same star')


if __name__ == '__main__':
    unittest.main()
