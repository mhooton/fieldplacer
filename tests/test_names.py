"""
Tests for finding targets by name. They use answers that SIMBAD and the NASA Exoplanet Archive gave in December 2026,
so they need no network. From the top of the repository, run:

    pip install -e ".[image]"
    python -m unittest discover tests
"""
import contextlib
import csv
import io
import json
import logging
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fieldplacer import HEIGHT, TARGET, WIDTH, FieldplacerTestCase

from fieldplacer import cli, gaia_queries, names, predict_target_precision, target_lists, utils
from fieldplacer.utils import GaiaID

TRAPPIST, G139, WOLF = 2635476908753563008, 4393265392167891712, 3864972938605115520

# SIMBAD's objects: number, name, type, description of the type, G magnitude and Gaia IDs
OBJECTS = {
    1: ('TRAPPIST-1', 'LM*', 'Low-mass Star', 15.622554, [f'Gaia DR3 {TRAPPIST}', f'Gaia DR2 {TRAPPIST}']),
    2: ('TRAPPIST-1b', 'Pl', 'Extra-solar Planet', None, []),
    3: ('G 139-21', 'PM*', 'High Proper Motion Star', 12.996782, ['Gaia DR3 4393265392168829056', f'Gaia DR2 {G139}']),
    4: ('NAME Luhman 16', '**', 'Double or Multiple Star', 16.919827, ['Gaia DR3 5353626573555863424']),
    5: ('NAME Luhman 16A', 'BD*', 'Brown Dwarf', 16.9317, ['Gaia DR2 5353626573555863424']),
    6: ('NAME Luhman 16B', 'BD*', 'Brown Dwarf', 16.9622, ['Gaia DR2 5353626573562355584']),
    7: ('NGC  2682', 'OpC', 'Open Cluster', None, []),
    8: ('Wolf  359', 'PM*', 'High Proper Motion Star', 11.038391, ['Gaia DR3 3864972938605115520']),
    9: ('HD  13445', 'PM*', 'High Proper Motion Star', 5.9, ['Gaia DR2 4937000898855759104']),
    10: ('HD  13445B', 'WD*', 'White Dwarf', 13.1, ['Gaia DR2 4937000898854436608']),
    11: ('HD  13445b', 'Pl', 'Extra-solar Planet', None, []),
    12: ('V* EX Two', '**', 'Double or Multiple Star', 9.0, ['Gaia DR2 77']),
    13: ('EX Many', '*', 'Star', None, ['Gaia DR2 78', 'Gaia DR2 79']),
    14: ('test star', '*', 'Star', 15.0, [f'Gaia DR2 {TARGET}']),
    15: ('test neighbour', '*', 'Star', 14.0, ['Gaia DR2 1000']),
}
NAMES = {'TRAPPIST-1': 1, 'TIC 278892590': 1, 'TRAPPIST-1 b': 2, 'GJ 1214': 3, 'gj1214': 3, 'Luhman 16': 4, 'M67': 7,
         'Wolf 359': 8, 'GJ 86': 9, 'GJ 86 B': 10, 'GJ 86 b': 11, 'EX Two': 12, 'EX Many': 13, 'Test Star': 14,
         'Test Star b': 14, 'Test/Neighbour': 15}
LINKS = [(1, 2), (4, 5), (4, 6), (9, 11), (7, 3), (12, 2)]  # parent, child


class FakeServices:
    """Stands in for the requests package."""
    RequestException = requests.RequestException

    def __init__(self, simbad=True, nasa=True):
        self.simbad, self.nasa, self.asked = simbad, nasa, []

    def rows(self, number, oid):
        name, otype, kind, g_mag, ids = OBJECTS[oid]
        return [[number, oid, name, otype, kind, g_mag, gaia_id] for gaia_id in ids or [None]]

    def post(self, url, data, files, **options):
        self.asked.append(url.split('/')[2])
        # True, or the only site that answers
        if self.simbad is not True and self.simbad != self.asked[-1]:
            raise requests.ConnectionError('offline')
        if files:
            uploaded = Table.read(io.BytesIO(files['table'][1]), format='votable')
            self.uploaded = [str(name) for name in uploaded['name']]
            found = [row for number, name in zip(uploaded['num'], self.uploaded) if name in NAMES
                     for row in self.rows(int(number), NAMES[name])]
        else:
            near, far = re.search(r'SELECT h\.(\w+),.*h\.(\w+) LEFT', data['QUERY'].replace('\n', ' ')).groups()
            oids = [int(oid) for oid in re.search(r'IN \(([\d, ]+)\)$', data['QUERY'])[1].split(',')]
            assert {near, far} == {'parent', 'child'}
            found = [row for parent, child in LINKS for this, other in ((parent, child) if near == 'parent' else (child, parent),)
                     if this in oids for row in self.rows(this, other)]
        return mock.Mock(json=lambda: {'data': found}, raise_for_status=lambda: None)

    def get(self, url, params, **options):
        self.asked.append(params['objname'])
        if not self.nasa:
            raise requests.Timeout('slow')
        star = {'alias_set': {'aliases': ['Gaia DR3 4886243456388510720', 'Gaia DR2 4886243456388510720', 'SPECULOOS-2']}}
        other = {'alias_set': {'aliases': ['LP 544-12', 'Gaia DR2 5']}}
        known = {
            'SPECULOOS-2': ('LP 890-9', {'LP 890-9': star, 'LP 544-12': other}, ['LP 890-9 b']),
            'TOI-4306.01': ('LP 890-9 b', {'LP 890-9': star, 'LP 544-12': other}, ['LP 890-9 b']),
            'Kepler Pair': ('Kepler Pair', {'Kepler Pair A': star, 'Kepler Pair B': other}, []),
            'M67': ('M67', {'M67': {'alias_set': {'aliases': ['M67']}}}, []),
            'New Star': ('New Star', {'New Star': {'alias_set': {'aliases': ['Gaia DR4 8', 'Gaia DR3 9']}}}, []),
        }
        if params['objname'] not in known:
            answer = {'manifest': {'lookup_status': 'System Not Found'}}
        else:
            resolved, stars, planets = known[params['objname']]
            answer = {'manifest': {'lookup_status': 'OK', 'resolved_name': resolved}, 'system': {'objects': {
                'stellar_set': {'stars': stars}, 'planet_set': {'planets': dict.fromkeys(planets, {})}}}}
        return mock.Mock(json=lambda: answer, raise_for_status=lambda: None)


class NamesTestCase(FieldplacerTestCase):

    def offline(self):
        self.services = FakeServices()
        return self.services

    def find(self, *asked):
        return names.find_stars(asked)

    def main(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.main(['name', *args])
        return output.getvalue()


class TestFindingNames(NamesTestCase):

    def test_names_are_found_together_and_in_order(self):
        stars = self.find('gj1214', '111', 'TRAPPIST-1', 'TIC  278892590', 'gj1214')
        self.assertEqual([star.gaia_id for star in stars], [G139, 111, TRAPPIST, TRAPPIST, G139])
        self.assertEqual([star.name for star in stars], ['gj1214', None, 'TRAPPIST-1', 'TIC 278892590', 'gj1214'])
        self.assertEqual(self.services.uploaded, ['gj1214', 'TRAPPIST-1', 'TIC 278892590'])
        self.assertEqual(len(self.services.asked), 1)
        self.assertEqual(stars[0].describe(), f'gj1214: Gaia DR2 {G139}, G=13.0 (G 139-21 in SIMBAD)')

    def test_gaia_ids_need_no_lookup(self):
        self.assertEqual([star.gaia_id for star in self.find('111', 'Gaia DR2 5', 'gaia dr2 6')], [111, 5, 6])
        self.assertEqual(self.services.asked, [])
        for text, expected in (('5', GaiaID(5)), ('gaia dr3 5', GaiaID(5, 3)), ('Gaia DR4 5', GaiaID(5, 4)),
                               ('GaiaDR3 5', GaiaID(5, 3)), ('Gaia EDR3 5', GaiaID(5, 3)), ('Gaia EDR2 5', None),
                               ('GJ 5', None), ('Gaia DR1 5', None), ('Gaia 5', None), ('', None)):
            self.assertEqual(names.read_gaia_id(text), expected, text)

    def test_planets_give_their_stars(self):
        planet, companion, star = self.find('GJ 86 b', 'GJ 86 B', 'GJ 86')
        self.assertEqual((planet.gaia_id, planet.matched), (4937000898855759104, 'HD 13445'))
        self.assertEqual(companion.gaia_id, 4937000898854436608)
        self.assertEqual(star.gaia_id, planet.gaia_id)
        # Saved names must keep these apart too
        self.assertEqual([star.gaia_id for star in self.find('GJ 86 b', 'gj 86B')], [planet.gaia_id, companion.gaia_id])

    def test_pairs_are_not_guessed(self):
        (pair,) = self.find('Luhman 16')
        self.assertIsNone(pair.gaia_id)
        self.assertEqual(pair.problem, 'Luhman 16 is more than one star. Choose one of: Luhman 16A (Gaia DR2 '
                                       '5353626573555863424, G=16.9); Luhman 16B (Gaia DR2 5353626573562355584, G=17.0)')
        self.assertNotIn('Luhman 16', self.services.asked)  # NASA
        # One with no separate stars listed is a single star to Gaia. A planet is not a second star.
        self.assertEqual(self.find('EX Two')[0].gaia_id, 77)
        self.assertIn('more than one Gaia DR2 ID. Choose one of: Gaia DR2 78, Gaia DR2 79', self.find('EX Many')[0].problem)

    def test_stars_that_are_not_in_gaia(self):
        cluster, unknown = self.find('M67', 'Nonsense 5')
        self.assertEqual(cluster.problem, "M67 has no Gaia ID in SIMBAD, where its type is 'Open Cluster', or in the "
                                          "NASA Exoplanet Archive. Check how it is written, or give its Gaia ID")
        self.assertEqual(unknown.problem, 'Nonsense 5 was not found in SIMBAD, and is not in the NASA Exoplanet Archive. '
                                          'Check how it is written, or give its Gaia ID')

    def test_only_a_dr3_id(self):
        with mock.patch.object(gaia_queries, 'query_archive') as archive:
            (star,) = self.find('Wolf 359')
            self.assertEqual(star.describe(), f'Wolf 359: Gaia DR3 {WOLF}, G=11.0 (Wolf 359 in SIMBAD)')
            self.services.asked.clear()
            (star,) = self.find('wolf359')
            self.assertEqual((star.gaia_id, self.services.asked), (GaiaID(WOLF, 3), []))
            archive.assert_not_called()

    def test_the_archive_needs_dr2_ids(self):
        def find(answer, *asked):
            names.names_file().unlink(missing_ok=True)
            with mock.patch.object(gaia_queries, 'query_archive', side_effect=[answer]) as archive:
                return names.find_stars(asked, use_local_db=False), archive

        table = Table({'dr3_source_id': [WOLF, 5, WOLF], 'dr2_source_id': [7, 6, 8], 'angular_distance': [0.1, 0.2, 5.0]})
        stars, archive = find(table, 'Wolf 359', 'Gaia DR3 5', 'Gaia DR2 9', 'GJ 1214')
        self.assertEqual([star.gaia_id for star in stars], [GaiaID(7), GaiaID(6), GaiaID(9), GaiaID(G139)])
        self.assertIn(f'dr3_source_id IN (5, {WOLF})', archive.call_args[0][0])
        # A name is saved with the ID that was found, so the archive is not asked again
        (star,) = names.find_stars(['Wolf 359'], use_local_db=False)
        self.assertEqual(star.gaia_id, GaiaID(7))

        (star, other), _ = find(table[:0], 'Wolf 359', 'Gaia DR4 5')
        self.assertEqual(star.problem, f'Wolf 359 is Gaia DR3 {WOLF}, which has no match in Gaia DR2. If the ID is '
                                       f'right, the star can only be found in a local database')
        self.assertEqual(other.problem, 'Gaia DR4 5 can only be found in a local database from Gaia DR4')
        self.assertEqual((star.gaia_id, other.gaia_id), (None, None))
        (star,), _ = find(ConnectionError('offline'), 'Gaia DR3 5')
        self.assertIn('could not be matched to a DR2 ID', star.problem)

    def test_neighbour_in_dr2_is_not_the_star(self):
        # DR2 star 7 is near both, but it is DR3 star 5. DR2 did not have DR3 star 6.
        table = Table({'dr3_source_id': [5, 6], 'dr2_source_id': [7, 7], 'angular_distance': [9.4, 612.4]})
        with mock.patch.object(gaia_queries, 'query_archive', return_value=table):
            star, other = names.find_stars(['Gaia DR3 5', 'Gaia DR3 6'], use_local_db=False)
        self.assertEqual(star.gaia_id, GaiaID(7))
        self.assertEqual((other.gaia_id, other.problem), (None, 'Gaia DR3 6 has no match in Gaia DR2. If the ID is right, '
                                                                'the star can only be found in a local database'))

    def test_numbers_that_are_too_large(self):
        names.save_names([names.Found('my star', GaiaID(10 ** 19))])
        for asked, message in (('26354769087535630080', '^26354769087535630080 is too large to be a Gaia ID'),
                               ('my star', 'my star is saved as 10000000000000000000, which is too large')):
            (star,) = self.find(asked)
            self.assertIsNone(star.gaia_id)
            self.assertRegex(star.problem, message)

    def test_nasa_knows_other_names(self):
        star, planet, pair = self.find('SPECULOOS-2', 'TOI-4306.01', 'Kepler Pair')
        for found in star, planet:
            self.assertEqual((found.gaia_id, found.matched), (4886243456388510720, 'LP 890-9'))
        self.assertIn('(LP 890-9 in the NASA Exoplanet Archive)', star.describe())
        self.assertEqual(self.find('New Star')[0].gaia_id, GaiaID(9, 3))
        self.assertEqual(pair.problem, 'Kepler Pair is more than one star. Choose one of: Kepler Pair A; Kepler Pair B')


class TestOutages(NamesTestCase):

    def test_mirrors(self):
        self.services.simbad = 'simbad.idia.ac.za'
        self.assertEqual(self.find('GJ 1214')[0].gaia_id, G139)
        self.assertEqual(self.services.asked, ['simbad.cds.unistra.fr', 'simbad.idia.ac.za'])
        # It then starts with the one that worked
        self.find('TRAPPIST-1')
        self.assertEqual(self.services.asked[2:], ['simbad.idia.ac.za'])

    def test_simbad_is_down(self):
        self.services.simbad = None
        logging.disable(logging.NOTSET)
        with self.assertLogs(names.logger, 'WARNING') as logs:
            found, unknown = self.find('SPECULOOS-2', 'GJ 1214')
        self.assertEqual(found.gaia_id, 4886243456388510720)
        self.assertEqual(unknown.problem, 'GJ 1214 could not be looked up in SIMBAD, and is not in the NASA Exoplanet '
                                          'Archive. Check how it is written, or give its Gaia ID')
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(len([site for site in self.services.asked if site.startswith('simbad')]), 3)

    def test_everything_is_down(self):
        self.services.simbad, self.services.nasa = None, False
        self.assertIn('could not be looked up in SIMBAD, and the NASA Exoplanet Archive is not answering',
                      self.find('GJ 1214')[0].problem)
        self.assertEqual(self.find('111')[0].gaia_id, 111)

    def test_unexpected_answers(self):
        self.services.post = lambda *args, **options: mock.Mock(json=mock.Mock(side_effect=ValueError('HTML')))
        self.services.get = lambda *args, **options: mock.Mock(json=lambda: {'manifest': {'lookup_status': 'OK'}})
        self.assertIn('is not answering', self.find('GJ 1214')[0].problem)


class TestSavedNames(NamesTestCase):

    def test_names_are_only_looked_up_once(self):
        self.find('GJ 1214')
        self.services.asked.clear()
        (star,) = self.find('gj  1214')
        self.assertEqual((star.gaia_id, star.asked), (G139, 'gj 1214'))
        self.assertRegex(star.describe(), r'\(G 139-21 in SIMBAD, saved \d{4}-\d\d-\d\d\)')
        self.assertEqual(self.services.asked, [])

    def test_problems_are_not_saved(self):
        self.find('Luhman 16', 'M67', 'Nonsense 5')
        self.assertFalse(names.names_file().exists())

    def test_names_of_your_own(self):
        self.assertIn('Saved Sp2306-0502 as Gaia DR2', self.main('Sp2306-0502', str(TRAPPIST)))
        self.assertIn(f'Sp2306-0502: Gaia DR2 {TRAPPIST} (your own name', self.main('Sp2306-0502'))
        # The last line for a name is used, and the file can be edited
        with open(names.names_file(), 'a') as file:
            file.write('sp2306-0502,12\nno ID,\nβ star,34,,,\n')
        logging.disable(logging.NOTSET)
        with self.assertLogs(names.logger, 'WARNING') as logs:
            self.assertEqual([star.gaia_id for star in self.find('Sp2306-0502', 'β star')], [12, 34])
        self.assertIn('line 4', logs.output[0])
        self.assertEqual(self.services.asked, [])

    def test_names_for_other_releases(self):
        self.assertIn(f'Saved my star as Gaia DR3 {WOLF}', self.main('my', 'star', 'Gaia', 'DR3', str(WOLF)))
        self.assertIn(f'my star: Gaia DR3 {WOLF} (your own name', self.main('my star'))
        # An ID on its own is not a name to save
        self.assertIn(f'Gaia DR3 {WOLF}: Gaia DR3 {WOLF}', self.main('Gaia', 'DR3', str(WOLF)))
        self.assertEqual(len(names.load_names()), 1)

    def test_file_from_before_other_releases(self):
        names.names_file().parent.mkdir(parents=True, exist_ok=True)
        names.names_file().write_text('name,gaia_dr2_id,matched,source,date\nold star,12,x,SIMBAD,2026-12-17\n')
        self.main('new star', f'Gaia DR3 {WOLF}')
        self.assertEqual([star.gaia_id for star in self.find('old star', 'new star')], [GaiaID(12), GaiaID(WOLF, 3)])

    def test_two_spellings_of_a_saved_name(self):
        names.save_names([names.Found('My Star', GaiaID(5, 3))])
        table = Table({'dr3_source_id': [5], 'dr2_source_id': [6], 'angular_distance': [0.1]})
        with mock.patch.object(gaia_queries, 'query_archive', return_value=table):
            stars = names.find_stars(['My Star', 'mystar'], use_local_db=False)
        self.assertEqual([(star.asked, star.gaia_id, star.problem) for star in stars], [('My Star', 6, ''), ('mystar', 6, '')])

    def test_folder_that_cannot_be_written(self):
        names.names_file().parent.parent.mkdir(exist_ok=True)
        names.names_file().parent.write_text('a file, not a folder')
        with mock.patch.object(names, 'load_names', return_value={}):
            self.assertEqual(self.find('GJ 1214')[0].gaia_id, G139)

    def test_command(self):
        self.assertIn(f'GJ 1214: Gaia DR2 {G139}', self.main('GJ', '1214'))
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.main('Luhman', '16')
        self.assertIn('more than one star', error.getvalue())

    def test_which_numbers_are_ids_to_save(self):
        for text, expected in ((f'my star {TRAPPIST}', GaiaID(TRAPPIST)), (f'my star Gaia EDR3 {WOLF}', GaiaID(WOLF, 3)),
                               (f'Gaia-4 GaiaDR3 {WOLF}', GaiaID(WOLF, 3)), ('my star Gaia DR2 5', GaiaID(5))):
            self.assertIn('Saved', self.main(*text.split()), text)
            self.assertEqual(names.load_names()[names._key(text.split(' Gaia')[0].removesuffix(f' {TRAPPIST}'))].gaia_id, expected)
        saved = names.names_file().read_text()
        # These are not saved. The release of the third is not clear, and the last has a digit too many.
        self.assertIn(f'Gaia DR3 {WOLF}', self.main('GaiaDR3', str(WOLF)))
        self.assertIn(f'Gaia DR2 {TRAPPIST}', self.main('TIC', '278892590'))
        for text, message in ((f'my star DR3 {WOLF}', f'Write the release.*Gaia DR3 {WOLF}'),
                              (f'my star Gaia EDR2 {WOLF}', 'Write the release'), ('my star 26354769087535630080', 'too large')):
            error = io.StringIO()
            with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                self.main(*text.split())
            self.assertRegex(error.getvalue(), message)
        self.assertEqual([line for line in names.names_file().read_text().removeprefix(saved).splitlines()
                          if not line.startswith('TIC 278892590,')], [])

    def test_star_that_needs_a_local_database(self):
        empty = Table({'dr3_source_id': [], 'dr2_source_id': [], 'angular_distance': []})
        (self.dir / 'gaia.db').unlink()
        error = io.StringIO()
        with mock.patch.object(gaia_queries, 'query_archive', return_value=empty), contextlib.redirect_stderr(error), \
                self.assertRaises(SystemExit):
            self.main('Wolf', '359')
        self.assertIn('the star can only be found in a local database', error.getvalue())


class TestTargetsByName(NamesTestCase):

    def test_one_target(self):
        output = self.run_main('--target', 'Test', 'Star', '--optimize', '--save', '--viz', '--map')
        folder = f'Test_Star_{self.today}'
        self.assertEqual(len(self.files()), 4)
        self.assertTrue(all(re.match(rf'{folder}/\w+_Test_Star[._]', file) for file in self.files()), self.files())
        result = json.loads((self.runs / folder / 'optimization_Test_Star.json').read_text())
        self.assertEqual((result['name'], result['gaia_id']), ('Test Star', TARGET))
        header = fits.getheader(next((self.runs / folder).glob('*.fits')))
        self.assertEqual((header['OBJECT'], header['GAIA_ID']), ('Test Star', str(TARGET)))

        # By its ID, everything is as it was
        self.run_main('--target', str(TARGET), '--optimize', '--save')
        result = json.loads((self.runs / f'{TARGET}_{self.today}' / f'optimization_{TARGET}.json').read_text())
        self.assertIsNone(result['name'])

    def test_one_target_with_a_problem(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.run_main('--target', 'Luhman 16', '--optimize')
        self.assertIn('Choose one of: Luhman 16A', error.getvalue())

    def test_group(self):
        self.run_main('--group', 'Test Star', 'Test/Neighbour', '1001', '--absolute', '--dither', '2', '--save', '--viz')
        folder = f'group_Test_Star_{self.today}_absolute_dither2'
        self.assertEqual(self.files(), [f'{folder}/group_Test_Star.json', f'{folder}/group_Test_Star.png'])
        result = json.loads((self.runs / folder / 'group_Test_Star.json').read_text())
        self.assertEqual(result['name'], 'Test Star')
        self.assertEqual([(star['name'], star['gaia_id']) for star in result['targets']],
                         [('Test Star', TARGET), ('Test/Neighbour', 1000), (None, 1001)])

    def test_group_with_problems(self):
        for arguments, message in ((['Luhman 16', 'M67', str(TARGET)], '(?s)Choose one of.*M67 has no Gaia'),
                                   (['GJ', '1214'], 'need quotes, such as'),
                                   (['Test Star', 'Test Star b'], f'Test Star and Test Star b are the same star, Gaia DR2 {TARGET}')):
            error = io.StringIO()
            with self.subTest(arguments), contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                self.run_main('--group', *arguments)
            self.assertRegex(error.getvalue(), message)

    def test_batch(self):
        path = self.dir / 'names.txt'
        path.write_text('# targets\nTest Star\nM67\nTest Star b\nGaia DR2 1000\n')

        def batch(*args):
            output = self.run_main('--batch', str(path), '--optimize', '--save', *args)
            with open(self.runs / f'batch_{self.today}' / f'batch_summary_{self.today}.csv') as file:
                return output, [(row['name'], row['gaia_id'], row['status']) for row in csv.DictReader(file)]

        output, rows = batch()
        self.assertEqual(rows, [('Test Star', str(TARGET), 'SUCCESS'), ('M67', '', 'FAILED'), ('', '1000', 'SUCCESS')])
        self.assertIn('Test Star b is the same star as Test Star, so it is only processed once', output)
        self.assertIn('M67 → FAILED (M67 has no Gaia ID', output)
        self.assertTrue((self.runs / f'Test_Star_{self.today}' / 'optimization_Test_Star.json').exists())
        # Only the target that failed is tried again, and not if it should be skipped
        self.assertEqual(batch('--resume', self.today)[1][3:], [('M67', '', 'FAILED')])
        self.assertEqual(len(batch('--resume', self.today, '--skip-failed')[1]), 4)

    def test_file_names(self):
        for name, expected in (('GJ 1214', 'GJ_1214'), ("Barnard's star", 'Barnard_s_star'), ('../up', 'up'), ('β Pic b', 'β_Pic_b'),
                               ('2MASS J23062928-0502285', '2MASS_J23062928-0502285'), ('a/b\\c:d', 'a_b_c_d'), ('///', 'target')):
            self.assertEqual(utils.safe_name(name), expected)


class TestLists(NamesTestCase):

    def read(self, text):
        path = self.dir / 'list.txt'
        path.write_text(text)
        return target_lists.read_rows(path)

    def test_names_and_weights(self):
        self.assertEqual(self.read('# mine\nGJ 1214\nLTT 1445 A, 2\n\n12 3\n34\nBD +28 2507\nGaia DR2 2635476908753563008\n'),
                         [('GJ 1214', None), ('LTT 1445 A', '2'), ('12', '3'), ('34', None), ('BD +28 2507', None),
                          ('Gaia DR2 2635476908753563008', None)])

    def test_id_in_the_third_column(self):
        logging.disable(logging.NOTSET)
        with self.assertLogs(target_lists.logger, 'WARNING') as logs:
            rows = self.read('Sp_ID, 2MASS_ID, Gaia_ID, RA\nSp0000-1245  00002867-1245153 2421137424841635840  0.1\n'
                             'Sp0000-0533 00003477-0533070 - 0.1\nSp0000+1829,00003925+1829198,2774087391866252928,0.2\n')
        self.assertEqual(rows, [('2421137424841635840', None), ('2774087391866252928', None)])
        self.assertEqual(len(logs.output), 1)
        self.assertIn('line 3', logs.output[0])

    def test_tables(self):
        self.assertEqual(self.read('| OBJECT | GAIA_ID | WEIGHT |\n|---|---|---|\n| x | 12 | 2 |\n| GJ 1214 | -- | |\n'),
                         [('12', '2'), ('GJ 1214', None)])
        self.assertEqual(self.read('| NAME |\n| GJ 1214 |\n'), [('GJ 1214', None)])
        self.assertEqual(self.read('| NAME | GAIA_ID |\n| x | Gaia DR3 12 |\n'), [('Gaia DR3 12', None)])


if __name__ == '__main__':
    unittest.main()
