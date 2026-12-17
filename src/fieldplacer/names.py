"""
Finds the Gaia IDs of stars from the names that people know them by.

The answer comes from the first of these that has one:

1. The names saved on this computer, which include any that the user added.
2. SIMBAD, or one of its mirrors. Every name is asked about in one query.
3. The NASA Exoplanet Archive, which also knows some names of planets and their stars that SIMBAD does not.

A star is only ever found by a Gaia ID that one of these lists for it, and never by its position. Positions in older
catalogues can be minutes of arc from where a nearby star is now, and something else may be there.
"""
import argparse
import csv
import io
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date

import requests
from astropy.table import Table

from . import __version__
from .paths import home_dir
from .utils import GaiaID

logger = logging.getLogger(__name__)

# Each is tried in turn until one answers
SIMBAD_SITES = {
    "SIMBAD's main site": 'https://simbad.cds.unistra.fr/simbad/sim-tap/sync',
    "SIMBAD's mirror in South Africa": 'https://simbad.idia.ac.za/simbad/sim-tap/sync',
    "SIMBAD's mirror at Harvard": 'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',
}
NASA_LOOKUP = 'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/Lookup/nph-aliaslookup.py'
TIMEOUT = 10, 45  # seconds to connect, and to wait for an answer
NAMES_PER_QUERY = 200
COLUMNS = ('name', 'gaia_id', 'matched', 'source', 'date')

PLANETS = ('Pl', 'Pl?')  # SIMBAD's codes for types of object
PAIR = '**'
LARGEST_ID = 12 * 4 ** 12 * 2 ** 35  # Gaia IDs start with a position on the sky, so none is above this


@dataclass
class Found:
    """What a name turned out to be. Either gaia_id or problem is given."""
    asked: str
    gaia_id: GaiaID = None
    matched: str = ''  # what the source calls the star
    source: str = ''
    g_mag: float = None
    problem: str = ''
    certain: bool = True  # if there is a problem, whether it would be the same elsewhere

    @property
    def name(self):
        """The name that the user gave, or None if it was a Gaia ID."""
        return None if read_gaia_id(self.asked) is not None else self.asked

    def describe(self):
        """Say which star this is, so that a mistake is easy to spot."""
        if self.problem:
            return self.problem
        brightness = '' if self.g_mag is None else f', G={self.g_mag:.1f}'
        where = ' in '.join(filter(None, [self.matched, self.source]))
        return f"{self.asked}: {self.gaia_id.full}{brightness}{f' ({where})' if where else ''}"


class Unavailable(Exception):
    """A service did not answer."""


def find_stars(names, use_local_db=True):
    """
    Find the Gaia IDs of stars.

    Args:
        names: Names or Gaia IDs
        use_local_db: Whether the IDs are for a local database, which has DR3 IDs too, rather than the online archive,
                      which is only searched by DR2 ID

    Returns:
        List of Found, in the same order. They have DR2 IDs, except for stars that only have another, and those whose
        DR3 or DR4 ID was given. If use_local_db is False, all of them have DR2 IDs.
    """
    names = [' '.join(str(name).split()) for name in names]
    found, saved = {}, None
    for name in dict.fromkeys(names):
        gaia_id = read_gaia_id(name)
        if gaia_id is not None:
            found[name] = Found(name, gaia_id)
            continue
        saved = load_names() if saved is None else saved
        if _key(name) in saved:
            found[name] = replace(saved[_key(name)], asked=name)

    unknown, answers = [name for name in dict.fromkeys(names) if name not in found], {}
    if unknown:
        logger.info(f"Looking up {unknown[0] if len(unknown) == 1 else f'{len(unknown)} names'}...")
        answers = _ask_simbad(unknown)
        others = [name for name in unknown if answers[name].problem and not answers[name].certain]
        with ThreadPoolExecutor(4) as pool:
            for name, answer in zip(others, pool.map(_ask_nasa, others)):
                if answer.gaia_id is not None or answer.certain:
                    answers[name] = answer
                else:
                    answers[name].problem += answer.problem + ". Check how it is written, or give its Gaia ID"
        found.update(answers)
    for star in found.values():
        if star.gaia_id is not None and star.gaia_id >= LARGEST_ID:
            star.problem = (f"{star.asked if star.name is None else f'{star.name} is saved as {star.gaia_id}, which'} is too "
                            f"large to be a Gaia ID. Check its digits")
            star.gaia_id = None
    if not use_local_db:
        _change_to_dr2(found.values())
    save_names([answer for answer in answers.values() if answer.gaia_id is not None])
    return [found[name] for name in names]


def read_gaia_id(text):
    """
    Read a Gaia ID, such as 'Gaia DR3 2635476908753563008'. Without a release, it is from DR2.

    Returns:
        GaiaID, or None if the text is something else
    """
    # EDR3 has the same stars and IDs as DR3
    match = re.fullmatch(r'(?:gaia\s*(?:e(?=dr3))?dr([234])\s*)?(\d+)', str(text).strip(), re.IGNORECASE)
    return GaiaID(match[2], int(match[1] or 2)) if match else None


# --- Names saved on this computer ---

def names_file():
    """Get where names are saved. The user can edit it, and the last line for each name is used."""
    return home_dir() / 'names.csv'


def _key(name):
    """
    Get a form of a name that does not depend on its spaces or capitals.

    The last letter keeps its capitals, as GJ 86 B is a star and GJ 86 b is a planet.
    """
    name = ''.join(name.split())
    return name[:-1].casefold() + name[-1:]


def load_names():
    """Read the saved names: a dictionary of Found for each, by _key."""
    path, saved = names_file(), {}
    if not path.exists():
        return saved
    with open(path, newline='', encoding='utf-8') as file:
        for number, row in enumerate(csv.DictReader(file), 2):
            name = (row.get('name') or '').strip()
            gaia_id = read_gaia_id(row.get('gaia_id') or row.get('gaia_dr2_id') or '')  # its name in version 0.2.0
            if not name or gaia_id is None:
                logger.warning(f"WARNING: line {number} of {path} was ignored, as it needs a name and a Gaia ID")
                continue
            source = row.get('source') or 'your own name'
            saved[_key(name)] = Found(name, gaia_id, row.get('matched') or '',
                                      f"{source}, saved {row['date']}" if row.get('date') else source)
    return saved


def use_names(stars, config):
    """
    Put the names that the user gave in the configuration, so that results and pictures are labelled with them.

    Args:
        stars: List of Found
        config: Configuration dictionary
    """
    config['target_names'] = {star.gaia_id: star.name for star in stars if star.gaia_id is not None and star.name}


def save_names(found):
    """Add names to those saved on this computer. It does not matter if this is not possible."""
    if not found:
        return
    path = names_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with open(path, 'a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(COLUMNS)
            writer.writerows((star.asked, star.gaia_id if star.gaia_id.release == 2 else star.gaia_id.full, star.matched,
                              star.source, date.today().isoformat()) for star in found)
    except OSError as error:
        logger.warning(f"The names could not be saved in {path}: {error}")


# --- SIMBAD ---

def _query_simbad(adql, names=None):
    """
    Run a query on the first SIMBAD site that answers.

    Args:
        adql: Query. It can use a table TAP_UPLOAD.asked, with columns num and name.
        names: Names to put in this table. SIMBAD allows for how their spaces and capitals are written.

    Returns:
        List of rows

    Raises:
        Unavailable: If none of them answers
    """
    data, files = {'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'json', 'QUERY': adql}, None
    if names:
        table = io.BytesIO()
        Table({'num': list(range(len(names))), 'name': names}).write(table, format='votable')
        data['UPLOAD'] = 'asked,param:table'
        files = {'table': ('asked.xml', table.getvalue(), 'application/x-votable+xml')}
    for site, url in list(SIMBAD_SITES.items()):
        try:
            answer = requests.post(url, data=data, files=files, timeout=TIMEOUT, headers=_headers())
            answer.raise_for_status()
            return answer.json()['data']
        except (requests.RequestException, ValueError, KeyError) as error:
            logger.info(f"{site} is not answering")
            logger.debug(f"{url}: {error}")
            SIMBAD_SITES[site] = SIMBAD_SITES.pop(site)  # try it last from now on
    raise Unavailable("SIMBAD")


def _ask_simbad(names):
    """Look up names in SIMBAD. Returns a dictionary of Found for each."""
    answers = {}
    for start in range(0, len(names), NAMES_PER_QUERY):
        some = names[start:start + NAMES_PER_QUERY]
        try:
            for name, answer in zip(some, _simbad_objects(some)):
                answers[name] = answer
        except Unavailable:
            logger.warning("WARNING: SIMBAD and its mirrors are not answering. Trying the NASA Exoplanet Archive, "
                           "which mostly knows stars with planets.")
            answers.update({name: Found(name, problem=f"{name} could not be looked up in SIMBAD", certain=False)
                            for name in names[start:]})
            break
    return answers


# What is needed for each object, with a row for each of its Gaia IDs
_DETAILS = """b.oid, b.main_id, b.otype, t.description, f.G, g.id"""
_DETAILS_FROM = """LEFT JOIN otypedef AS t ON t.otype = b.otype
    LEFT JOIN allfluxes AS f ON f.oidref = b.oid
    LEFT JOIN (SELECT oidref, id FROM ident WHERE id LIKE 'Gaia DR2%' OR id LIKE 'Gaia DR3%') AS g ON g.oidref = b.oid"""


@dataclass
class _Object:
    """An object in SIMBAD."""
    oid: int
    name: str
    otype: str
    kind: str  # description of its type, such as 'Open Cluster'
    g_mag: float
    ids: dict  # Gaia IDs, by release

    def label(self):
        """Describe it as one of several to choose from."""
        gaia_ids = ', '.join(f'Gaia {release} {gaia_id}' for release in ('DR2', 'DR3') for gaia_id in self.ids[release]
                             if release == 'DR2' or not self.ids['DR2']) or 'no Gaia ID'
        return f"{self.name} ({gaia_ids}{'' if self.g_mag is None else f', G={self.g_mag:.1f}'})"


def _read_objects(rows):
    """Group rows of a number and _DETAILS into a dictionary of number: list of objects."""
    found = {}
    for number, oid, main_id, otype, kind, g_mag, gaia_id in rows:
        thing = found.setdefault(number, {}).setdefault(
            oid, _Object(oid, _tidy(main_id), otype, kind or 'unknown', g_mag, {'DR2': [], 'DR3': []}))
        if gaia_id:
            release, gaia_id = gaia_id.split()[1:]
            if int(gaia_id) not in thing.ids[release]:
                thing.ids[release].append(int(gaia_id))
    return {number: list(things.values()) for number, things in found.items()}


def _tidy(main_id):
    """Remove SIMBAD's marks from a name: 'NAME Teegarden's Star', '* alf Cen' and 'L  119-213'."""
    return ' '.join(re.sub(r'^(NAME|V\*|\*\*|\*)\s+', '', main_id).split())


def _simbad_objects(names):
    """Look up some names in SIMBAD, as for _ask_simbad. Returns a list."""
    objects = _read_objects(_query_simbad(
        f"SELECT n.num, {_DETAILS} FROM TAP_UPLOAD.asked AS n JOIN ident AS i ON i.id = n.name "
        f"JOIN basic AS b ON b.oid = i.oidref {_DETAILS_FROM}", names))
    things = [objects[number][0] if number in objects else None for number in range(len(names))]

    # Find the stars that planets orbit, and those in pairs
    def relatives(wanted, near, far):
        oids = sorted({thing.oid for thing in things if thing and wanted(thing)})
        if not oids:
            return {}
        return _read_objects(_query_simbad(
            f"SELECT h.{near}, {_DETAILS} FROM h_link AS h JOIN basic AS b ON b.oid = h.{far} {_DETAILS_FROM} "
            f"WHERE h.{near} IN ({', '.join(map(str, oids))})"))

    hosts = relatives(lambda thing: thing.otype in PLANETS, 'child', 'parent')
    parts = relatives(lambda thing: thing.otype == PAIR, 'parent', 'child')
    answers = []
    for name, thing in zip(names, things):
        if thing is None:
            answers.append(Found(name, problem=f"{name} was not found in SIMBAD", certain=False))
        elif thing.otype in PLANETS:
            stars = [star for star in hosts.get(thing.oid, []) if star.ids['DR2'] or star.ids['DR3']]
            answers.append(_choose(name, stars, f"SIMBAD has no Gaia ID for the star that {name} orbits"))
        else:
            stars = [star for star in parts.get(thing.oid, []) if star.otype not in PLANETS]
            answers.append(_choose(name, stars if len(stars) > 1 else [thing],
                                   f"{name} has no Gaia ID in SIMBAD, where its type is '{thing.kind}'"))
    return answers


def _choose(name, stars, otherwise):
    """
    Get the Gaia ID of the only star, or explain why there is not one.

    Args:
        name: What the user asked for
        stars: List of _Object
        otherwise: Problem to give if there is no Gaia ID
    """
    if len(stars) > 1:
        return Found(name, problem=f"{name} is more than one star. Choose one of: "
                                   f"{'; '.join(star.label() for star in stars)}")
    if not stars:
        return Found(name, problem=otherwise, certain=False)
    (star,) = stars
    release = 2 if star.ids['DR2'] else 3
    ids = star.ids[f'DR{release}']
    if len(ids) > 1:
        return Found(name, problem=f"{name} has more than one Gaia DR{release} ID. Choose one of: "
                                   f"{', '.join(f'Gaia DR{release} {gaia_id}' for gaia_id in ids)}")
    if not ids:
        return Found(name, problem=otherwise, certain=False)
    return Found(name, GaiaID(ids[0], release), star.name, 'SIMBAD', star.g_mag)


def _change_to_dr2(stars):
    """
    Change the DR3 IDs of stars to DR2 ones, with the Gaia archive's own table.

    It lists every DR2 star within about 2 arcsec. If DR2 did not have a star, the nearest is another star that is close
    to it. So a match is only used if there is no DR3 star that is closer to the DR2 one.

    Args:
        stars: Found for each star. Any with no DR2 ID are given a problem instead.
    """
    stars = [star for star in stars if star.gaia_id is not None and star.gaia_id.release != 2]
    dr3_ids = sorted({int(star.gaia_id) for star in stars if star.gaia_id.release == 3})
    dr2_ids, dr3_matches, failed = {}, {}, False
    if dr3_ids:
        from .gaia_queries import query_archive
        try:
            for row in query_archive(f"SELECT pair.dr3_source_id, pair.dr2_source_id, pair.angular_distance "
                                     f"FROM gaiadr3.dr2_neighbourhood AS wanted JOIN gaiadr3.dr2_neighbourhood AS pair "
                                     f"ON pair.dr2_source_id = wanted.dr2_source_id "
                                     f"WHERE wanted.dr3_source_id IN ({', '.join(map(str, dr3_ids))}) "
                                     f"ORDER BY pair.angular_distance"):
                dr3_id, dr2_id = int(row['dr3_source_id']), int(row['dr2_source_id'])
                dr2_ids.setdefault(dr3_id, dr2_id)
                dr3_matches.setdefault(dr2_id, dr3_id)
        except Exception as error:  # the archive can fail in many ways, and the user can still give the DR2 ID
            logger.warning(f"The Gaia archive could not be asked for DR2 IDs: {error}")
            failed = True
    for star in stars:
        dr2_id = dr2_ids.get(int(star.gaia_id))
        if star.gaia_id.release > 3:
            reason = "can only be found in a local database from Gaia DR4"
        elif failed:
            reason = "could not be matched to a DR2 ID. The online archive is searched by DR2 ID"
        elif dr2_id is not None and dr3_matches[dr2_id] == int(star.gaia_id):
            logger.info(f"{star.gaia_id.full} is Gaia DR2 {dr2_id}")
            star.gaia_id = GaiaID(dr2_id)
            continue
        else:
            reason = "has no match in Gaia DR2. If the ID is right, the star can only be found in a local database"
        star.problem = f"{star.gaia_id.full if star.name is None else f'{star.name} is {star.gaia_id.full}, which'} {reason}"
        star.gaia_id = None


# --- NASA Exoplanet Archive ---

def _ask_nasa(name):
    """
    Look up a star, or the star that a planet orbits, in the NASA Exoplanet Archive.

    Returns:
        Found. Unless it is certain, the problem is worded to follow what went wrong in SIMBAD.
    """
    nothing = Found(name, problem=", and is not in the NASA Exoplanet Archive", certain=False)
    try:
        answer = requests.get(NASA_LOOKUP, params={'objname': name}, timeout=TIMEOUT, headers=_headers())
        answer.raise_for_status()
        answer = answer.json()
        if answer['manifest']['lookup_status'] != 'OK':
            return nothing
        resolved, objects = answer['manifest']['resolved_name'], answer['system']['objects']
        stars = objects['stellar_set']['stars']
        planets = objects.get('planet_set', {}).get('planets', {})
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        logger.debug(f"{NASA_LOOKUP}: {error}")
        return Found(name, problem=", and the NASA Exoplanet Archive is not answering", certain=False)
    # The names of planets here are always that of the star, then a letter
    star = resolved.rsplit(' ', 1)[0] if resolved in planets else resolved
    if star not in stars:
        if len(stars) < 2:
            return nothing
        return Found(name, problem=f"{name} is more than one star. Choose one of: {'; '.join(stars)}")
    aliases = stars[star]['alias_set']['aliases']
    for release in 2, 3:
        ids = {int(alias.split()[-1]) for alias in aliases if alias.startswith(f'Gaia DR{release} ')}
        if len(ids) == 1:
            return Found(name, GaiaID(ids.pop(), release), star, 'the NASA Exoplanet Archive')
        if ids:
            break
    return Found(name, problem=", or in the NASA Exoplanet Archive", certain=False)


def _headers():
    return {'User-Agent': f'fieldplacer/{__version__}'}


# --- The command ---

def main(argv=None):
    """Run ``fieldplacer name``, which shows what a name means, or saves one."""
    parser = argparse.ArgumentParser(
        prog='fieldplacer name',
        description="Show which star a name means, or save a name of your own",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  fieldplacer name GJ 1214
  fieldplacer name "my favourite star" 4393265392167891712
  fieldplacer name "my other star" Gaia DR3 3864972938605115520

Names are saved in {names_file()}, which you can also edit.
        """)
    parser.add_argument('words', nargs='+', metavar='NAME', help='Name of a star or planet')
    parser.add_argument('--verbosity', type=int, choices=[0, 1, 2], default=1, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbosity == 2 else logging.INFO, format='%(message)s')

    words = ' '.join(' '.join(args.words).split())
    # A number this long after a name can only be a Gaia ID. Other catalogues have shorter ones, such as TIC 441420236
    match = re.fullmatch(r'(.+?) (gaia ?e?dr[234] ?\d+|\d{12,})', words, re.IGNORECASE)
    if match and not re.fullmatch(r'gaia ?(e?dr ?\d ?)?\d+', words, re.IGNORECASE):
        name, gaia_id = match[1], read_gaia_id(match[2])
        if gaia_id is None or re.search(r'\be?dr ?\d$', name, re.IGNORECASE):
            parser.error(f"Write the release of a Gaia ID as DR2, DR3 or DR4, after 'Gaia'. For example: Gaia DR3 "
                         f"{match[2].split()[-1]}")
        if gaia_id >= LARGEST_ID:
            parser.error(f"{gaia_id} is too large to be a Gaia ID. Check its digits")
        save_names([Found(name, gaia_id, source='your own name')])
        print(f"Saved {name} as {gaia_id.full} in {names_file()}")
        return
    from .gaia_queries import local_database_path
    (star,) = find_stars([words], use_local_db=os.path.exists(local_database_path()))
    if star.problem:
        parser.error(star.problem)
    print(star.describe())
