import os
import re
import sqlite3
import time
from functools import lru_cache
from typing import NamedTuple
import numpy as np
import requests.exceptions
from astropy.table import Table
from .coordinate_utils import get_current_julian_year, propagate_position, propagate_to_now, sky_to_offset
from .utils import GaiaID, target_name
import logging

DEFAULT_TEFF_FALLBACK = 3000.0
DEFAULT_DB_PATH = '/gaia_database/gaia_dr3_unified_16jcut.db'
GAIA_DR3_EPOCH = 2016.0
# Most targets to look for close stars around in one query of the archive
BOXES_PER_QUERY = 50

# Where to find the magnitude in each catalogue band
ARCHIVE_MAGS = {'J': 'tm.j_m', 'G': 'g.phot_g_mean_mag', 'BP': 'g.phot_bp_mean_mag', 'RP': 'g.phot_rp_mean_mag'}
LOCAL_MAGS = {'J': 'j_m', 'G': 'phot_g_mean_mag', 'BP': '(phot_g_mean_mag - g_rp + bp_rp)',
              'RP': '(phot_g_mean_mag - g_rp)'}


def local_database_path():
    """Get where the local Gaia database should be: the environment variable GAIADATABASEPATH, or the default."""
    return os.environ.get('GAIADATABASEPATH', DEFAULT_DB_PATH)


def use_local_database(setting=None):
    """
    Decide whether to use the local Gaia database rather than the online archive.

    Args:
        setting: True or False to insist on one of them. None uses the database if there is one.

    Raises:
        FileNotFoundError: If the user chose the database, but it is not there
    """
    if setting is False:
        return False
    found = os.path.exists(local_database_path())
    if not found and (setting or 'GAIADATABASEPATH' in os.environ):
        raise FileNotFoundError(f"The local Gaia database was not found: {local_database_path()}. Correct "
                                f"GAIADATABASEPATH, or set use_local_db to false to use the online archive.")
    return found


class _Database(NamedTuple):
    """What a local database has."""
    release: int  # of Gaia
    epoch: float  # of the positions (Julian year)
    tables: list  # names of those that can have a target
    has_older_ids: bool  # a table of the DR2 and DR3 IDs that changed


def _describe_database(conn):
    """Find out which release of Gaia a local database is from, and how to find stars in it."""
    names = [name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")]
    release, epoch = 3, GAIA_DR3_EPOCH  # databases from before DR4 do not say
    if 'catalogue_info' in names:
        release, epoch = conn.execute('SELECT gaia_release, ref_epoch FROM catalogue_info').fetchone()
        release = int(release.removeprefix('DR'))
    tables = [name for name in names if re.fullmatch(r'-?\d+_-?\d+', name) or name == 'custom_sources']
    return _Database(release, epoch, tables, 'older_ids' in names)


def _newest_id(conn, database, gaia_id, release):
    """
    Get the ID that a star now has in a local database, from its ID in an earlier release.

    None if the star is not in the database, and its number now belongs to a different star.
    """
    if database.has_older_ids and release < database.release:
        found = conn.execute('SELECT source_id FROM older_ids WHERE old_id = ? AND release = ?',
                             (int(gaia_id), release)).fetchone()
        if found:
            return found[0]
    return int(gaia_id)  # most stars keep their ID


def newest_ids(gaia_ids, release, use_local_db=True):
    """
    Get the IDs that stars have in the catalogue, from their IDs in an earlier release.

    Args:
        gaia_ids: Gaia source_ids
        release: Number of the Gaia release that they are from
        use_local_db: Use the local database (default) rather than the Gaia TAP archive

    Returns:
        List of IDs. They are unchanged if the catalogue has no list of those that changed. None for a star that is
        not in the catalogue, if its number now belongs to a different star.
    """
    if not use_local_db:
        return [int(gaia_id) for gaia_id in gaia_ids]
    conn = sqlite3.connect(local_database_path())
    try:
        database = _describe_database(conn)
        return [_newest_id(conn, database, gaia_id, release) for gaia_id in gaia_ids]
    finally:
        conn.close()


def catalogue_name(use_local_db=True):
    """Get the name of the catalogue that comparison stars are from, such as 'Gaia DR2'."""
    if not use_local_db:
        return 'Gaia DR2'
    conn = sqlite3.connect(local_database_path())
    try:
        return f'Gaia DR{_describe_database(conn).release}'
    finally:
        conn.close()


def _get_gaia():
    """
    Import and return astroquery's Gaia archive client.

    Imported only when needed, because astroquery contacts the archive on import
    and runs using the local database should not depend on it.
    """
    from astroquery.gaia import Gaia

    # Must come after the import: astroquery sets up its own logger and fails if
    # a standard logger of the same name already exists
    logging.getLogger("astroquery").setLevel(logging.ERROR)
    return Gaia


def _float_or_none(value):
    """Convert a catalogue value to float, or None if it is missing, masked or not finite."""
    if value is None or np.ma.is_masked(value) or not np.isfinite(float(value)):
        return None
    return float(value)


def _teff_or_fallback(teff, gaia_id, config):
    """
    Return teff, or the configured fallback (config['teff_fallback']) if it is missing.
    """
    if teff is not None:
        return teff

    teff_fallback = float((config or {}).get('teff_fallback', DEFAULT_TEFF_FALLBACK))
    logging.warning(
        f"Target {target_name(gaia_id, config) or gaia_id}: no Teff available. "
        f"Using fallback Teff={teff_fallback:.0f}K. "
        f"Precision prediction will be approximate."
    )
    return teff_fallback


def query_archive(adql):
    """
    Run a query on the Gaia archive, or get its result again if it was one of the last few.

    The archive is often slow, and the optimiser and the plots need the same stars.
    """
    return _recent_query(adql).copy()


@lru_cache(maxsize=8)
def _recent_query(adql):
    return launch_job_async_with_retry(adql)


def launch_job_async_with_retry(adql, max_retries=9, base_wait=15):
    """
    Wrapper around Gaia.launch_job_async with exponential backoff retry logic.
    Retries on transient server errors (500 and 404 job-not-found).

    Args:
        adql: ADQL query string
        max_retries: Maximum number of retry attempts
        base_wait: Base wait time in seconds (doubles each retry)

    Returns:
        Astropy Table containing query results
    """
    Gaia = _get_gaia()
    last_exception = None
    for attempt in range(max_retries + 1):
        try:
            job = Gaia.launch_job_async(adql)
            return job.get_results()
        except requests.exceptions.HTTPError as e:
            error_str = str(e)
            print(str(e))
            if "500" in error_str or "service unavailable" in error_str.lower() or ("404" in error_str and "not found" in error_str.lower()):
                last_exception = e
                if attempt < max_retries:
                    wait_time = base_wait * (2 ** attempt)
                    logging.warning(
                        f"Gaia archive returned transient error (attempt {attempt + 1}/{max_retries + 1}): "
                        f"{error_str.strip()}. Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
            else:
                raise
    raise last_exception


def _search_limits(ra, dec, half_width, half_height):
    """
    Find RA and Dec limits that enclose a box on the sky centred on the target.

    Args:
        ra, dec: Box centre (degrees)
        half_width, half_height: Half-size of the box on the sky, east-west and north-south (degrees)

    Returns:
        ra_half_width: Half-width of the RA range, in RA coordinate degrees (180 if the box
                       reaches a pole)
        min_dec, max_dec: Dec range (degrees)
    """
    # Work in the northern hemisphere, and mirror the result at the end
    sin_dec, cos_dec = np.sin(np.radians(abs(dec))), np.cos(np.radians(dec))
    east, north = np.tan(np.radians([half_width, half_height]))

    # The detector is aligned with north at its own centre, up to half a box from the target,
    # so near the poles it is rotated relative to the target. Enlarge the box to allow for this.
    rotation = min(np.arctan2(east / 2, cos_dec - sin_dec * north / 2) * sin_dec, np.pi / 2)
    east, north = (east * np.cos(rotation) + north * np.sin(rotation),
                   north * np.cos(rotation) + east * np.sin(rotation))

    # The corners nearest the equator are furthest from the pole
    corner_dec = np.degrees(np.arcsin((sin_dec - north * cos_dec) / np.sqrt(1 + east ** 2 + north ** 2)))
    half_height = np.degrees(np.arctan(north))
    near_dec = min(abs(dec) - half_height, corner_dec)

    # Distance from the pole to the nearest edge of the box
    pole_distance = cos_dec - sin_dec * north
    if pole_distance <= 0:
        ra_half_width, far_dec = 180.0, 90.0
    else:
        ra_half_width, far_dec = np.degrees(np.arctan2(east, pole_distance)), abs(dec) + half_height

    if dec < 0:
        return ra_half_width, -far_dec, -near_dec
    return ra_half_width, near_dec, far_dec


def _drop_distant_stars(stars, ra, dec, half_width, half_height):
    """
    Drop stars further from the target than the corners of the search box.

    Only matters near the poles, where the RA and Dec limits enclose a much larger area.

    Args:
        stars: Astropy Table with ra and dec columns
        ra, dec, half_width, half_height: Search box, as for _search_limits

    Returns:
        Astropy Table
    """
    east, north = sky_to_offset(np.asarray(stars['ra'], dtype=float), np.asarray(stars['dec'], dtype=float), ra, dec)
    return stars[np.hypot(east, north) <= np.hypot(half_width, half_height)]


def _ra_condition(column, ra, half_width):
    """
    Build the SQL condition for a right ascension range centred on ra.

    Splits the range in two where it crosses RA = 0/360 degrees.

    Args:
        column: Name of the RA column
        ra: Central right ascension (degrees)
        half_width: Half-width of the range in RA coordinate degrees

    Returns:
        SQL condition string
    """
    if half_width >= 180.0:
        return f"{column} BETWEEN 0 AND 360"

    min_ra = (ra - half_width) % 360.0
    max_ra = (ra + half_width) % 360.0
    if min_ra <= max_ra:
        return f"{column} BETWEEN {min_ra} AND {max_ra}"
    return f"({column} BETWEEN {min_ra} AND 360 OR {column} BETWEEN 0 AND {max_ra})"


def estimate_j_from_g_teff(g_mag, teff):
    """
    Estimate J-band magnitude from Gaia G magnitude and effective temperature
    using an empirical linear colour relation.

    Approximate relation valid for 2500K < Teff < 6500K, derived from
    Gaia-2MASS cross-matched samples of late-type stars. Accuracy is
    roughly +/-0.2 mag; treat results as approximate.

    Args:
        g_mag: Gaia G-band magnitude
        teff: Effective temperature in Kelvin

    Returns:
        Estimated J-band magnitude
    """
    # Empirical linear fit: (G - J) = 4.2 - 0.00058 * Teff
    # Gives G-J ~ 2.75 at 2500K (late M), ~ 0.72 at 6000K (G dwarf)
    g_minus_j = 4.2 - 0.00058 * teff
    return g_mag - g_minus_j


def _band(config):
    """Get the catalogue band that stars are compared in."""
    return (config or {}).get('band', 'J')


def _build_target(gaia_id, config, source_id, ra, dec, pmra, pmdec, ref_epoch, teff, g_mag, j_m, mag):
    """
    Build the dictionary of target properties, filling in missing values where possible.

    If the band is J and the target has no 2MASS match, J is estimated from G and Teff.

    Args:
        gaia_id: Gaia source_id that the user gave
        config: Configuration dictionary (used for band and teff_fallback)
        source_id, ra, dec, pmra, pmdec, ref_epoch, teff, g_mag, j_m: Catalogue values
        mag: Magnitude in the configured band

    Returns:
        dict with keys: source_id, ra, dec, pmra, pmdec, ref_epoch, g_mag, j_m, mag, teff_val, j_estimated
            source_id: The star's ID in the catalogue, which can be different from the one that the user gave. None for
                       a star that was added to a local database by hand, with only a DR2 ID
            ra, dec: Catalogue position at ref_epoch, not the current position
            g_mag: Gaia G magnitude, or None if it is missing
            j_m: 2MASS J magnitude, or None if it is missing and not needed
            mag: Magnitude in the configured band
            j_estimated: True if J was estimated from G+Teff, False if from 2MASS

    Raises:
        ValueError: If the magnitude cannot be determined
    """
    band, label = _band(config), target_name(gaia_id, config) or gaia_id
    teff, g_mag, j_m, mag = (_float_or_none(value) for value in (teff, g_mag, j_m, mag))
    j_estimated = False

    if band != 'J':
        if mag is None:
            raise ValueError(f"Target star {label} has no {band} magnitude in Gaia.")
    elif j_m is not None:
        logging.info(f"Target {label}: using 2MASS J={j_m:.3f}")
    else:
        for value, name in ((teff, 'Teff'), (g_mag, 'G magnitude')):
            if value is None:
                raise ValueError(
                    f"Target star {label} has no 2MASS J magnitude and no {name} in Gaia. "
                    f"Cannot determine J magnitude."
                )
        j_m = estimate_j_from_g_teff(g_mag, teff)
        j_estimated = True
        logging.warning(
            f"Target {label}: no 2MASS match found. "
            f"Estimated J={j_m:.3f} from G={g_mag:.3f}, Teff={teff:.0f}K. "
            f"Precision prediction will be approximate."
        )

    return {
        'source_id': None if source_id is None else int(source_id),
        'ra': float(ra),
        'dec': float(dec),
        'pmra': _float_or_none(pmra) or 0.0,
        'pmdec': _float_or_none(pmdec) or 0.0,
        'ref_epoch': ref_epoch,
        'g_mag': g_mag,
        'j_m': j_m,
        'mag': j_m if band == 'J' else mag,
        'teff_val': _teff_or_fallback(teff, gaia_id, config),
        'j_estimated': j_estimated
    }


def _get_targets_archive(gaia_ids, config=None):
    """
    Retrieve properties of stars from the Gaia archive by DR2 source_id, in a single query.

    Args:
        gaia_ids: Gaia DR2 source_ids
        config: Configuration dictionary (used for band and teff_fallback)

    Returns:
        targets: Dictionary of source_id: properties, as for _build_target
        problems: Dictionary of source_id: ValueError, for stars that were not found, or with no magnitude
    """
    wanted = ', '.join(str(int(gaia_id)) for gaia_id in gaia_ids)
    # The 2MASS match is selected in a subquery because the archive times out
    # (reported as a 500 error) if the whole 2MASS table is left-joined instead.
    adql_tmass = f"""
    SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.ref_epoch,
           g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.teff_val, tm.j_m
    FROM gaiadr2.gaia_source AS g
    LEFT JOIN (
        SELECT xmatch.source_id, tmass.j_m
        FROM gaiadr2.tmass_best_neighbour AS xmatch
        JOIN gaiadr1.tmass_original_valid AS tmass
          ON xmatch.tmass_oid = tmass.tmass_oid
        WHERE xmatch.source_id IN ({wanted})
    ) AS tm
      ON g.source_id = tm.source_id
    WHERE g.source_id IN ({wanted})
    """
    rows = {int(row['source_id']): row for row in query_archive(adql_tmass)}
    mag = ARCHIVE_MAGS[_band(config)].split('.')[1]
    targets, problems = {}, {}
    for gaia_id in map(int, gaia_ids):
        try:
            if gaia_id not in rows:
                raise ValueError(f"Target star {gaia_id} not found in Gaia DR2")
            row = rows[gaia_id]
            targets[gaia_id] = _build_target(
                gaia_id, config, gaia_id, row['ra'], row['dec'], row['pmra'], row['pmdec'],
                _float_or_none(row['ref_epoch']) or 2015.5, row['teff_val'], row['phot_g_mean_mag'],
                row['j_m'], row[mag])
        except ValueError as error:
            problems[gaia_id] = error
    return targets, problems


def _check_band_available(error, band):
    """Raise a clear error if a query failed because the local database lacks the colours a band needs."""
    if 'no such column' in str(error) and 'rp' in str(error):
        raise ValueError(f"The local Gaia database has no {band} magnitudes ({error}). "
                         f"Set use_local_db to false to use the online archive.") from error


def _choose_star(rows, gaia_id):
    """
    Choose which of the stars in a DR3 database that have the same DR2 ID is the target.

    DR2 saw some close pairs as one star. It is usually the one that kept the ID, or else the brighter one.

    Args:
        rows: For each star, its source_id first and its G magnitude sixth
        gaia_id: ID that the user gave
    """
    if len(rows) > 1:
        rows = sorted(rows, key=lambda row: (str(row[0]) != str(gaia_id), np.inf if row[5] is None else row[5]))
        logging.warning(f"WARNING: {len(rows)} stars in the local Gaia database have the ID {gaia_id.full}. Using Gaia DR3 "
                        f"{rows[0][0]}, rather than {' or '.join(str(row[0]) for row in rows[1:])}. To choose another, give "
                        f"its DR3 ID")
    return rows[0]


def get_target_properties_local(gaia_id, config):
    """
    Retrieve properties of the target star from the local Gaia database.

    Args:
        gaia_id: Gaia source_id of the target star. It is from DR2 unless it is a GaiaID that says otherwise.
        config: Configuration dictionary (used for band, teff_fallback and the target's name)

    Returns:
        dict, as for _build_target

    Raises:
        ValueError: If target not found, or its magnitude cannot be determined
    """
    band, gaia_id = _band(config), GaiaID(gaia_id)
    release = gaia_id.release
    conn = sqlite3.connect(local_database_path())
    try:
        database = _describe_database(conn)
        if release > database.release:
            raise ValueError(f"The local Gaia database is from Gaia DR{database.release}, so it cannot be searched for "
                             f"{gaia_id.full}")
        # The DR3 databases have the DR2 ID of each star, rather than a table of those that changed
        column = 'dr2_source_id' if release == 2 and not database.has_older_ids else 'source_id'
        newest_id = _newest_id(conn, database, gaia_id, release)
        if newest_id is None:
            raise ValueError(f"Target star {gaia_id.full} not found in local Gaia database. That number is a different "
                             f"star in Gaia DR{database.release}")

        # The ID does not give the declination, so look in each table. This is fast if the database has an index.
        for table in database.tables:
            # If the IDs in the database are text, SQLite converts this one to text too
            rows = conn.execute(f"SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, teff_gspphot, j_m, "
                                f"{LOCAL_MAGS[band]} FROM '{table}' WHERE {column} = ?", (newest_id,)).fetchall()
            if rows:
                break
        else:
            raise ValueError(f"Target star {gaia_id} not found in local Gaia database")
    except sqlite3.OperationalError as error:
        _check_band_available(error, band)
        raise
    finally:
        conn.close()

    source_id, ra, dec, pmra, pmdec, g_mag, teff, j_m, mag = _choose_star(rows, gaia_id)
    return _build_target(gaia_id, config, source_id, ra, dec, pmra, pmdec, database.epoch, teff, g_mag, j_m, mag)


def _query_archive(ra, dec, half_width, half_height, band, exclude_id=None, max_mag=None, brightest=None):
    """
    Query the Gaia archive for stars in a box on the sky with a magnitude in the given band.

    Args:
        ra, dec: Box centre (degrees)
        half_width, half_height: Half-size of the box on the sky (degrees)
        band: Key of ARCHIVE_MAGS
        exclude_id: The catalogue's source_id of a star to leave out
        max_mag: Faintest magnitude to return
        brightest: Return only this many stars

    Returns:
        Astropy Table sorted by magnitude, with positions at each star's ref_epoch
    """
    return _query_archive_boxes([(ra, dec, half_width, half_height)], band, exclude_id, max_mag, brightest)


def _query_archive_boxes(boxes, band, exclude_id=None, max_mag=None, brightest=None):
    """
    Query the Gaia archive for stars in any of several boxes on the sky.

    Args:
        boxes: List of (ra, dec, half_width, half_height), as for _query_archive
        Others, and returns: As for _query_archive
    """
    conditions = []
    for ra, dec, half_width, half_height in boxes:
        # Rounded (to 4 mas), so that the target's motion during a run does not make each query different
        ra, dec = round(float(ra), 6), round(float(dec), 6)
        ra_half_width, min_dec, max_dec = _search_limits(ra, dec, half_width, half_height)
        conditions.append(f"({_ra_condition('g.ra', ra, ra_half_width)} AND g.dec BETWEEN {min_dec} AND {max_dec})")
    mag = ARCHIVE_MAGS[band]
    # Inner joins intentional here: stars without confirmed J mags are excluded.
    tmass = """
        JOIN gaiadr2.tmass_best_neighbour AS xmatch
          ON g.source_id = xmatch.source_id
        JOIN gaiadr1.tmass_original_valid AS tm
          ON xmatch.tmass_oid = tm.tmass_oid""" if band == 'J' else ''
    adql = f"""
        SELECT {f'TOP {int(brightest)} ' if brightest else ''}g.source_id, g.ra, g.dec, g.pmra, g.pmdec,
               g.ref_epoch, {mag}, g.teff_val
        FROM gaiadr2.gaia_source AS g{tmass}
        WHERE ({' OR '.join(conditions)})
          AND {mag} {f'<= {float(max_mag)}' if max_mag is not None else 'IS NOT NULL'}
          {f'AND g.source_id != {exclude_id}' if exclude_id is not None else ''}
        ORDER BY {mag} ASC
        """
    stars = query_archive(adql)
    stars['mag'] = stars[mag.split('.')[1]]
    return stars


def _query_local(ra, dec, half_width, half_height, band, exclude_id=None, max_mag=None, brightest=None):
    """
    Query the local Gaia database for stars in a box on the sky.

    Stars with no magnitude in the band are silently excluded (consistent with the archive query).

    Args: As for _query_archive

    Returns:
        Astropy Table sorted by magnitude, with positions at each star's ref_epoch
    """
    ra_half_width, min_dec, max_dec = _search_limits(ra, dec, half_width, half_height)
    mag = LOCAL_MAGS[band]
    conditions = [f"dec BETWEEN {min_dec} AND {max_dec}", _ra_condition('ra', ra, ra_half_width),
                  f"{mag} {f'<= {float(max_mag)}' if max_mag is not None else 'IS NOT NULL'}"]
    parameters = ()
    if exclude_id is not None:
        conditions.append("source_id != ?")
        parameters = (int(exclude_id),)
    limit = f"ORDER BY {mag} LIMIT {int(brightest)}" if brightest else ''

    # Iterate over all declination shards that overlap the search box
    dec_floors = np.arange(np.floor(min_dec), np.ceil(max_dec) + 1, 1)
    conn = sqlite3.connect(local_database_path())
    epoch, rows = _describe_database(conn).epoch, []
    for low, high in zip(dec_floors[:-1], dec_floors[1:]):
        shard = f"{int(low)}_{int(high)}"
        try:
            rows.extend(conn.execute(f"SELECT source_id, ra, dec, pmra, pmdec, {mag}, teff_gspphot "
                                     f"FROM '{shard}' WHERE {' AND '.join(conditions)} {limit}", parameters))
        except Exception as e:
            _check_band_available(e, band)
            logging.warning(f"Local DB query error for shard {shard}: {e}")
    conn.close()

    table = Table()
    columns = list(zip(*rows)) if rows else [()] * 7
    table['source_id'] = np.array(columns[0], dtype=np.int64)
    for name, column in zip(('ra', 'dec', 'pmra', 'pmdec', 'mag', 'teff_val'), columns[1:]):
        table[name] = np.array(column, dtype=float)  # None becomes NaN
    table['ref_epoch'] = np.full(len(table), epoch)
    if band == 'J':
        table['j_m'] = table['mag']
    table.sort('mag')
    return table[:brightest] if brightest else table


def _move_to_epoch(stars, epoch):
    """Propagate the positions of stars in a table to an epoch (Julian year)."""
    positions = [propagate_position(row['ra'], row['dec'], row['pmra'], row['pmdec'], row['ref_epoch'], epoch)
                 for row in stars]
    if positions:
        stars['ra'], stars['dec'] = (list(column) for column in zip(*positions))
    return stars


def get_target_properties(gaia_id, config=None, use_local_db=True):
    """
    Dispatcher: retrieve target properties from the local database (default)
    or the Gaia TAP archive. Positions are at the catalogue epoch (ref_epoch).
    """
    if use_local_db:
        return get_target_properties_local(gaia_id, config or {})
    targets, problems = _get_targets_archive([gaia_id], config)
    if problems:
        raise problems[int(gaia_id)]
    return targets[int(gaia_id)]


def get_group_properties(gaia_ids, config, use_local_db=True):
    """
    Retrieve the properties of several targets.

    Returns:
        List of dictionaries, as for get_target_properties

    Raises:
        ValueError: Listing every target that was not found, or with no magnitude
    """
    if use_local_db:
        targets, problems = {}, {}
        for gaia_id in gaia_ids:
            try:
                targets[gaia_id] = get_target_properties_local(gaia_id, config)
            except ValueError as error:
                problems[gaia_id] = error
    else:
        targets, problems = _get_targets_archive(gaia_ids, config)
    if problems:
        raise ValueError('\n'.join(str(error) for error in problems.values()))
    return [targets[gaia_id] for gaia_id in gaia_ids]


def get_stars_around(ra, dec, half_width, half_height, config, use_local_db=True, max_mag=None, exclude_id=None):
    """
    Find the stars in a box on the sky that have a magnitude in the instrument's catalogue band.

    Args:
        ra, dec: Box centre (degrees)
        half_width, half_height: Half-size of the box on the sky (degrees)
        config: Configuration dictionary
        use_local_db: Use the local database (default) rather than the Gaia TAP archive
        max_mag: Faintest magnitude to return (default: no limit)
        exclude_id: The catalogue's source_id of a star to leave out

    Returns:
        Astropy Table with columns including source_id, ra, dec (at the current epoch), mag and
        teff_val, sorted by magnitude
    """
    query = _query_local if use_local_db else _query_archive
    stars = query(ra, dec, half_width, half_height, _band(config), exclude_id=exclude_id, max_mag=max_mag)
    if len(stars) == 0:
        raise ValueError(f"No comparison stars with {_band(config)} magnitudes found "
                         f"for field RA={ra:.3f}, Dec={dec:.3f}")
    return _drop_distant_stars(_move_to_epoch(stars, get_current_julian_year()), ra, dec, half_width, half_height)


def get_field_jmag(gaia_id, config, expansion_factor=1.0, use_local_db=True, max_mag=None):
    """
    Find the stars around a target that have a magnitude in the instrument's catalogue band.

    Args:
        gaia_id: Gaia source_id of the target star
        config: Configuration dictionary
        expansion_factor: Factor to expand FOV (1.0 = config FOV, >1.0 = larger)
        use_local_db: Use the local database (default) rather than the Gaia TAP archive
        max_mag: Faintest magnitude to return (default: no limit)

    Returns:
        Astropy Table with columns including source_id, ra, dec (at the current epoch), mag and
        teff_val, sorted by magnitude. The target is not included.
    """
    target = get_target_properties(gaia_id, config, use_local_db)
    ra, dec = propagate_to_now(target)
    half_width = config['field_of_view']['width_arcmin'] / 60 * expansion_factor / 2.0
    half_height = config['field_of_view']['height_arcmin'] / 60 * expansion_factor / 2.0

    return get_stars_around(ra, dec, half_width, half_height, config, use_local_db, max_mag,
                            exclude_id=target['source_id'])


def get_nearby_stars(source_ids, ra, dec, radius, use_local_db=True):
    """
    Find every star close to each of several targets, whether or not it is in 2MASS.

    Args:
        source_ids: The catalogue's source_ids of the targets. Each is left out of its own table.
        ra, dec: Lists of the current positions of the targets (degrees)
        radius: List of half-sizes of the boxes on the sky to search (degrees)
        use_local_db: Use the local database (default) rather than the Gaia TAP archive. It leaves
                      out most stars fainter than J = 16.

    Returns:
        List of Astropy Tables, one for each target, with columns including source_id, ra, dec (at the
        current epoch) and mag (Gaia G)
    """
    epoch, boxes = get_current_julian_year(), list(zip(source_ids, ra, dec, radius))
    if use_local_db:
        return [_move_to_epoch(_query_local(*box[1:], box[3], 'G', exclude_id=box[0]), epoch) for box in boxes]
    tables = []
    # The archive can take a minute for a query of any size, so ask about many targets in each
    for start in range(0, len(boxes), BOXES_PER_QUERY):
        some = boxes[start:start + BOXES_PER_QUERY]
        stars = _move_to_epoch(_query_archive_boxes([(*box[1:], box[3]) for box in some], 'G'), epoch)
        positions = [np.asarray(stars[name], dtype=float) for name in ('ra', 'dec')]
        for source_id, box_ra, box_dec, size in some:
            close = np.hypot(*sky_to_offset(*positions, box_ra, box_dec)) <= np.hypot(size, size)
            tables.append(stars[close & (np.asarray(stars['source_id']) != int(source_id))])
    return tables


def get_bright_stars(ra, dec, half_width, half_height, band, brightest, epoch, use_local_db=True):
    """
    Find the brightest stars in a box on the sky.

    Args:
        ra, dec: Box centre (degrees)
        half_width, half_height: Half-size of the box on the sky (degrees)
        band: Catalogue band: 'J', 'G', 'BP' or 'RP'
        brightest: Number of stars to return
        epoch: Epoch to give positions at (Julian year)
        use_local_db: Use the local database (default) rather than the Gaia TAP archive

    Returns:
        Astropy Table with columns including ra, dec, mag and teff_val, sorted by magnitude
    """
    query = _query_local if use_local_db else _query_archive
    return _move_to_epoch(query(ra, dec, half_width, half_height, band, brightest=brightest), epoch)
