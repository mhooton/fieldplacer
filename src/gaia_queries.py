import os
import sqlite3
import time
import numpy as np
import requests.exceptions
from astropy.table import Table
from coordinate_utils import get_current_julian_year, propagate_position, propagate_to_now, sky_to_offset
import logging

DEFAULT_TEFF_FALLBACK = 3000.0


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
        f"Target {gaia_id}: no Teff available. "
        f"Using fallback Teff={teff_fallback:.0f}K. "
        f"Precision prediction will be approximate."
    )
    return teff_fallback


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


def _get_target_properties_archive(gaia_id, config=None):
    """
    Retrieve properties of the target star by Gaia DR2 source_id.

    Attempts to get J magnitude from 2MASS cross-match. If the target has
    no 2MASS match, falls back to estimating J from G magnitude and Teff.
    Fails hard if neither path is available.

    Args:
        gaia_id: Gaia DR2 source_id of the target star
        config: Configuration dictionary (used for teff_fallback)

    Returns:
        dict with keys: ra, dec, pmra, pmdec, ref_epoch, j_m, teff_val, j_estimated
            ra, dec: Catalogue position at ref_epoch, not the current position
            j_estimated: True if J was estimated from G+Teff, False if from 2MASS

    Raises:
        ValueError: If target not found, or J magnitude cannot be determined
    """
    # First query: attempt to get target with 2MASS J magnitude.
    # The 2MASS match is selected in a subquery because the archive times out
    # (reported as a 500 error) if the whole 2MASS table is left-joined instead.
    adql_tmass = f"""
    SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.ref_epoch,
           g.phot_g_mean_mag, g.teff_val, tm.j_m
    FROM gaiadr2.gaia_source AS g
    LEFT JOIN (
        SELECT xmatch.source_id, tmass.j_m
        FROM gaiadr2.tmass_best_neighbour AS xmatch
        JOIN gaiadr1.tmass_original_valid AS tmass
          ON xmatch.tmass_oid = tmass.tmass_oid
        WHERE xmatch.source_id = {gaia_id}
    ) AS tm
      ON g.source_id = tm.source_id
    WHERE g.source_id = {gaia_id}
    """
    result = launch_job_async_with_retry(adql_tmass)

    if len(result) == 0:
        raise ValueError(f"Target star {gaia_id} not found in Gaia DR2")

    row = result[0]
    ra = float(row['ra'])
    dec = float(row['dec'])
    pmra = _float_or_none(row['pmra']) or 0.0
    pmdec = _float_or_none(row['pmdec']) or 0.0
    ref_epoch = _float_or_none(row['ref_epoch']) or 2015.5
    teff = _float_or_none(row['teff_val'])
    g_mag = _float_or_none(row['phot_g_mean_mag'])
    j_m = _float_or_none(row['j_m'])
    j_estimated = False

    # Check if we have a direct 2MASS J magnitude
    if j_m is not None:
        logging.info(f"Target {gaia_id}: using 2MASS J={j_m:.3f}")
    else:
        # Fall back to G+Teff estimation
        if teff is None:
            raise ValueError(
                f"Target star {gaia_id} has no 2MASS J magnitude and no Teff in Gaia DR2. "
                f"Cannot determine J magnitude."
            )
        if g_mag is None:
            raise ValueError(
                f"Target star {gaia_id} has no 2MASS J magnitude and no G magnitude in Gaia DR2. "
                f"Cannot determine J magnitude."
            )
        j_m = estimate_j_from_g_teff(g_mag, teff)
        j_estimated = True
        logging.warning(
            f"Target {gaia_id}: no 2MASS match found. "
            f"Estimated J={j_m:.3f} from G={g_mag:.3f}, Teff={teff:.0f}K. "
            f"Precision prediction will be approximate."
        )

    return {
        'ra': ra,
        'dec': dec,
        'pmra': pmra,
        'pmdec': pmdec,
        'ref_epoch': ref_epoch,
        'j_m': j_m,
        'teff_val': _teff_or_fallback(teff, gaia_id, config),
        'j_estimated': j_estimated
    }


def _get_field_jmag_archive(gaia_id, config, expansion_factor=1.0):
    """
    Query Gaia DR2 for the target star and retrieve J-band magnitudes
    for all stars in the surrounding field.

    Args:
        gaia_id: Gaia DR2 source_id of the target star
        config: Configuration dictionary
        expansion_factor: Factor to expand FOV (1.0 = config FOV, >1.0 = larger)

    Returns:
        Astropy Table containing source_id, ra, dec, J-band mag, and Teff
        for all stars in the field
    """
    # Get target coordinates from Gaia to define the search box
    target = _get_target_properties_archive(gaia_id, config)
    ra, dec = propagate_to_now(target)

    # Define search box dimensions (in degrees) from config
    width = config['field_of_view']['width_arcmin'] / 60 * expansion_factor
    height = config['field_of_view']['height_arcmin'] / 60 * expansion_factor

    # Calculate half-widths for the box search
    half_width = width / 2.0
    half_height = height / 2.0
    ra_half_width, min_dec, max_dec = _search_limits(ra, dec, half_width, half_height)

    # Query for all comparison stars in field with confirmed 2MASS J magnitudes.
    # Target is excluded — its properties are handled separately by get_target_properties.
    # Inner joins intentional here: comparison stars without confirmed J mags are excluded.
    adql = f"""
        SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.ref_epoch, tm.j_m, g.teff_val
        FROM gaiadr2.gaia_source AS g
        JOIN gaiadr2.tmass_best_neighbour AS xmatch
          ON g.source_id = xmatch.source_id
        JOIN gaiadr1.tmass_original_valid AS tm
          ON xmatch.tmass_oid = tm.tmass_oid
        WHERE {_ra_condition('g.ra', ra, ra_half_width)}
          AND g.dec BETWEEN {min_dec} AND {max_dec}
          AND g.source_id != {gaia_id}
        ORDER BY tm.j_m ASC
        """

    results = launch_job_async_with_retry(adql)

    # Propagate all positions to current epoch
    current_epoch = get_current_julian_year()

    ra_corrected = []
    dec_corrected = []

    for row in results:
        ra_new, dec_new = propagate_position(
            row['ra'],
            row['dec'],
            row['pmra'],
            row['pmdec'],
            row['ref_epoch'],
            current_epoch
        )
        ra_corrected.append(ra_new)
        dec_corrected.append(dec_new)

    # Update positions in the table
    results['ra'] = ra_corrected
    results['dec'] = dec_corrected

    return _drop_distant_stars(results, ra, dec, half_width, half_height)

DEFAULT_DB_PATH = '/gaia_database/gaia_dr3_unified_16jcut.db'
GAIA_DR3_EPOCH = 2016.0


def get_target_properties_local(gaia_id, config):
    """
    Retrieve properties of the target star from the local Gaia DR3 SQLite
    database, looked up by DR2 source_id.

    Attempts to use j_m directly. Falls back to estimating J from
    phot_g_mean_mag + teff_gspphot if j_m is NULL. Fails hard if neither
    is available.

    Args:
        gaia_id: Gaia DR2 source_id of the target star (int or str)
        config: Configuration dictionary (used for teff_fallback)

    Returns:
        dict with keys: ra, dec, pmra, pmdec, ref_epoch, j_m, teff_val,
                        j_estimated
            ra, dec: Catalogue position at ref_epoch, not the current position

    Raises:
        ValueError: If target not found, or J magnitude cannot be determined
    """
    db_path = os.environ.get('GAIADATABASEPATH', DEFAULT_DB_PATH)
    gaia_id_str = str(gaia_id)

    # Determine which declination shard to query by doing a full-sky check.
    # We don't know dec yet, so query all shards until the source is found.
    # In practice the target is nearly always in one shard so this is fast.
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        shards = [row[0] for row in cursor.fetchall()]

        row = None
        for shard in shards:
            try:
                cursor = conn.execute(
                    f"SELECT ra, dec, pmra, pmdec, phot_g_mean_mag, "
                    f"teff_gspphot, j_m FROM '{shard}' "
                    f"WHERE dr2_source_id = ?",
                    (gaia_id_str,)
                )
                result = cursor.fetchone()
                if result is not None:
                    row = result
                    break
            except Exception:
                continue
    finally:
        conn.close()

    if row is None:
        raise ValueError(
            f"Target star {gaia_id} not found in local Gaia database"
        )

    ra, dec, pmra, pmdec, g_mag, teff, j_m = row
    pmra  = _float_or_none(pmra)  or 0.0
    pmdec = _float_or_none(pmdec) or 0.0
    teff  = _float_or_none(teff)
    g_mag = _float_or_none(g_mag)
    j_m   = _float_or_none(j_m)
    j_estimated = False

    if j_m is not None:
        logging.info(f"Target {gaia_id}: using database J={j_m:.3f}")
    else:
        if teff is None:
            raise ValueError(
                f"Target star {gaia_id} has no J magnitude and no Teff in "
                f"local database. Cannot determine J magnitude."
            )
        if g_mag is None:
            raise ValueError(
                f"Target star {gaia_id} has no J magnitude and no G magnitude "
                f"in local database. Cannot determine J magnitude."
            )
        j_m = estimate_j_from_g_teff(g_mag, teff)
        j_estimated = True
        logging.warning(
            f"Target {gaia_id}: no J magnitude in database. "
            f"Estimated J={j_m:.3f} from G={g_mag:.3f}, "
            f"Teff={teff:.0f}K. Precision prediction will be approximate."
        )

    return {
        'ra': float(ra),
        'dec': float(dec),
        'pmra': pmra,
        'pmdec': pmdec,
        'ref_epoch': GAIA_DR3_EPOCH,
        'j_m': j_m,
        'teff_val': _teff_or_fallback(teff, gaia_id, config),
        'j_estimated': j_estimated
    }


def get_field_jmag_local(gaia_id, config, expansion_factor=1.0):
    """
    Query the local Gaia DR3 SQLite database for all comparison stars in
    the field surrounding the target, returning J-band magnitudes.

    Stars with no J magnitude are silently excluded (consistent with the
    INNER JOIN behaviour of the archive query).

    Args:
        gaia_id: Gaia DR2 source_id of the target star
        config: Configuration dictionary
        expansion_factor: Factor to expand FOV (1.0 = config FOV, >1.0 = larger)

    Returns:
        Astropy Table with columns: source_id, ra, dec, j_m, teff_val
    """
    import sqlite3
    from astropy.table import Table

    db_path = os.environ.get('GAIADATABASEPATH', DEFAULT_DB_PATH)

    target = get_target_properties_local(gaia_id, config)
    ra, dec = propagate_to_now(target)

    width  = config['field_of_view']['width_arcmin']  / 60 * expansion_factor
    height = config['field_of_view']['height_arcmin'] / 60 * expansion_factor
    half_width  = width  / 2.0
    half_height = height / 2.0
    ra_half_width, min_dec, max_dec = _search_limits(ra, dec, half_width, half_height)
    ra_condition = _ra_condition('ra', ra, ra_half_width)

    # Iterate over all declination shards that overlap the search box
    dec_floors = np.arange(np.floor(min_dec), np.ceil(max_dec) + 1, 1)
    gaia_id_str = str(gaia_id)

    conn = sqlite3.connect(db_path)
    rows = []
    for i in range(len(dec_floors) - 1):
        shard = f"{int(dec_floors[i])}_{int(dec_floors[i + 1])}"
        query = (
            f"SELECT source_id, ra, dec, pmra, pmdec, j_m, teff_gspphot "
            f"FROM '{shard}' "
            f"WHERE dec BETWEEN {min_dec} AND {max_dec} "
            f"AND {ra_condition} "
            f"AND j_m IS NOT NULL "
            f"AND dr2_source_id != ?"
        )
        try:
            cursor = conn.execute(query, (gaia_id_str,))
            rows.extend(cursor.fetchall())
        except Exception as e:
            logging.warning(f"Local DB query error for shard {shard}: {e}")
    conn.close()

    if not rows:
        raise ValueError(
            f"No comparison stars with J magnitudes found in local database "
            f"for field RA={ra:.3f}, Dec={dec:.3f}"
        )

    # Propagate positions to current epoch
    current_epoch = get_current_julian_year()
    delta_t = current_epoch - GAIA_DR3_EPOCH

    source_ids, ras, decs, j_mags, teffs = [], [], [], [], []
    for source_id, r, d, pmra, pmdec, j_m, teff in rows:
        try:
            ra_corr, dec_corr = propagate_position(
                r, d,
                float(pmra)  if pmra  is not None else 0.0,
                float(pmdec) if pmdec is not None else 0.0,
                GAIA_DR3_EPOCH,
                current_epoch
            )
        except Exception:
            ra_corr, dec_corr = r, d
        source_ids.append(source_id)
        ras.append(ra_corr)
        decs.append(dec_corr)
        j_mags.append(float(j_m))
        teffs.append(float(teff) if teff is not None else np.nan)

    table = Table()
    table['source_id'] = source_ids
    table['ra']        = ras
    table['dec']       = decs
    table['j_m']       = j_mags
    table['teff_val']  = teffs

    # Sort by j_m ascending, matching archive query behaviour
    table.sort('j_m')
    return _drop_distant_stars(table, ra, dec, half_width, half_height)

def get_target_properties(gaia_id, config=None, use_local_db=True):
    """
    Dispatcher: retrieve target properties from the local database (default)
    or the Gaia TAP archive. Positions are at the catalogue epoch (ref_epoch).
    """
    if use_local_db:
        return get_target_properties_local(gaia_id, config or {})
    else:
        return _get_target_properties_archive(gaia_id, config)


def get_field_jmag(gaia_id, config, expansion_factor=1.0, use_local_db=True):
    """
    Dispatcher: retrieve field J magnitudes from the local database (default)
    or the Gaia TAP archive.
    """
    if use_local_db:
        return get_field_jmag_local(gaia_id, config, expansion_factor)
    else:
        return _get_field_jmag_archive(gaia_id, config, expansion_factor)