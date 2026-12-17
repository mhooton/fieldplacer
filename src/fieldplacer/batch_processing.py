from datetime import datetime
from pathlib import Path
import csv
import json
from .paths import get_runs_dir, short_path

def _is_pipe_delimited(target_list_path):
    """
    Sniff whether a file uses pipe-delimited format.

    Returns True if any non-comment, non-empty line contains a '|' character.
    """
    with open(target_list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '|' in line:
                return True
    return False


def _read_pipe_delimited_target_list(target_list_path):
    """
    Read Gaia DR2 IDs from a pipe-delimited target list with a named GAIA_ID column.

    Expects a format like:
        | OBJECT | RA | DEC | ... | GAIA_ID | ... |

    Skips separator rows (lines consisting only of |, -, and whitespace).
    Skips rows where GAIA_ID is empty or non-numeric.

    Args:
        target_list_path: Path object to the target list file

    Returns:
        List of Gaia DR2 IDs as integers
    """
    gaia_ids = []
    gaia_col_idx = None

    with open(target_list_path, 'r') as f:
        for line in f:
            line = line.strip()

            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue

            # Skip separator rows (e.g. |---|---|...)
            if all(c in '|-+ \t' for c in line):
                continue

            # Split on '|' and strip whitespace from each cell
            parts = [p.strip() for p in line.split('|')]
            # Remove only the leading and trailing empty strings caused by outer '|'
            if parts and parts[0] == '':
                parts = parts[1:]
            if parts and parts[-1] == '':
                parts = parts[:-1]

            if not parts:
                continue

            # Identify header row by looking for 'GAIA_ID'
            if gaia_col_idx is None:
                if 'GAIA_ID' in parts:
                    gaia_col_idx = parts.index('GAIA_ID')
                continue  # Header row itself is not data

            # Extract GAIA_ID value
            if gaia_col_idx >= len(parts):
                continue

            gaia_id_str = parts[gaia_col_idx]
            if not gaia_id_str:
                continue

            try:
                gaia_id = int(gaia_id_str)
                gaia_ids.append(gaia_id)
            except ValueError:
                continue

    return gaia_ids


def _read_positional_target_list(target_list_path):
    """
    Read Gaia DR2 IDs from a positional (space/comma-separated) target list.

    Expects Gaia IDs in the 3rd column (0-indexed: 2).
    Skips lines starting with # or that don't have at least 3 columns.

    Args:
        target_list_path: Path object to the target list file

    Returns:
        List of Gaia DR2 IDs as integers
    """
    gaia_ids = []

    with open(target_list_path, 'r') as f:
        for line in f:
            line = line.strip()

            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue

            # Split by whitespace or comma
            parts = line.replace(',', ' ').split()

            if len(parts) >= 3:
                try:
                    gaia_id = int(parts[2])  # 3rd column (0-indexed: 2)
                    gaia_ids.append(gaia_id)
                except ValueError:
                    continue

    return gaia_ids


def read_target_list(filename):
    """
    Read Gaia DR2 IDs from a target list file.

    Supports two formats, detected automatically:
      - Pipe-delimited table with a named GAIA_ID column (e.g. exported from a
        catalogue tool). Example header row: | OBJECT | RA | DEC | GAIA_ID | ...
      - Legacy positional format: space/comma-separated with Gaia ID in the 3rd column.

    Args:
        filename: Path to the file, or the name of one in a target_lists folder in the current folder

    Returns:
        List of Gaia DR2 IDs as integers
    """
    target_list_path = Path(filename).expanduser()
    if not target_list_path.exists() and (Path('target_lists') / filename).exists():
        target_list_path = Path('target_lists') / filename

    if not target_list_path.exists():
        raise FileNotFoundError(f"Target list not found: {target_list_path}")

    if _is_pipe_delimited(target_list_path):
        print(f"Detected pipe-delimited format for {filename}")
        gaia_ids = _read_pipe_delimited_target_list(target_list_path)
    else:
        print(f"Detected positional format for {filename}")
        gaia_ids = _read_positional_target_list(target_list_path)

    print(f"Read {len(gaia_ids)} targets from {filename}")
    return gaia_ids


def create_batch_directory(config=None):
    """
    Create batch output directory.

    Args:
        config: Configuration dictionary, which may set runs_dir

    Returns:
        Absolute path to batch directory
    """

    date_str = datetime.now().strftime("%Y%m%d")
    batch_dir = get_runs_dir(config) / f"batch_{date_str}"

    # Create directory
    batch_dir.mkdir(parents=True, exist_ok=True)

    return batch_dir


# Columns of the batch summary
CSV_COLUMNS = [
    'gaia_id',
    'status',
    'timestamp',
    'target_ra',
    'target_dec',
    'optimal_x',
    'optimal_y',
    'detector_center_ra',
    'detector_center_dec',
    'target_offset_x',
    'target_offset_y',
    'target_offset_ra_arcsec',
    'target_offset_dec_arcsec',
    'precision',
    'n_comparison_stars',
    'combined_mag',
    'target_jmag',
    'target_teff',
    'distance_to_hazard',
    'reference_image',
    'bad_pixel_map',
    'processing_time_seconds',
    'error_message',
    'instrument',
    'precision_model',
    'band',
    'target_mag',
    'exposure_time_s',
    'bin_minutes',
    'rotate_deg',
    'blended_light'
]


def initialize_batch_csv(batch_dir):
    """
    Create and initialize batch summary CSV file.

    Args:
        batch_dir: Path to batch directory

    Returns:
        Path to CSV file
    """

    date_str = datetime.now().strftime("%Y%m%d")
    csv_path = batch_dir / f"batch_summary_{date_str}.csv"

    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(CSV_COLUMNS)

    return csv_path


def append_to_batch_csv(csv_path, result):
    """
    Append a result row to the batch CSV.

    Args:
        csv_path: Path to CSV file
        result: Dictionary with result data
    """
    # Use the columns the file already has, so that batches started by older versions can be resumed
    with open(csv_path, 'r', newline='') as f:
        columns = next(csv.reader(f))

    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, columns, restval='', extrasaction='ignore')
        writer.writerow({key: '' if value is None else value for key, value in result.items()})


def _instrument_settings(config):
    """
    Get the settings of the instrument that affect results, in the form they have in a JSON file.
    """
    keys = ('instrument', 'precision_model', 'band', 'rotate_deg', 'wcs', 'comparison_star_limits', 'telescope',
            'camera', 'throughput', 'conditions', 'exposure')
    return json.loads(json.dumps({key: config[key] for key in keys if key in config}))


def save_batch_metadata(batch_dir, date_str, target_list_file, config):
    """
    Save batch metadata for resumption consistency.

    Args:
        batch_dir: Path to batch directory
        date_str: Batch date string (YYYYMMDD)
        target_list_file: Target list filename
        config: Configuration dictionary
    """

    metadata = {
        'batch_date': date_str,
        'created_timestamp': datetime.now().isoformat(),
        'target_list': target_list_file,
        'bad_pixel_map': short_path(config['detector']['bad_pixel_map_path']),
        'reference_image': short_path(config.get('reference_image')),
        'aperture_radius': config['aperture']['radius_pixels'],
        'grid_spacing': config['optimization']['grid_spacing_pixels'],
        'edge_padding': config['detector']['edge_padding_pixels'],
        'detector_width': config['detector']['width_pixels'],
        'detector_height': config['detector']['height_pixels']
    }
    metadata['instrument_settings'] = _instrument_settings(config)

    metadata_path = batch_dir / 'batch_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Batch metadata saved to: {metadata_path}")


def load_and_validate_batch_metadata(batch_dir, config, force_config=False):
    """
    Load batch metadata and validate against current config.

    Args:
        batch_dir: Path to batch directory
        config: Current configuration dictionary
        force_config: If True, skip validation and use original config

    Returns:
        metadata dictionary

    Raises:
        ValueError if validation fails and force_config=False
    """

    metadata_path = batch_dir / 'batch_metadata.json'

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Batch metadata not found: {metadata_path}\n"
            f"Cannot resume batch - metadata file is missing."
        )

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    print(f"\n=== Batch Resume Validation ===")
    print(f"Original batch date: {metadata['batch_date']}")
    print(f"Target list: {metadata['target_list']}")
    print(f"Bad pixel map: {metadata['bad_pixel_map']}")
    print(f"Reference image: {metadata['reference_image']}")

    # Validate critical parameters
    mismatches = []

    if config['aperture']['radius_pixels'] != metadata['aperture_radius']:
        mismatches.append(
            f"Aperture radius: {config['aperture']['radius_pixels']} vs {metadata['aperture_radius']}"
        )

    if config['optimization']['grid_spacing_pixels'] != metadata['grid_spacing']:
        mismatches.append(
            f"Grid spacing: {config['optimization']['grid_spacing_pixels']} vs {metadata['grid_spacing']}"
        )

    if config['detector']['edge_padding_pixels'] != metadata['edge_padding']:
        mismatches.append(
            f"Edge padding: {config['detector']['edge_padding_pixels']} vs {metadata['edge_padding']}"
        )

    if config['detector']['width_pixels'] != metadata['detector_width']:
        mismatches.append(
            f"Detector width: {config['detector']['width_pixels']} vs {metadata['detector_width']}"
        )

    if config['detector']['height_pixels'] != metadata['detector_height']:
        mismatches.append(
            f"Detector height: {config['detector']['height_pixels']} vs {metadata['detector_height']}"
        )

    original, current = metadata.get('instrument_settings'), _instrument_settings(config)
    if original is None:
        # Batches this old used a decision tree, which has been removed
        original = {'precision_model': 'decision tree'}
        current = {'precision_model': config['precision_model']}
    for key in sorted({*original, *current}):
        if original.get(key) != current.get(key):
            mismatches.append(f"{key}: {current.get(key)} vs {original.get(key)}")

    if mismatches:
        error_msg = "\nERROR: Configuration mismatch detected:\n"
        for mismatch in mismatches:
            error_msg += f"  - {mismatch}\n"
        error_msg += "\nCannot resume batch with different parameters.\n"
        error_msg += "Use --force-config to override (not recommended)."

        if not force_config:
            raise ValueError(error_msg)
        else:
            print("\nWARNING: Configuration mismatch detected but proceeding due to --force-config:")
            for mismatch in mismatches:
                print(f"  - {mismatch}")

    return metadata


def read_completed_targets(csv_path, skip_failed=False):
    """
    Read list of completed Gaia IDs from batch CSV.

    Args:
        csv_path: Path to batch CSV file
        skip_failed: If True, include FAILED targets in completed list (skip retrying)

    Returns:
        Set of Gaia IDs that should be skipped
    """


    if not csv_path.exists():
        return set()

    completed_ids = set()
    failed_ids = set()

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            gaia_id = int(row['gaia_id'])
            status = row['status']

            if status == 'SUCCESS':
                completed_ids.add(gaia_id)
            elif status == 'FAILED':
                failed_ids.add(gaia_id)

    if skip_failed:
        # Skip both successful and failed targets
        return completed_ids | failed_ids
    else:
        # Only skip successful targets (retry failed ones)
        return completed_ids