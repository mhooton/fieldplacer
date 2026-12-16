import os
from datetime import datetime
from paths import get_runs_dir

def to_float(value):
    """
    Convert various astropy/numpy types to plain Python float.

    Args:
        value: Quantity, masked array, numpy scalar, or numeric value

    Returns:
        Plain Python float
    """
    # Handle Quantity objects
    if hasattr(value, 'value'):
        value = value.value
    # Handle arrays/masked arrays - extract scalar
    if hasattr(value, 'item'):
        value = value.item()
    # Handle remaining masked array cases
    if hasattr(value, 'data'):
        value = value.data
        if hasattr(value, 'item'):
            value = value.item()
    return float(value)

def labelled(name, config=None):
    """
    Add the run's label to a folder name, so different instruments and settings do not overwrite each other.

    Runs that use reference_image in config.json, rather than an instrument profile, have no label.
    """
    label = (config or {}).get('run_label')
    return f"{name}_{label}" if label else name


def output_suffix(config):
    """Get the part of an output file name that says which instrument and bad pixel map were used."""
    def stem(path):
        return os.path.splitext(os.path.basename(path))[0]

    instrument = config.get('instrument') or (
        stem(config['reference_image']) if 'reference_image' in config else 'noref')
    return f"{instrument}_{stem(config['detector'].get('bad_pixel_map_path') or 'nobadpixelmap')}"


def create_run_directory(gaia_id, output_dir=None, config=None):
    """
    Create output directory for this run.

    Args:
        gaia_id: Gaia DR2 source_id
        output_dir: Optional pre-created output directory path
        config: Configuration dictionary, which may set runs_dir

    Returns:
        Absolute path to run directory
    """

    # If output_dir provided (e.g., from batch mode), use it
    if output_dir is not None:
        return output_dir

    date_str = datetime.now().strftime("%Y%m%d")
    run_dir = get_runs_dir(config) / labelled(f"{gaia_id}_{date_str}", config)

    # Create directory (overwrite if exists)
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir
