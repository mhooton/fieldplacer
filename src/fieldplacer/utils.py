import os
import re
from datetime import datetime
from .paths import get_runs_dir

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

    SPIRIT runs have no label, unless --instrument, --precision or --rotate was used.
    """
    label = (config or {}).get('run_label')
    return f"{name}_{label}" if label else name


class GaiaID(int):
    """
    A Gaia ID that knows which release it is from.

    The same number can be a different star in another release, so IDs are only equal if their releases are too. A plain
    number is a DR2 ID.
    """
    def __new__(cls, number, release=None):
        new = super().__new__(cls, number)
        new.release = release or getattr(number, 'release', 2)
        return new

    def __getnewargs__(self):  # to send it to other processes
        return int(self), self.release

    def __eq__(self, other):
        same = super().__eq__(other)
        return same and self.release == getattr(other, 'release', 2) if same is not NotImplemented else same

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(int(self))

    @property
    def full(self):
        """The ID with its release, such as 'Gaia DR2 2635476908753563008'."""
        return f"Gaia DR{self.release} {self}"


def target_name(gaia_id, config=None):
    """Get the name that the user gave for a target, or None if they gave its Gaia ID."""
    return (config or {}).get('target_names', {}).get(GaiaID(gaia_id))


def describe_target(gaia_id, config=None):
    """Get what to call a target in messages and the titles of pictures."""
    name, full_id = target_name(gaia_id, config), GaiaID(gaia_id).full
    return f"{name} ({full_id})" if name else full_id


def safe_name(name):
    """Get a name with only characters that can be in a file name."""
    return re.sub(r'[^\w.+-]+', '_', str(name)).strip('_.') or 'target'


def file_name(gaia_id, config=None):
    """Get what to call a target in the names of files and folders: its name, or else its Gaia ID."""
    gaia_id = GaiaID(gaia_id)
    return safe_name(target_name(gaia_id, config) or (gaia_id if gaia_id.release == 2 else gaia_id.full))


def output_suffix(config):
    """Get the part of an output file name that says which instrument and bad pixel map were used."""
    def stem(path):
        return os.path.splitext(os.path.basename(path))[0]

    instrument = stem(config['reference_image']) if 'reference_image' in config else config['instrument']
    return f"{instrument}_{stem(config['detector'].get('bad_pixel_map_path') or 'nobadpixelmap')}"


def create_run_directory(name, output_dir=None, config=None):
    """
    Create output directory for this run.

    Args:
        name: Start of the folder's name, such as from file_name
        output_dir: Optional pre-created output directory path
        config: Configuration dictionary, which may set runs_dir

    Returns:
        Absolute path to run directory
    """

    # If output_dir provided (e.g., from batch mode), use it
    if output_dir is not None:
        return output_dir

    date_str = datetime.now().strftime("%Y%m%d")
    run_dir = get_runs_dir(config) / labelled(f"{name}_{date_str}", config)

    # Create directory (overwrite if exists)
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir
