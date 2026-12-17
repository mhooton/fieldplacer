"""Where files are: those supplied with fieldplacer, the user's own, and results."""
import os
from pathlib import Path

# Supplied with fieldplacer. May be read-only.
DATA_DIR = Path(__file__).resolve().parent / 'data'
CURVES_DIR = DATA_DIR / 'curves'


def home_dir():
    """
    Get the folder for the user's own instruments, bad pixel maps and downloaded files.

    This is the environment variable FIELDPLACER_HOME, or .fieldplacer in the user's home folder.
    """
    return Path(os.environ.get('FIELDPLACER_HOME') or Path.home() / '.fieldplacer').expanduser()


def find_file(name, kind, only_name=False):
    """
    Find a file from a path, or from the name of one that is the user's own or supplied.

    Args:
        name: Path or name
        kind: Folder to look in: 'instruments' or 'bad_pixel_maps'
        only_name: Do not treat name as a path, so that files in the current folder are not used

    Returns:
        Path, which may not exist. The user's own files are used before supplied ones.
    """
    path = Path(name).expanduser()
    if path.is_file() and not only_name:
        return path.absolute()
    for folder in (home_dir() / kind, DATA_DIR / kind):
        if (folder / path).is_file():
            return folder / path
    return path


def get_runs_dir(config=None):
    """
    Get the output directory for runs.

    Args:
        config: Configuration dictionary, which may set runs_dir

    Returns:
        Path given by config['runs_dir'], or else the environment variable FIELDPLACER_RUNS_DIR,
        or else fieldplacer_runs in the current folder
    """
    runs_dir = (config or {}).get('runs_dir') or os.environ.get('FIELDPLACER_RUNS_DIR') or 'fieldplacer_runs'
    return Path(runs_dir).expanduser().absolute()


def short_path(path):
    """Get a path as text to save in results: only the name, if find_file can find it from that."""
    if not path:
        return ''
    path = Path(path)
    if path.parent in (folder / 'bad_pixel_maps' for folder in (home_dir(), DATA_DIR)):
        return path.name
    return str(path)
