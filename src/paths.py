# src/paths.py
import os
from pathlib import Path

# The top of the repository, assuming paths.py is in src/
PROJECT_ROOT = Path(__file__).parent.resolve().parent

# Define standard directories
CONFIG_DIR = PROJECT_ROOT / "configs"
BPM_DIR = PROJECT_ROOT / "BPMs"
REF_IMAGE_DIR = PROJECT_ROOT / "ref_images"
INSTRUMENT_DIR = PROJECT_ROOT / "instruments"
CURVES_DIR = INSTRUMENT_DIR / "curves"
MPHOT_CACHE_DIR = PROJECT_ROOT / ".mphot_cache"


def get_runs_dir(config=None):
    """
    Get the output directory for runs.

    Args:
        config: Configuration dictionary, which may set runs_dir

    Returns:
        Path given by config['runs_dir'], or else the environment variable FIELDPLACER_RUNS_DIR,
        or else PROJECT_ROOT / "runs"
    """
    return Path((config or {}).get('runs_dir') or os.environ.get('FIELDPLACER_RUNS_DIR') or PROJECT_ROOT / "runs")


def short_path(path):
    """Get a path as text to save in results: relative to PROJECT_ROOT if it is inside it."""
    if not path:
        return ''
    path = Path(path)
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)
