# src/paths.py
import json
from pathlib import Path

# Get the absolute path to the spirit_precision directory
# Assumes paths.py is in spirit_precision/src/
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.resolve()

# Define standard directories
CONFIG_DIR = PROJECT_ROOT / "configs"
BPM_DIR = PROJECT_ROOT / "BPMs"
REF_IMAGE_DIR = PROJECT_ROOT / "ref_images"
MODEL_PATH = CONFIG_DIR / "precision_prediction_model.joblib"
INSTRUMENT_DIR = PROJECT_ROOT / "instruments"
CURVES_DIR = INSTRUMENT_DIR / "curves"
MPHOT_CACHE_DIR = PROJECT_ROOT / ".mphot_cache"

# Default RUNS_DIR: from config.json if present, otherwise PROJECT_ROOT / "runs".
# Use get_runs_dir(config) where a config is loaded, as --config may name another file.
_config_path = CONFIG_DIR / "config.json"
_runs_dir_override = None
if _config_path.exists():
    with open(_config_path, 'r') as _f:
        _cfg = json.load(_f)
    _runs_dir_override = _cfg.get('runs_dir')

if _runs_dir_override:
    RUNS_DIR = Path(_runs_dir_override)
else:
    RUNS_DIR = PROJECT_ROOT / "runs"


def get_runs_dir(config=None):
    """
    Get the output directory for runs.

    Args:
        config: Configuration dictionary (if None, uses the default config.json)

    Returns:
        Path given by config['runs_dir'], or PROJECT_ROOT / "runs" if it is not set
    """
    if config is None:
        return RUNS_DIR
    runs_dir = config.get('runs_dir')
    return Path(runs_dir) if runs_dir else PROJECT_ROOT / "runs"
