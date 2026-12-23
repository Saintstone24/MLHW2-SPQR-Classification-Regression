"""
Machine-specific paths.

Copy this file to `src/local_paths.py` (ignored by git) and edit the values.
The defaults point to the dataset inside the repository root.
"""
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

ANNOTATIONS_FILE = str(_REPO_ROOT / "spqr_dataset" / "raw" / "corrected_bbx_annotations.csv")
IMG_DIR = str(_REPO_ROOT / "spqr_dataset" / "images")

# Where Ray Tune stores experiment results (must be an absolute path)
RAY_STORAGE_PATH = str(_REPO_ROOT / "ray_results")
