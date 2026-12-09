"""Project-wide constants shared by the training, evaluation and inference code."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = 48
NUM_CHANNELS = 1

# Shared by all tasks so every experiment uses the same train/validation split.
SEED = 42
