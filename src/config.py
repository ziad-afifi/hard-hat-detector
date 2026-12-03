"""Centralized configuration, paths, and training presets for hard-hat-detector."""

from pathlib import Path
from typing import Any

# Project directory layout (resolved relative to this file so CLI & notebooks agree)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "hard-hat"
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
ASSETS_DIR = PROJECT_ROOT / "assets"
TEST_SAMPLES_DIR = ASSETS_DIR / "test_samples"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Roboflow Universe dataset: Hard Hat Workers (~7,000 images; helmet, head, person)
ROBOFLOW_WORKSPACE = "roboflow-universe-projects"
ROBOFLOW_PROJECT = "hard-hat-workers"
ROBOFLOW_VERSION = 1
ROBOFLOW_EXPORT_FORMAT = "yolov11"

# Quality benchmarks defined in the project brief
TARGET_MAP50 = 0.80
TARGET_MAP50_95 = 0.50

# Reproducibility & media extensions
DEFAULT_SEED = 42
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

# Supported model shortcuts
MODEL_WEIGHTS_MAP = {
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
}

# RGB color palette keyed by lowercase class name for consistent visual readability
CLASS_COLOR_MAP = {
    "helmet": (46, 204, 113),   # Green -> safe / compliant
    "head": (231, 76, 60),      # Red -> missing hard hat (violation)
    "person": (52, 152, 219),   # Blue -> person context
}
FALLBACK_COLORS = [
    (46, 204, 113),
    (231, 76, 60),
    (52, 152, 219),
    (241, 196, 15),
]

# Training presets:
# - baseline: quick YOLO11n run to verify the end-to-end pipeline
# - tuned: higher-capacity YOLO11s run with construction-site augmentations,
#          cosine LR schedule, early stopping (patience), and mosaic disable on final epochs
TRAIN_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {
        "model": "yolo11n.pt",
        "epochs": 15,
        "imgsz": 640,
        "batch": 16,
        "patience": 8,
        "cos_lr": False,
        "amp": True,
        "workers": 2,
        "seed": DEFAULT_SEED,
    },
    "tuned": {
        "model": "yolo11s.pt",
        "epochs": 50,
        "imgsz": 640,
        "batch": 16,
        "patience": 12,
        "cos_lr": True,
        "amp": True,
        "workers": 2,
        "seed": DEFAULT_SEED,
        # Construction-site augmentations: lighting shifts, mild tilt, scale/crop
        # flipud=0.0 because workers and helmets are never upside down
        "hsv_h": 0.015,
        "hsv_s": 0.6,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.5,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 1.0,
        "close_mosaic": 10,
    },
}
