"""Shared utilities for credentials, dataset discovery, visualization, and safety summaries."""

import glob
import os
import random
from getpass import getpass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from dotenv import load_dotenv

from src.config import (
    CLASS_COLOR_MAP,
    DEFAULT_SEED,
    FALLBACK_COLORS,
    IMAGE_EXTENSIONS,
    PROJECT_ROOT,
    VIDEO_EXTENSIONS,
)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cpu: bool = False) -> int | str:
    """Return CUDA device 0 when available (unless CPU is explicitly requested)."""
    if not prefer_cpu and torch.cuda.is_available():
        return 0
    return "cpu"


def get_roboflow_api_key(interactive: bool = True) -> str:
    """
    Safely load ROBOFLOW_API_KEY without ever hardcoding secrets.
    Lookup order: Kaggle Secrets -> Google Colab Secrets -> .env / env var -> hidden prompt.
    """
    # 1. Kaggle Secrets
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        key = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")
        if key:
            return key.strip()
    except Exception:
        pass

    # 2. Google Colab Secrets
    try:
        from google.colab import userdata  # type: ignore

        key = userdata.get("ROBOFLOW_API_KEY")
        if key:
            return key.strip()
    except Exception:
        pass

    # 3. Local .env file or OS environment variable
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if key and key != "your_roboflow_api_key_here":
        return key

    # 4. Safe hidden prompt fallback
    if interactive:
        return getpass("Enter ROBOFLOW_API_KEY: ").strip()

    raise ValueError(
        "ROBOFLOW_API_KEY not found. Set it in Kaggle Secrets, Colab Secrets, .env, or environment."
    )


def get_image_files(folder: str | Path | None) -> list[Path]:
    """Return sorted image file paths inside a directory."""
    if not folder:
        return []
    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []
    return sorted(
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_video_files(folder: str | Path | None) -> list[Path]:
    """Return sorted video file paths inside a directory."""
    if not folder:
        return []
    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []
    return sorted(
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def find_yolo_dataset_info(root_dir: str | Path) -> tuple[Path | None, dict[str, dict[str, Path]]]:
    """
    Locate data.yaml and train/val/test image & label folders.
    Handles both Roboflow layout (<split>/images) and standard Ultralytics layout (images/<split>).
    """
    root = Path(root_dir).resolve()
    yaml_candidates = sorted(
        Path(p) for p in glob.glob(str(root / "**" / "*.yaml"), recursive=True)
        if not Path(p).name.endswith("_clean.yaml")
    )
    yaml_path = yaml_candidates[0] if yaml_candidates else None
    base_dir = yaml_path.parent if yaml_path else root

    split_aliases = {
        "train": ["train"],
        "val": ["valid", "val"],
        "test": ["test"],
    }

    search_roots = [base_dir] + [p for p in base_dir.iterdir() if p.is_dir()]
    splits: dict[str, dict[str, Path]] = {}

    for candidate in search_roots:
        for split_name, aliases in split_aliases.items():
            if split_name in splits:
                continue
            for alias in aliases:
                # Layout A: <split>/images and <split>/labels (Roboflow default)
                img_a, lbl_a = candidate / alias / "images", candidate / alias / "labels"
                # Layout B: images/<split> and labels/<split>
                img_b, lbl_b = candidate / "images" / alias, candidate / "labels" / alias

                if img_a.is_dir():
                    splits[split_name] = {"images": img_a, "labels": lbl_a}
                    break
                if img_b.is_dir():
                    splits[split_name] = {"images": img_b, "labels": lbl_b}
                    break

    return yaml_path, splits


def load_class_names(yaml_path: str | Path | None) -> dict[int, str]:
    """Load class_id -> class_name dictionary from a YOLO data.yaml file."""
    if not yaml_path or not Path(yaml_path).is_file():
        return {}
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        return {i: str(name) for i, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    return {}


def write_clean_data_yaml(
    splits: dict[str, dict[str, Path]],
    class_names: dict[int, str],
    output_path: str | Path,
) -> Path:
    """
    Write a Colab-safe data.yaml with verified absolute paths.
    Prevents Ultralytics FileNotFoundError caused by relative '../train/images' paths.
    """
    if "train" not in splits:
        raise FileNotFoundError("Dataset is missing a 'train' split.")

    val_key = "val" if "val" in splits else "test"
    if val_key not in splits:
        raise FileNotFoundError("Dataset is missing both 'val' and 'test' splits.")

    ordered_names = [class_names[i] for i in sorted(class_names.keys())]
    payload: dict[str, Any] = {
        "train": str(splits["train"]["images"].resolve()),
        "val": str(splits[val_key]["images"].resolve()),
        "nc": len(ordered_names),
        "names": ordered_names,
    }
    if "test" in splits:
        payload["test"] = str(splits["test"]["images"].resolve())

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return out


def get_class_color(class_id: int, class_name: str = "") -> tuple[int, int, int]:
    """Return consistent RGB color for a class (green=helmet, red=head, blue=person)."""
    key = class_name.strip().lower()
    if key in CLASS_COLOR_MAP:
        return CLASS_COLOR_MAP[key]
    return FALLBACK_COLORS[class_id % len(FALLBACK_COLORS)]


def draw_yolo_boxes(
    img_rgb: np.ndarray,
    label_path: str | Path,
    class_names: dict[int, str],
) -> np.ndarray:
    """Draw ground-truth YOLO bounding boxes onto an RGB image for visual verification."""
    annotated = img_rgb.copy()
    img_h, img_w = annotated.shape[:2]
    lbl_file = Path(label_path)

    if not lbl_file.is_file():
        return annotated

    with open(lbl_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue

        cid = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])

        x1 = max(0, int((cx - bw / 2) * img_w))
        y1 = max(0, int((cy - bh / 2) * img_h))
        x2 = min(img_w - 1, int((cx + bw / 2) * img_w))
        y2 = min(img_h - 1, int((cy + bh / 2) * img_h))

        cname = class_names.get(cid, f"class_{cid}")
        color = get_class_color(cid, cname)
        thickness = max(2, int(min(img_w, img_h) / 250))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        font_scale = max(0.5, min(img_w, img_h) / 900)
        (tw, th), _ = cv2.getTextSize(cname, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        text_y = max(y1 - 6, th + 6)
        cv2.rectangle(annotated, (x1, text_y - th - 6), (x1 + tw + 6, text_y + 2), color, -1)
        cv2.putText(
            annotated,
            cname,
            (x1 + 3, text_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def summarize_safety_detections(class_counts: dict[str, int]) -> dict[str, Any]:
    """
    Compute construction-site PPE safety compliance metrics from detected class counts.
    Treats 'helmet' as compliant and 'head' (unprotected head) as a PPE violation.
    """
    lower_counts = {k.lower(): int(v) for k, v in class_counts.items()}
    helmets = lower_counts.get("helmet", 0)
    unprotected_heads = lower_counts.get("head", 0)
    persons = lower_counts.get("person", 0)
    total_heads = helmets + unprotected_heads

    if total_heads == 0:
        compliance_pct = None
        status = "No workers detected"
    elif unprotected_heads == 0:
        compliance_pct = 100.0
        status = f"COMPLIANT — All {helmets} detected worker(s) wearing hard hats"
    else:
        compliance_pct = round(100.0 * helmets / total_heads, 1)
        status = (
            f"PPE ALERT — {unprotected_heads} unprotected head(s) detected "
            f"({helmets}/{total_heads} compliant, {compliance_pct}%)"
        )

    return {
        "helmets": helmets,
        "unprotected_heads": unprotected_heads,
        "persons": persons,
        "compliance_pct": compliance_pct,
        "status": status,
    }
