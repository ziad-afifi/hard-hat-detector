"""Reproducible training CLI for YOLO11n (baseline) and YOLO11s (tuned).

Examples:
    python -m src.train --mode baseline
    python -m src.train --mode tuned
    python -m src.train --mode tuned --model yolo11s --epochs 40 --batch 16
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.config import (
    ASSETS_DIR,
    DATA_DIR,
    MODEL_WEIGHTS_MAP,
    MODELS_DIR,
    REPORTS_DIR,
    RUNS_DIR,
    TRAIN_PRESETS,
)
from src.utils import get_device, set_seed


def train_model(
    data_yaml: str | Path,
    mode: str = "tuned",
    model_name: str | None = None,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
    patience: int | None = None,
    run_name: str | None = None,
    set_as_default: bool = True,
    backup_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train a YOLO11 model with a reproducible preset and export best weights + plots."""
    if mode not in TRAIN_PRESETS:
        raise ValueError(f"Unknown mode '{mode}'. Choose from: {list(TRAIN_PRESETS.keys())}")

    cfg = dict(TRAIN_PRESETS[mode])

    # Apply explicit CLI overrides when provided
    if model_name:
        cfg["model"] = MODEL_WEIGHTS_MAP.get(model_name, model_name)
    if epochs is not None:
        cfg["epochs"] = epochs
    if imgsz is not None:
        cfg["imgsz"] = imgsz
    if batch is not None:
        cfg["batch"] = batch
    if patience is not None:
        cfg["patience"] = patience

    model_weights = cfg.pop("model")
    model_stem = Path(model_weights).stem
    exp_name = run_name or f"{model_stem}_{mode}"

    data_path = Path(data_yaml).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(
            f"data.yaml not found at {data_path}. Run `python -m src.data_loader` first."
        )

    set_seed(cfg.get("seed", 42))
    device = get_device()

    print("=" * 66)
    print(f"STARTING TRAINING: {exp_name}")
    print("=" * 66)
    print(f"  Base weights : {model_weights}")
    print(f"  Data YAML    : {data_path}")
    print(f"  Device       : {device}")
    print(f"  Hyperparams  : {cfg}")

    model = YOLO(model_weights)

    # Disconnect-proof callback: sync best.pt to backup_dir (e.g., Google Drive) every time it improves
    backup_path = Path(backup_dir).resolve() if backup_dir else None
    if backup_path is not None:
        backup_path.mkdir(parents=True, exist_ok=True)
        last_mtime = {"t": 0.0}

        def _sync_best_checkpoint(trainer: Any) -> None:
            best_file = Path(trainer.best)
            if best_file.is_file():
                mtime = best_file.stat().st_mtime
                if mtime > last_mtime["t"]:
                    last_mtime["t"] = mtime
                    shutil.copy2(best_file, backup_path / f"{exp_name}_best.pt")
                    if set_as_default:
                        shutil.copy2(best_file, backup_path / "best.pt")

        model.add_callback("on_fit_epoch_end", _sync_best_checkpoint)
        print(f"  Auto-backup  : {backup_path} (synced via on_fit_epoch_end callback)")

    train_results = model.train(
        data=str(data_path),
        device=device,
        project=str((RUNS_DIR / "detect").resolve()),
        name=exp_name,
        exist_ok=True,
        save=True,
        plots=True,
        **cfg,
    )

    run_dir = Path(train_results.save_dir).resolve()
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected best.pt at {best_pt}, but it was not created.")

    # Export best weights to models/ so evaluation, inference, and Gradio find them cleanly
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    exported_weights = MODELS_DIR / f"{exp_name}_best.pt"
    shutil.copy2(best_pt, exported_weights)

    default_weights = MODELS_DIR / "best.pt"
    if set_as_default:
        shutil.copy2(best_pt, default_weights)

    # Copy key diagnostic plots into assets/ for README & reports
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for plot_name in ("results.png", "confusion_matrix_normalized.png", "confusion_matrix.png"):
        src_plot = run_dir / plot_name
        if src_plot.is_file():
            shutil.copy2(src_plot, ASSETS_DIR / f"{exp_name}_{plot_name}")
            if backup_path is not None:
                shutil.copy2(src_plot, backup_path / f"{exp_name}_{plot_name}")

    summary = {
        "experiment": exp_name,
        "mode": mode,
        "base_weights": model_weights,
        "run_dir": str(run_dir),
        "best_weights": str(exported_weights),
        "default_weights": str(default_weights) if set_as_default else None,
        "hyperparams": cfg,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / f"{exp_name}_train.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete!")
    print(f"  Run directory    : {run_dir}")
    print(f"  Exported weights : {exported_weights}")
    if set_as_default:
        print(f"  Default weights  : {default_weights}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 hard-hat safety detector.")
    parser.add_argument("--data", default=str(DATA_DIR / "data_clean.yaml"))
    parser.add_argument("--mode", choices=["baseline", "tuned"], default="tuned")
    parser.add_argument("--model", default=None, help="Override model (e.g., yolo11n or yolo11s).")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--name", default=None, help="Custom experiment name.")
    parser.add_argument(
        "--no-default",
        action="store_true",
        help="Do not overwrite models/best.pt with this run's checkpoint.",
    )
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="Optional persistent folder (e.g., Google Drive) synced on every best.pt update.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        data_yaml=args.data,
        mode=args.mode,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        run_name=args.name,
        set_as_default=not args.no_default,
        backup_dir=args.backup_dir,
    )
