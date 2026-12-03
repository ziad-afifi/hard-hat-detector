"""Evaluate a trained YOLO11 model on the test split and benchmark GPU/CPU FPS.

Examples:
    python -m src.evaluate --weights models/yolo11n_baseline_best.pt --name yolo11n_baseline
    python -m src.evaluate --weights models/yolo11s_tuned_best.pt --name yolo11s_tuned
"""

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from src.config import (
    ASSETS_DIR,
    DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_MAP50,
    TARGET_MAP50_95,
)
from src.utils import find_yolo_dataset_info, get_device, get_image_files


def benchmark_fps(
    weights_path: str | Path,
    sample_images: list[Path],
    imgsz: int = 640,
    device: int | str = "cpu",
    num_runs: int = 30,
) -> dict[str, float]:
    """Measure real-world inference latency (ms/img) and throughput (FPS) on a given device."""
    if not sample_images:
        return {"device": str(device), "fps": 0.0, "ms_per_img": 0.0}

    model = YOLO(str(weights_path))
    test_batch = [str(sample_images[i % len(sample_images)]) for i in range(num_runs)]

    # Warmup passes to exclude model/CUDA initialization overhead
    for warmup_img in test_batch[:3]:
        model.predict(source=warmup_img, imgsz=imgsz, device=device, verbose=False)

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    for img_path in test_batch:
        model.predict(source=img_path, imgsz=imgsz, device=device, verbose=False)

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    ms_per_img = (elapsed / len(test_batch)) * 1000.0
    fps = len(test_batch) / max(elapsed, 1e-6)
    return {
        "device": "cuda:0" if device != "cpu" else "cpu",
        "fps": round(fps, 2),
        "ms_per_img": round(ms_per_img, 2),
    }


def evaluate_model(
    weights_path: str | Path,
    data_yaml: str | Path = DATA_DIR / "data_clean.yaml",
    split: str = "test",
    imgsz: int = 640,
    run_name: str | None = None,
    run_fps_benchmark: bool = True,
) -> dict[str, Any]:
    """Run Ultralytics validation on the specified split, check target thresholds, and log FPS."""
    weights = Path(weights_path).resolve()
    data_path = Path(data_yaml).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not data_path.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")

    exp_name = run_name or weights.stem
    device = get_device()
    model = YOLO(str(weights))

    metrics = model.val(
        data=str(data_path),
        split=split,
        imgsz=imgsz,
        device=device,
        plots=True,
    )

    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    pass_map50 = map50 >= TARGET_MAP50
    pass_map50_95 = map50_95 >= TARGET_MAP50_95

    # Per-class Precision, Recall, AP50, and AP50-95
    per_class: list[dict[str, Any]] = []
    for idx, cid in enumerate(metrics.box.ap_class_index):
        cname = model.names.get(int(cid), f"class_{cid}")
        cls_p, cls_r, cls_ap50, cls_ap = metrics.box.class_result(idx)
        per_class.append(
            {
                "class_id": int(cid),
                "class_name": cname,
                "precision": round(float(cls_p), 4),
                "recall": round(float(cls_r), 4),
                "mAP50": round(float(cls_ap50), 4),
                "mAP50_95": round(float(cls_ap), 4),
            }
        )

    print("\n" + "=" * 68)
    print(f"EVALUATION REPORT — {exp_name} ({split.upper()} SPLIT)")
    print("=" * 68)
    print(
        f"  mAP@0.5      : {map50:.4f}  "
        f"[{'PASS' if pass_map50 else 'BELOW TARGET'} >= {TARGET_MAP50:.2f}]"
    )
    print(
        f"  mAP@0.5:0.95 : {map50_95:.4f}  "
        f"[{'PASS' if pass_map50_95 else 'BELOW TARGET'} >= {TARGET_MAP50_95:.2f}]"
    )
    print(f"  Precision    : {precision:.4f}")
    print(f"  Recall       : {recall:.4f}")

    print("\nPer-Class Metrics:")
    print(f"  {'Class':<12} {'Precision':<12} {'Recall':<12} {'mAP@0.5':<12} {'mAP@0.5:0.95':<12}")
    print("  " + "-" * 60)
    for row in per_class:
        print(
            f"  {row['class_name']:<12} {row['precision']:<12.4f} {row['recall']:<12.4f} "
            f"{row['mAP50']:<12.4f} {row['mAP50_95']:<12.4f}"
        )

    # Copy test-split confusion matrix to assets/
    eval_save_dir = Path(metrics.save_dir).resolve()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for cm_name in ("confusion_matrix_normalized.png", "confusion_matrix.png"):
        src_cm = eval_save_dir / cm_name
        if src_cm.is_file():
            shutil.copy2(src_cm, ASSETS_DIR / f"{exp_name}_{split}_{cm_name}")

    # Benchmark real inference speed on both GPU (if available) and CPU
    fps_results: dict[str, dict[str, float]] = {}
    if run_fps_benchmark:
        _, splits = find_yolo_dataset_info(data_path.parent)
        split_key = split if split in splits else next(iter(splits), "")
        sample_imgs = get_image_files(splits[split_key]["images"]) if split_key else []

        if torch.cuda.is_available():
            fps_results["gpu"] = benchmark_fps(weights, sample_imgs, imgsz=imgsz, device=0, num_runs=30)
        fps_results["cpu"] = benchmark_fps(weights, sample_imgs, imgsz=imgsz, device="cpu", num_runs=15)

        print("\nInference Speed Benchmark:")
        for hw, stats in fps_results.items():
            print(f"  {hw.upper():<4} ({stats['device']}): {stats['fps']:6.2f} FPS ({stats['ms_per_img']:.2f} ms/img)")

    report = {
        "experiment": exp_name,
        "weights": str(weights),
        "split": split,
        "overall": {
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "meets_map50_target": pass_map50,
            "meets_map50_95_target": pass_map50_95,
        },
        "per_class": per_class,
        "fps_benchmark": fps_results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_file = REPORTS_DIR / f"{exp_name}_{split}_eval.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved evaluation report to: {report_file}")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO11 weights on test/val split.")
    parser.add_argument("--weights", default=str(MODELS_DIR / "best.pt"))
    parser.add_argument("--data", default=str(DATA_DIR / "data_clean.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default=None)
    parser.add_argument("--skip-fps", action="store_true", help="Skip GPU/CPU FPS benchmark.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(
        weights_path=args.weights,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        run_name=args.name,
        run_fps_benchmark=not args.skip_fps,
    )
