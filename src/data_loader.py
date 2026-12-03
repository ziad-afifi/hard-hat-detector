"""Download and validate the Hard Hat Workers dataset from Roboflow Universe.

Usage:
    python -m src.data_loader
    python -m src.data_loader --version 1 --output-dir data/hard-hat
"""

import argparse
from pathlib import Path
from typing import Any

from roboflow import Roboflow

from src.config import (
    DATA_DIR,
    ROBOFLOW_EXPORT_FORMAT,
    ROBOFLOW_PROJECT,
    ROBOFLOW_VERSION,
    ROBOFLOW_WORKSPACE,
)
from src.utils import (
    find_yolo_dataset_info,
    get_image_files,
    get_roboflow_api_key,
    load_class_names,
    write_clean_data_yaml,
)


def download_dataset(
    workspace: str = ROBOFLOW_WORKSPACE,
    project_name: str = ROBOFLOW_PROJECT,
    version: int = ROBOFLOW_VERSION,
    export_format: str = ROBOFLOW_EXPORT_FORMAT,
    output_dir: str | Path = DATA_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """
    Download the Hard Hat Workers dataset in YOLO format if not already present,
    validate splits/labels, and emit a clean absolute-path data_clean.yaml.
    """
    dest = Path(output_dir).resolve()

    # Reuse existing local download only if valid YOLO splits & data.yaml already exist
    existing_yaml, existing_splits = (
        find_yolo_dataset_info(dest) if dest.is_dir() else (None, {})
    )
    if existing_yaml and existing_splits and not force:
        print(f"Dataset already present at: {dest}")
    else:
        api_key = get_roboflow_api_key(interactive=True)
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(workspace).project(project_name)
        print(f"Downloading {workspace}/{project_name} (v{version}, format={export_format})...")
        # overwrite=True is required so Roboflow does not skip when dest already exists
        dataset = project.version(version).download(
            export_format, location=str(dest), overwrite=True
        )
        print(f"Downloaded to: {dataset.location}")

        # Fallback to 'yolov8' export if 'yolov11' returned an empty folder (identical YOLO format)
        raw_yaml, splits = find_yolo_dataset_info(dest)
        if (not raw_yaml or not splits) and export_format == "yolov11":
            print("Retrying download with 'yolov8' format (identical YOLO txt + data.yaml layout)...")
            dataset = project.version(version).download(
                "yolov8", location=str(dest), overwrite=True
            )
            print(f"Downloaded to: {dataset.location}")

    raw_yaml, splits = find_yolo_dataset_info(dest)
    if not raw_yaml or not splits:
        contents = [p.name for p in dest.iterdir()] if dest.is_dir() else []
        raise RuntimeError(
            f"Could not locate YOLO splits or data.yaml inside {dest}. "
            f"Directory contents: {contents}"
        )

    class_names = load_class_names(raw_yaml)
    clean_yaml = write_clean_data_yaml(splits, class_names, dest / "data_clean.yaml")

    summary = inspect_dataset(splits, class_names)
    return {
        "dataset_dir": dest,
        "raw_yaml": raw_yaml,
        "clean_yaml": clean_yaml,
        "splits": splits,
        "class_names": class_names,
        "summary": summary,
    }


def inspect_dataset(
    splits: dict[str, dict[str, Path]],
    class_names: dict[int, str],
) -> dict[str, Any]:
    """Print and return a sanity-check summary of splits, missing labels, and class balance."""
    print("\n" + "=" * 66)
    print("HARD HAT DATASET SANITY CHECK")
    print("=" * 66)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(
        f"\n{'Split':<10} {'Images':<10} {'Labels':<10} "
        f"{'Missing':<10} {'Empty':<10} {'Total Boxes':<12}"
    )
    print("-" * 66)

    class_box_counts = {cid: 0 for cid in class_names}
    split_stats: dict[str, dict[str, int]] = {}

    for split_name, paths in splits.items():
        img_files = get_image_files(paths["images"])
        lbl_dir = paths["labels"]
        lbl_files = list(lbl_dir.glob("*.txt")) if lbl_dir.is_dir() else []

        missing = 0
        empty = 0
        boxes = 0

        for img_path in img_files:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                missing += 1
                continue

            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]

            if not lines:
                empty += 1
                continue

            for ln in lines:
                parts = ln.split()
                if len(parts) >= 5:
                    cid = int(float(parts[0]))
                    class_box_counts[cid] = class_box_counts.get(cid, 0) + 1
                    boxes += 1

        split_stats[split_name] = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "missing": missing,
            "empty": empty,
            "boxes": boxes,
        }
        print(
            f"{split_name:<10} {len(img_files):<10} {len(lbl_files):<10} "
            f"{missing:<10} {empty:<10} {boxes:<12}"
        )

    print("\nBounding Boxes per Class:")
    total_all = max(1, sum(class_box_counts.values()))
    for cid, count in sorted(class_box_counts.items()):
        cname = class_names.get(cid, f"class_{cid}")
        pct = 100.0 * count / total_all
        print(f"  ID {cid} ({cname:<8}): {count:>6} boxes ({pct:5.1f}%)")

    return {"splits": split_stats, "class_box_counts": class_box_counts}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download & verify Hard Hat Workers dataset.")
    parser.add_argument("--workspace", default=ROBOFLOW_WORKSPACE)
    parser.add_argument("--project", default=ROBOFLOW_PROJECT)
    parser.add_argument("--version", type=int, default=ROBOFLOW_VERSION)
    parser.add_argument("--format", default=ROBOFLOW_EXPORT_FORMAT)
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    parser.add_argument("--force", action="store_true", help="Re-download even if data exists.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    info = download_dataset(
        workspace=args.workspace,
        project_name=args.project,
        version=args.version,
        export_format=args.format,
        output_dir=args.output_dir,
        force=args.force,
    )
    print(f"\nClean data.yaml ready at: {info['clean_yaml']}")
