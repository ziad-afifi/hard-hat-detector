"""Run hard-hat safety inference on images, directories, or videos with FPS & PPE overlays.

Examples:
    python -m src.infer --weights models/best.pt --source assets/test_samples
    python -m src.infer --weights models/best.pt --source assets/test_samples/13569683-hd_1920_1080_60fps.mp4
"""

import argparse
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from src.config import ASSETS_DIR, IMAGE_EXTENSIONS, MODELS_DIR, TEST_SAMPLES_DIR, VIDEO_EXTENSIONS
from src.utils import get_device, summarize_safety_detections


def predict_image(
    model: YOLO,
    image_path: str | Path,
    output_dir: str | Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: int | str = "cpu",
) -> dict[str, Any]:
    """Run YOLO inference on a single image, save annotated result, and return PPE stats."""
    img_path = Path(image_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results = model.predict(
        source=str(img_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = results[0]

    counts: Counter[str] = Counter()
    for box in result.boxes:
        cls_name = model.names[int(box.cls[0].item())]
        counts[cls_name] += 1

    safety = summarize_safety_detections(dict(counts))
    annotated_bgr = result.plot()

    out_path = out_dir / f"pred_{img_path.name}"
    cv2.imwrite(str(out_path), annotated_bgr)

    return {
        "source": str(img_path),
        "output": str(out_path),
        "latency_ms": round(elapsed_ms, 2),
        "counts": dict(counts),
        "safety": safety,
    }


def predict_video(
    model: YOLO,
    video_path: str | Path,
    output_dir: str | Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: int | str = "cpu",
    max_frames: int | None = None,
) -> dict[str, Any]:
    """
    Run frame-by-frame YOLO inference on a video, draw live FPS & PPE status banner,
    and save the annotated MP4.
    """
    vid_path = Path(video_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = out_dir / f"pred_{vid_path.stem}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, src_fps, (width, height))

    frame_idx = 0
    total_infer_time = 0.0
    violation_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            t0 = time.perf_counter()
            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )
            dt = time.perf_counter() - t0
            total_infer_time += dt
            inst_fps = 1.0 / max(dt, 1e-6)

            result = results[0]
            counts: Counter[str] = Counter()
            for box in result.boxes:
                counts[model.names[int(box.cls[0].item())]] += 1

            safety = summarize_safety_detections(dict(counts))
            if safety["unprotected_heads"] > 0:
                violation_frames += 1

            annotated = result.plot()

            # Draw compact HUD banner with real-time FPS & PPE status
            banner_color = (46, 160, 67) if safety["unprotected_heads"] == 0 else (40, 40, 210)
            cv2.rectangle(annotated, (12, 12), (min(width - 12, 760), 64), banner_color, -1)
            hud_text = (
                f"FPS: {inst_fps:5.1f} | Helmets: {safety['helmets']} | "
                f"No-Helmet: {safety['unprotected_heads']}"
            )
            cv2.putText(
                annotated,
                hud_text,
                (24, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    avg_fps = frame_idx / max(total_infer_time, 1e-6)
    return {
        "source": str(vid_path),
        "output": str(out_path),
        "frames_processed": frame_idx,
        "source_total_frames": total_frames,
        "avg_fps": round(avg_fps, 2),
        "violation_frames": violation_frames,
    }


def run_inference(
    weights_path: str | Path,
    source: str | Path,
    output_dir: str | Path = ASSETS_DIR / "predictions",
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    prefer_cpu: bool = False,
    max_video_frames: int | None = None,
) -> list[dict[str, Any]]:
    """Dispatch inference for a single image, single video, or a directory of mixed media."""
    weights = Path(weights_path).resolve()
    src = Path(source).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")

    device = get_device(prefer_cpu=prefer_cpu)
    model = YOLO(str(weights))
    files = sorted(src.iterdir()) if src.is_dir() else [src]

    outputs: list[dict[str, Any]] = []
    for fpath in files:
        if not fpath.is_file():
            continue
        suffix = fpath.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            res = predict_image(model, fpath, output_dir, conf=conf, iou=iou, imgsz=imgsz, device=device)
            print(f"[IMAGE] {fpath.name:<45} | {res['latency_ms']:6.1f} ms | {res['safety']['status']}")
            outputs.append(res)
        elif suffix in VIDEO_EXTENSIONS:
            res = predict_video(
                model,
                fpath,
                output_dir,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=device,
                max_frames=max_video_frames,
            )
            print(
                f"[VIDEO] {fpath.name:<45} | {res['avg_fps']:6.2f} FPS | "
                f"{res['frames_processed']} frames | violations in {res['violation_frames']} frames"
            )
            outputs.append(res)

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 inference on images or videos.")
    parser.add_argument("--weights", default=str(MODELS_DIR / "best.pt"))
    parser.add_argument("--source", default=str(TEST_SAMPLES_DIR))
    parser.add_argument("--output-dir", default=str(ASSETS_DIR / "predictions"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    parser.add_argument("--max-video-frames", type=int, default=None, help="Optional cap for quick video tests.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        weights_path=args.weights,
        source=args.source,
        output_dir=args.output_dir,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        prefer_cpu=args.cpu,
        max_video_frames=args.max_video_frames,
    )
