"""Standalone Gradio demo for Hard Hat Safety Detection (Images & Videos).

Works in two modes without ever re-running training:
  1. Local machine:        python app/demo.py --weights models/best.pt
  2. Google Colab share:   python app/demo.py --weights models/best.pt --share
"""

import argparse
import os
import sys
import tempfile
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
from dotenv import load_dotenv
from ultralytics import YOLO

# Ensure project root is importable when running `python app/demo.py` directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, TEST_SAMPLES_DIR
from src.infer import predict_video
from src.utils import get_device, get_image_files, get_video_files, summarize_safety_detections

load_dotenv(PROJECT_ROOT / ".env")


def resolve_weights_path(explicit_weights: str | None = None) -> Path:
    """
    Resolve trained YOLO weights in priority order:
      1. Explicit CLI --weights path
      2. WEIGHTS_PATH environment variable
      3. Local models/best.pt (or tuned/baseline fallback)
    """
    candidates: list[Path] = []
    if explicit_weights:
        candidates.append(Path(explicit_weights))

    env_weights = os.environ.get("WEIGHTS_PATH", "").strip()
    if env_weights:
        candidates.append(Path(env_weights))

    candidates.extend(
        [
            MODELS_DIR / "best.pt",
            MODELS_DIR / "yolo11s_tuned_best.pt",
            MODELS_DIR / "yolo11n_baseline_best.pt",
        ]
    )

    for path in candidates:
        resolved = path if path.is_absolute() else (PROJECT_ROOT / path)
        if resolved.is_file():
            return resolved.resolve()

    raise FileNotFoundError(
        "No trained weights found. Place your trained checkpoint at 'models/best.pt' "
        "or pass --weights <path>."
    )


@lru_cache(maxsize=2)
def get_cached_model(weights_str: str) -> YOLO:
    """Load and cache YOLO model once so repeated tests are instant."""
    return YOLO(weights_str)


def build_demo(weights_path: str | Path) -> gr.Blocks:
    """Create the interactive Gradio Blocks interface for image & video PPE detection."""
    resolved_weights = Path(weights_path).resolve()
    device = get_device()
    model = get_cached_model(str(resolved_weights))

    example_images = [[str(p)] for p in get_image_files(TEST_SAMPLES_DIR)[:6]]
    example_videos = [[str(p)] for p in get_video_files(TEST_SAMPLES_DIR)[:3]]

    def infer_image(
        image_rgb: np.ndarray | None,
        conf: float,
        iou: float,
    ) -> tuple[np.ndarray | None, str, list[list[Any]]]:
        if image_rgb is None:
            return None, "Please upload an image or pick an example below.", []

        # Ultralytics accepts BGR numpy arrays cleanly
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        t0 = time.perf_counter()
        results = model.predict(
            source=image_bgr,
            conf=conf,
            iou=iou,
            imgsz=640,
            device=device,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = results[0]

        plotted_bgr = result.plot()
        plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)

        counts: Counter[str] = Counter()
        rows: list[list[Any]] = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            cls_name = model.names[cls_id]
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            counts[cls_name] += 1
            rows.append([cls_name, round(score, 3), f"[{x1}, {y1}, {x2}, {y2}]"])

        safety = summarize_safety_detections(dict(counts))
        status_md = (
            f"### {safety['status']}\n"
            f"- **Helmets:** {safety['helmets']} | **Unprotected Heads:** {safety['unprotected_heads']} "
            f"| **Persons:** {safety['persons']}\n"
            f"- **Inference Time:** `{latency_ms:.1f} ms` on `{device}`"
        )
        return plotted_rgb, status_md, rows

    def infer_video(
        video_file: str | None,
        conf: float,
        iou: float,
        max_frames: int,
    ) -> tuple[str | None, str]:
        if not video_file:
            return None, "Please upload a video or pick an example below."

        tmp_dir = Path(tempfile.mkdtemp(prefix="hardhat_vid_"))
        frame_cap = None if max_frames <= 0 else int(max_frames)
        stats = predict_video(
            model=model,
            video_path=video_file,
            output_dir=tmp_dir,
            conf=conf,
            iou=iou,
            imgsz=640,
            device=device,
            max_frames=frame_cap,
        )

        summary_md = (
            f"### Video Analysis Complete\n"
            f"- **Average Speed:** `{stats['avg_fps']:.2f} FPS` on `{device}`\n"
            f"- **Frames Processed:** `{stats['frames_processed']}` / `{stats['source_total_frames']}`\n"
            f"- **Frames with Unprotected Heads (PPE Alert):** `{stats['violation_frames']}`"
        )
        return stats["output"], summary_md

    with gr.Blocks(title="Hard Hat Safety Detector (YOLO11)", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Hard Hat Safety Detector (YOLO11)\n"
            "Real-time construction-site PPE compliance detection (**helmet**, **head**, **person**). "
            f"Loaded checkpoint: `{resolved_weights.name}` on `{device}`."
        )

        with gr.Tabs():
            with gr.Tab("Image Detection"):
                with gr.Row():
                    with gr.Column():
                        img_in = gr.Image(type="numpy", label="Upload Construction Site Image")
                        img_conf = gr.Slider(0.05, 0.90, value=0.25, step=0.05, label="Confidence Threshold")
                        img_iou = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="IoU Threshold (NMS)")
                        img_btn = gr.Button("Run Detection", variant="primary")
                    with gr.Column():
                        img_out = gr.Image(type="numpy", label="Predicted Detections")
                        img_status = gr.Markdown("Upload an image and click **Run Detection**.")
                        img_table = gr.Dataframe(
                            headers=["Class", "Confidence", "Bounding Box [x1, y1, x2, y2]"],
                            label="Detected Objects",
                            interactive=False,
                        )

                img_btn.click(
                    fn=infer_image,
                    inputs=[img_in, img_conf, img_iou],
                    outputs=[img_out, img_status, img_table],
                )
                if example_images:
                    gr.Examples(
                        examples=example_images,
                        inputs=[img_in],
                        label="Real-World Construction Site Test Images",
                    )

            with gr.Tab("Video Detection"):
                with gr.Row():
                    with gr.Column():
                        vid_in = gr.Video(label="Upload Construction Site Video")
                        vid_conf = gr.Slider(0.05, 0.90, value=0.25, step=0.05, label="Confidence Threshold")
                        vid_iou = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="IoU Threshold (NMS)")
                        vid_max_frames = gr.Slider(
                            0,
                            1000,
                            value=250,
                            step=50,
                            label="Max Frames to Process (0 = Full Video)",
                        )
                        vid_btn = gr.Button("Run Video Detection", variant="primary")
                    with gr.Column():
                        vid_out = gr.Video(label="Annotated Video Output")
                        vid_status = gr.Markdown("Upload a video and click **Run Video Detection**.")

                vid_btn.click(
                    fn=infer_video,
                    inputs=[vid_in, vid_conf, vid_iou, vid_max_frames],
                    outputs=[vid_out, vid_status],
                )
                if example_videos:
                    gr.Examples(
                        examples=example_videos,
                        inputs=[vid_in],
                        label="Real-World Construction Site Test Videos",
                    )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Hard Hat Safety Detector Gradio app.")
    parser.add_argument("--weights", default=None, help="Path to trained .pt weights file.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    weights = resolve_weights_path(args.weights)
    app = build_demo(weights)
    app.queue().launch(server_name=args.host, server_port=args.port, share=args.share)
