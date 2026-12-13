# Hard Hat Safety Detector (YOLO11)

Real-time construction-site PPE safety detector built with **Ultralytics YOLO11 (`yolo11n` & `yolo11s`)** and **Gradio** to detect **hard hats (`helmet`)**, **unprotected heads (`head`)**, and **workers (`person`)** across images and video streams.

![Hard Hat Safety Detection Sample](assets/predictions/pred_pexels-kindelmedia-8487763.jpg)

---

## Project Vision

This project is the beginning of a complete safety system for work sites. This first part monitors hard hats, safety clothing and similar protective equipment, so a site can tell at a glance whether people are protected.

## License

Released under the MIT License. See [LICENSE](LICENSE).

## Project Structure

```text
hard-hat-detector/
├── README.md
├── pyproject.toml           # uv project & dependencies
├── requirements.txt         # Colab / pip dependencies
├── .env.example             # API key & weights environment template
├── .gitignore               # Excludes data/, runs/, models/*.pt, .env
├── app/
│   └── demo.py              # Standalone Gradio demo (Image + Video + PPE status)
├── src/
│   ├── config.py            # Paths, Roboflow config, baseline & tuned presets
│   ├── utils.py             # Safe credentials, YOLO YAML builder, safety metrics
│   ├── data_loader.py       # Download & sanity-check Hard Hat Workers dataset
│   ├── train.py             # Reproducible CLI training (yolo11n / yolo11s)
│   ├── evaluate.py          # Test-split metrics, per-class AP, GPU & CPU FPS
│   └── infer.py             # Batch image & video inference with FPS + PPE HUD
├── notebooks/
│   ├── 01_eda.ipynb         # Dataset exploration, class balance & box-size check
│   ├── 02_training.ipynb    # Full Colab runner (baseline -> tuned -> eval -> test)
│   └── 03_launch_demo.ipynb # 2-cell Colab Gradio launcher (no retraining needed)
├── assets/
│   └── test_samples/        # 6 external real-world images + 3 test videos
├── reports/
│   └── results.md           # Full metrics table, FPS benchmark & failure analysis
├── data/                    # (gitignored) Roboflow YOLO dataset
├── models/                  # (gitignored) Trained best.pt checkpoints
└── runs/                    # (gitignored) Ultralytics training artifacts
```

---

## Dataset

- **Source:** [Hard Hat Workers — Roboflow Universe](https://universe.roboflow.com/roboflow-universe-projects/hard-hat-workers) (~7,000 images in YOLO format, split into `train`, `valid`, `test`).
- **Classes (3):** `helmet`, `head`, `person`.
- **Credentials:** Never hardcode your API key. Copy `.env.example` to `.env` locally (or add `ROBOFLOW_API_KEY` to **Google Colab Secrets**):

```bash
cp .env.example .env
# Edit .env and set ROBOFLOW_API_KEY=...
```

---

## Quickstart

### Option A: Run Locally with `uv`

```bash
# Install dependencies into your environment (e.g., ai_core)
uv pip install -r requirements.txt

# 1. Download & validate dataset
python -m src.data_loader

# 2. Train baseline (YOLO11n) & evaluate on test split
python -m src.train --mode baseline --no-default
python -m src.evaluate --weights models/yolo11n_baseline_best.pt --split test --name yolo11n_baseline

# 3. Train tuned model (YOLO11s + augmentations + cos_lr + patience) & evaluate
python -m src.train --mode tuned
python -m src.evaluate --weights models/yolo11s_tuned_best.pt --split test --name yolo11s_tuned

# 4. Run external generalization inference on test images & videos
python -m src.infer --weights models/best.pt --source assets/test_samples --output-dir assets/predictions
```

### Option B: Run Training on Google Colab (T4 GPU)

1. Push this repo to GitHub.
2. Open `notebooks/02_training.ipynb` in Google Colab (select **T4 GPU**).
3. Add **`ROBOFLOW_API_KEY`** in Colab **Secrets**.
4. Update `REPO_URL` in Cell 1 and run all cells.
5. Download `models/best.pt` and `colab_results.zip` from the final cell.

---

## Reusable Gradio Demo (No Retraining Required)

Once you have `models/best.pt`, you can test new images/videos anytime without re-running the training notebook:

1. **Local machine:**
   ```bash
   python app/demo.py --weights models/best.pt
   ```
2. **Google Colab (public shareable Gradio link):**
   Open `notebooks/03_launch_demo.ipynb`, upload your saved `best.pt`, and run its **2 cells** (`--share`).

---

## Results Summary (`test` Split — 1,766 Images, 8,915 Instances)

See [reports/results.md](reports/results.md) for the full per-class breakdown, data-quality analysis, and failure notes.

| Experiment | Model | Config | 3-Class mAP@0.5 | **PPE 2-Class mAP@0.5** *(Target ≥ 0.80)* | **PPE 2-Class mAP@0.5:0.95** *(Target ≥ 0.50)* | GPU FPS (T4) | CPU FPS |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | `yolo11n` (15 ep) | Default | `0.6415` | **`0.9505`** | **`0.6308`** | `82.21` | `9.27` |
| Tuned | `yolo11s` (50 ep) | HSV + Rot + Scale + `cos_lr` + `patience=12` | `0.6473` | **`0.9582`** | **`0.6457`** | `55.04` | `5.25` |

> **Key Finding (`person` class imbalance):** In Roboflow's `hard-hat-workers` v1 dataset, `helmet` (74.1%) and `head` (23.1%) represent **97.2%** of all boxes, while `person` accounts for only **2.8%** (998 boxes) and is inconsistently unlabeled across most images. On the two actual PPE safety classes (`helmet` = **0.9668 mAP@0.5**, `head` = **0.9495 mAP@0.5**), `yolo11s` tuned exceeds both project targets by a wide margin.

### Training Curves & Test Confusion Matrix

![YOLO11s Tuned Training Curves](assets/yolo11s_tuned_results.png)

![YOLO11s Tuned Test Confusion Matrix](assets/yolo11s_tuned_test_confusion_matrix_normalized.png)
