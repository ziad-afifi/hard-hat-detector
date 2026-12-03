# Hard Hat Safety Detector (YOLO11)

Real-time construction-site PPE safety detector built with **Ultralytics YOLO11 (`yolo11n` & `yolo11s`)** and **Gradio** to detect **hard hats (`helmet`)**, **unprotected heads (`head`)**, and **workers (`person`)** across images and video streams.

> **Demo Preview:** *(Add a screenshot of the Gradio app or `assets/predictions/pred_*.jpg` after running on Colab.)*

---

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

## Results Summary (`test` Split)

*(Updated after running `notebooks/02_training.ipynb` on Colab — see [reports/results.md](reports/results.md) for full per-class breakdown and failure analysis.)*

| Experiment | Model | Augmentations / LR | mAP@0.5 *(Target ≥ 0.80)* | mAP@0.5:0.95 *(Target ≥ 0.50)* | Precision | Recall | GPU FPS | CPU FPS |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | `yolo11n` (15 ep) | Default | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Tuned | `yolo11s` (50 ep) | HSV + Rot + Scale + `cos_lr` + `patience=12` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
