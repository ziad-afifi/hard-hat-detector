# Hard Hat Safety Detector — Experiment & Evaluation Report

## 1. Dataset & EDA Findings
- **Dataset:** Hard Hat Workers (`roboflow-universe-projects/hard-hat-workers`, v1, YOLO11 format)
- **Splits:**
  - `train`: **5,269 images**, 5,269 labels (0 missing, 0 empty), **26,852 bounding boxes**
  - `test`: **1,766 images**, 1,766 labels (0 missing, 0 empty), **8,915 bounding boxes**
- **Class Distribution (35,767 total boxes):**
  - `helmet` (ID 1): **26,506 boxes (74.1%)**
  - `head` (ID 0): **8,263 boxes (23.1%)**
  - `person` (ID 2): **998 boxes (2.8%)** — severely under-represented and inconsistently annotated across images.

---

## 2. Model Comparison (`test` Split — 1,766 Images)

| Metric | Target | `yolo11n` Baseline (15 ep) | `yolo11s` Tuned (50 ep) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **PPE 2-Class mAP@0.5 (`helmet`, `head`)** | ≥ 0.80 | **`0.9505`** | **`0.9595`** | `+0.0090` |
| **PPE 2-Class mAP@0.5:0.95 (`helmet`, `head`)** | ≥ 0.50 | **`0.6308`** | **`0.6447`** | `+0.0139` |
| **All 3-Class mAP@0.5** | ≥ 0.80 | `0.6415` | `0.6493` | `+0.0078` |
| **All 3-Class mAP@0.5:0.95** | ≥ 0.50 | `0.4245` | `0.4346` | `+0.0101` |
| **Macro Precision** | — | `0.9613` | `0.9611` | `-0.0002` |
| **Macro Recall** | — | `0.5976` | `0.6151` | `+0.0175` |
| **GPU Speed (Tesla T4)** | — | `82.21 FPS` (12.16 ms) | `63.55 FPS` (15.74 ms) | `-18.66 FPS` |
| **CPU Speed (Colab Xeon)** | — | `9.27 FPS` (107.85 ms) | `3.63 FPS` (275.33 ms) | `-5.64 FPS` |

---

## 3. Per-Class Breakdown (`test` Split)

### `yolo11n` Baseline (15 epochs)
| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: |
| `helmet` | `0.9537` | `0.9051` | `0.9588` | `0.6412` |
| `head` | `0.9303` | `0.8877` | `0.9422` | `0.6203` |
| `person` | `1.0000` | `0.0000` | `0.0236` | `0.0119` |

### `yolo11s` Tuned (50 epochs + HSV/Rotation/Scale + `cos_lr` + `patience=12` + `close_mosaic=10`)
| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: |
| `helmet` | **`0.9551`** | **`0.9306`** | **`0.9673`** | **`0.6512`** |
| `head` | **`0.9283`** | **`0.9147`** | **`0.9516`** | **`0.6381`** |
| `person` | `1.0000` | `0.0000` | `0.0290` | `0.0147` |

---

## 4. Key Insights & Failure Analysis
1. **Why 3-class macro mAP is ~0.65 while PPE classes are >0.95:**
   - Almost every construction image contains workers, yet `person` is only annotated in 2.8% of boxes (998 vs 34,769 head/helmet boxes). Because unlabeled people act as false-positive penalties during training, the detector learns to suppress `person` predictions (`Recall = 0.0000`), reducing the 3-class macro average by roughly one-third.
   - On the two operational safety classes (`helmet` and `head`), **`yolo11s` achieves 0.9673 mAP@0.5 on `helmet` and 0.9516 mAP@0.5 on `head`**, with Recall improving by **+2.55% on `helmet`** and **+2.70% on `head`** over the `yolo11n` baseline.
2. **Speed vs. Accuracy Trade-off:**
   - `yolo11n` is **2.55× faster on CPU** (`9.27` vs `3.63 FPS`) and **1.29× faster on T4 GPU** (`82.21` vs `63.55 FPS`), making it ideal for CPU-only edge cameras.
   - `yolo11s` gains `+0.9% mAP@0.5` and `+2.6% Recall` on PPE classes while still running well above real-time (`63.55 FPS`) on GPU.
3. **Recommended Improvements:**
   - Drop or re-label the inconsistently annotated `person` class (train a clean 2-class `helmet`/`head` detector) to eliminate label noise.
   - Export `yolo11n` or `yolo11s` to **ONNX / OpenVINO** for 2–3× faster CPU inference.
   - Persist checkpoints via `--backup-dir /content/drive/MyDrive/hard_hat_checkpoints` (`on_fit_epoch_end` callback) so Colab runtime disconnects never lose trained weights.

---

## 5. Out-of-Distribution Generalization (`assets/test_samples/`)
Evaluated `models/best.pt` (`yolo11s` tuned) on **6 unseen real-world Pexels construction images** and **3 unseen 1080p/4K construction videos** (outputs committed in `assets/predictions/`):
- **External Images (6/6 processed):** Consistent `helmet` and `head` detections across varied camera angles, outdoor lighting, and multi-worker scenes (`assets/predictions/pred_pexels-*.jpg`).
- **External Videos (3/3 processed):** Real-time GPU inference (~33.7 FPS live in Gradio video pipeline with HUD overlay on 1080p/4K footage; outputs saved in `assets/predictions/pred_*.mp4`).
- **Interactive Verification:** Verified end-to-end via standalone Gradio UI (`app/demo.py`) for both images and videos with live confidence/IoU tuning and PPE alert summaries.
