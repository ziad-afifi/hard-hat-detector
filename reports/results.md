# Hard Hat Safety Detector — Experiment & Evaluation Report

## 1. Dataset & EDA Notes
- **Dataset:** Hard Hat Workers (`roboflow-universe-projects/hard-hat-workers`, v1, YOLO format)
- **Classes:** `helmet`, `head`, `person`
- **EDA Findings:** *(Fill in exact split counts, class balance percentages, and small-object % from `notebooks/01_eda.ipynb`.)*

---

## 2. Model Comparison (`test` Split)

| Metric | Target | `yolo11n` Baseline (15 ep) | `yolo11s` Tuned (50 ep) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **mAP@0.5** | ≥ 0.80 | *TBD* | *TBD* | *TBD* |
| **mAP@0.5:0.95** | ≥ 0.50 | *TBD* | *TBD* | *TBD* |
| **Precision** | — | *TBD* | *TBD* | *TBD* |
| **Recall** | — | *TBD* | *TBD* | *TBD* |
| **GPU Speed (FPS)** | — | *TBD* | *TBD* | *TBD* |
| **CPU Speed (FPS)** | — | *TBD* | *TBD* | *TBD* |

---

## 3. Per-Class Breakdown (`yolo11s` Tuned — `test` Split)

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: |
| `helmet` | *TBD* | *TBD* | *TBD* | *TBD* |
| `head` | *TBD* | *TBD* | *TBD* | *TBD* |
| `person` | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 4. Out-of-Distribution Generalization (`assets/test_samples/`)
Evaluated on **6 real-world external images** and **3 external videos** (1080p / 4K construction footage) never seen during training:

- **Image Generalization:** *(Record how well `helmet` and `head` generalized on external Pexels construction photos.)*
- **Video Inference & FPS:** *(Record average FPS and PPE alert detection stability across the 3 videos.)*

---

## 5. Failure Analysis & Next Steps
- **Confusion Matrix Observations:** *(Check `helmet` vs `head` confusion and background false positives.)*
- **Failure Modes Observed:** *(e.g., distant/small workers, heavy occlusion, unusual helmet colors, motion blur in 4K video.)*
- **Potential Improvements:** Higher input resolution (`imgsz=960` for small heads), hard-negative mining, or TensorRT/ONNX export for faster CPU/edge deployment.
