# ViTPose Evaluation Pipeline

This repository contains a small pipeline of scripts to evaluate the ViTPose model on a custom image dataset, produce visual results (images with skeleton overlays), and compute standard pose-estimation metrics (PCK, PCKh and COCO-style AP). The pipeline assumes you already have images and CSV-style ground-truth keypoint annotations.

---

## High-level workflow

1. `Convert_csv_to_coco.py` — converts CSV keypoint annotations into COCO-style JSON ground-truth.
2. `run_vitpose_model.py` / `ViTpose_code.py` — runs the ViTPose (large) model on your images and produces predictions. These scripts save:

   * a `results/` folder containing images with predicted skeletons drawn on them, and
   * a predictions JSON file in COCO format for quantitative evaluation.
3. `overlay_gt_skeleton.py` — draws **ground-truth** skeletons on the original images for qualitative comparison.
4. `evaluate_pck_pckh.py` — computes **PCK** and **PCKh** metrics between predicted keypoints and ground-truth.
5. `evaluate_31kp.py` — evaluates **COCO-style AP** (using `pycocotools`) on the predictions JSON and the COCO-style ground-truth JSON.

> Typical usage: convert your CSV -> run model to produce predictions -> run the evaluation scripts.

---

## Requirements

Minimum recommended environment:

* Python 3.8+ (3.9/3.10 recommended)
* PyTorch compatible with your CUDA or CPU environment
* `pycocotools` (for COCO AP evaluation)
* Common Python libraries: `transformer`,`numpy`, `pandas`, `opencv-python`, `matplotlib` (optional), `tqdm` etc.

Example `pip` install (adjust versions as needed):

```bash
pip install numpy pandas opencv-python matplotlib tqdm pycocotools
# plus torch/torchvision according to your system and CUDA
```

If you use `conda`, create an environment and install PyTorch with the correct CUDA support before the other packages.

---

<!-- ## Repository layout (expected)

```
project-root/
├─ images/                  # your dataset images
├─ annotations/             # place to store converted COCO jsons
│  └─ instances_val.json    # example output from Convert_csv_to_coco.py
├─ results/                 # images with predicted skeletons (output)
├─ predictions/             # predicted COCO-format json produced by the model
│  └─ vitpose_predictions.json
├─ Convert_csv_to_coco.py
├─ run_vitpose_model.py
├─ ViTpose_code.py
├─ overlay_gt_skeleton.py
├─ evaluate_pck_pckh.py
├─ evaluate_31kp.py
└─ README.md                # (this file)
```

--- -->

## Script usage (examples)

> The exact CLI options depend on the scripts. Below are *example* command forms that should work with minimal changes — adjust flags/paths to match your copy of the scripts.

### 1) Convert CSV to COCO

Convert CSV keypoints -> COCO JSON. This JSON will be used as ground truth for evaluation.

```bash
python Convert_csv_to_coco.py \
  --csv_dir path/to/csv_files \
  --images_dir path/to/images \
  --output_json annotations/instances_val.json
```

**Outputs**

* `annotations/instances_val.json` — COCO style ground-truth annotations.

### 2) Run ViTPose model (produce predictions and visual results)

There are two model-running scripts in this repo. Use either `run_vitpose_model.py` (which saves a prediction JSON) or `ViTpose_code.py` (which runs the large ViTPose and saves result images). Example combined flow:

```bash
# run model and save per-image visualizations in results/
python ViTpose_code.py \
  --model_size large  \
  --batch

# or: produce a COCO-format predictions JSON (for evaluation)
python run_vitpose_model.py 
```

**Outputs**

* `results/` — images with predicted skeleton(s) overlaid for quick qualitative checks.
* `predictions/vitpose_predictions.json` — COCO-style predictions (keypoints, scores, image ids) for evaluation.

### 3) Overlay GT skeletons (qualitative comparison)

Draw ground-truth skeletons on the original images so you can visually compare GT vs predicted.

```bash
python overlay_gt_skeleton.py \
  --images_dir images/ \
  --gt_json annotations/instances_val.json \
  --output_dir results/gt_overlay/
```

**Outputs**

* `results/gt_overlay/` — original images with ground-truth skeletons drawn on them.

### 4) Evaluate PCK and PCKh

Run the PCK/PCKh script to compute normalized keypoint accuracy metrics.

```bash
python evaluate_pck_pckh.py \
  --gt_json annotations/instances_val.json \
  --pred_json predictions/vitpose_predictions.json
```

**Outputs**

* `evaluations/pck_results.csv` — summary per-keypoint and mean PCK/PCKh results.

### 5) Evaluate COCO-style AP (31-keypoint variant)

Use the script that wraps `pycocotools` to compute AP under COCO-style metrics (e.g. AP @[.5:.95], AP@0.5, etc.).

```bash
python evaluate_31kp.py \
  --gt_json annotations/instances_val.json \
  --pred_json predictions/vitpose_predictions.json
```

**Outputs**

* Printed COCO metric table on terminal.

---

<!-- ## Example full pipeline (one-liner sequence)

```bash
python Convert_csv_to_coco.py --csv_dir csv_labels --images_dir images --output_json annotations/instances_val.json && \
python run_vitpose_model.py --images_dir images --output_json predictions/vitpose_predictions.json && \
python overlay_gt_skeleton.py --images_dir images --gt_json annotations/instances_val.json --output_dir results/gt_overlay && \
python evaluate_pck_pckh.py --gt_json annotations/instances_val.json --pred_json predictions/vitpose_predictions.json --output_csv evaluations/pck_results.csv && \
python evaluate_31kp.py --gt_json annotations/instances_val.json --pred_json predictions/vitpose_predictions.json --output_dir evaluations/coco_ap
```

--- -->

## Notes & troubleshooting

* **Model / dependencies**: Make sure the ViTPose model checkpoint (or the expected weights) are available and the model path inside the model script points to it. If you have CUDA, ensure that the PyTorch + CUDA versions are compatible.
* **COCO JSON format**: The evaluation scripts expect COCO-style keypoint annotation format: `images`, `annotations`, `categories`. `Convert_csv_to_coco.py` should produce a compatible file; inspect the output if you get errors from `pycocotools`.

---

## Output interpretation

* **PCK / PCKh**: Per-keypoint accuracy at a fixed threshold, optionally normalized by head size (PCKh). Look at per-joint breakdowns to diagnose which joints the model struggles with.
* **COCO AP (31kp)**: `AP` (average precision) across OKS thresholds. Report AP, AP50, AP75 and per-area or per-keypoint breakdowns if available.
