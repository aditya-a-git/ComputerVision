# RoadFusion AI — YOLO11n RDD2022 Baseline

## 1. Purpose

This package contains the trained YOLO11n baseline from the full RDD2022
dataset. It is intended as the starting point for subsequent RoadFusion
experiments, including YOLO11s and higher-resolution training.

## 2. Original experiment

| Setting | Value |
|---|---|
| Model | YOLO11n |
| Initial weights | yolo11n.pt (pretrained) |
| Dataset | RDD2022 full |
| Training images | 30,707 |
| Validation images | 7,676 |
| Image size | 640 |
| Batch size | 16 |
| Requested epochs | 100 |
| Completed/best epoch | 100 |
| Early stopping patience | 20 |
| Optimizer | auto |
| AMP | Enabled |
| Seed | 42 |
| Deterministic | True |
| Close mosaic | 10 |
| GPU | NVIDIA Tesla T4 |
| Training duration | 8.951 hours (final Kaggle console log) |

The original Ultralytics arguments are preserved in
`config/args.yaml`. The original Kaggle dataset configuration is preserved
in `config/data_kaggle_original.yaml`.

## 3. Baseline validation results

Best epoch according to the Ultralytics fitness calculation:

| Metric | Result |
|---|---:|
| Precision | 0.62757 |
| Recall | 0.55258 |
| mAP@50 | 0.58813 |
| mAP@50-95 | 0.32205 |
| Fitness | 0.34866 |

These are the epoch-100 validation results from the original run.

## 4. Dataset

Original Kaggle dataset:
`abhiks1819/roadfusion-rdd2022-full-640`

The dataset must be accessible to the person running training. Extract or
mount it so that the dataset root contains:

- `images/train`
- `images/val`
- `labels/train`
- `labels/val`

Edit `config/data.yaml` and replace its placeholder `path` with the
absolute path to that dataset root.

Class mapping:

| ID | Class |
|---:|---|
| 0 | alligator crack |
| 1 | longitudinal crack |
| 2 | other corruption |
| 3 | pothole |
| 4 | transverse crack |

## 5. Package contents

- `weights/best.pt`: best-performing checkpoint; recommended starting point
  for new fine-tuning experiments.
- `weights/last.pt`: final-epoch checkpoint from the original run; retained
  for reference. The optimizer state was stripped, so it cannot resume the
  original training run.
- `config/args.yaml`: original Ultralytics training arguments.
- `config/data_kaggle_original.yaml`: original Kaggle dataset YAML.
- `config/data.yaml`: portable dataset YAML template; update its path.
- `experiment_metadata.json`: experiment metadata.
- `results/results.csv`: epoch-by-epoch training and validation metrics.
- `results/results.png`: training curves.
- `results/Box*.png`: precision, recall, F1 and PR curves.
- `results/confusion_matrix*.png`: confusion matrices.
- `diagnostics/`: country and fixed-confidence evaluation scripts and reports.

## 6. Fine-tuning from the best checkpoint

This is the recommended approach for starting a new experiment from the
trained baseline. It initializes a new training run using the learned
weights in `best.pt`.

From the repository root, after installing the project's requirements and
updating `config/data.yaml`:

```bash
yolo detect train \
  model=handoff/yolo11n_rdd_full640/weights/best.pt \
  data=handoff/yolo11n_rdd_full640/config/data.yaml \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  device=0 \
  workers=2 \
  patience=20 \
  seed=42 \
  deterministic=True \
  amp=True \
  project=runs/fine_tuning \
  name=yolo11n_from_baseline
```
## 7. Checkpoint and resumption notes

The original Kaggle training completed 100 epochs. Both `best.pt` and
`last.pt` were saved with optimizer state stripped. They are inference and
fine-tuning starting checkpoints, not resumable training-state checkpoints.

Do not use `resume=True` with these files to continue the original run.
For a new experiment, initialize from `weights/best.pt` using the
fine-tuning command in Section 6.

The metadata file records 8.874 hours, while the final Kaggle console log
reported 8.951 hours. The console duration is reported in the experiment
table above.

## 8. Evaluation notes

The country evaluation report contains per-country validation results. Country-level aggregate mAP can be affected by classes absent from a country's validation subset; compare per-class results with care.

The fixed-confidence report uses confidence 0.10, IoU matching threshold 0.50 and NMS IoU 0.70. Its precision and recall values are from the custom matching procedure documented in the evaluation script. They should not be confused with Ultralytics' standard best-F1 precision and recall values reported above.

## 9. Reproducibility

Keep the original configuration and results unchanged. For every new experiment, record:

- Model architecture and starting checkpoint
- Dataset version and train/validation counts
- Image size and batch size
- Epochs, optimizer and learning-rate settings
- Random seed and deterministic setting
- GPU and software versions
- Best validation metrics and checkpoint location

This baseline is the reference point for subsequent RoadFusion experiments.
