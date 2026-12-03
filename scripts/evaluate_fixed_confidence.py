import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

WEIGHTS = Path(
    "kaggle_training_files/yolo11n_rdd_full640/"
    "roadfusion_kaggle_full/runs/yolo11n_rdd_full640/"
    "weights/best.pt"
)

DATA = Path("data/processed/rdd_full640/data.yaml")
CONF = 0.10
MATCH_IOU = 0.50
NMS_IOU = 0.70
IMGSZ = 640
DEVICE = 0
BATCH = 8

SIZE_BINS = ("small", "medium", "large")


def size_bin(box):
    width = max(0.0, box[2] - box[0])
    height = max(0.0, box[3] - box[1])
    shortest = min(width, height)

    if shortest < 32:
        return "small"
    if shortest <= 96:
        return "medium"
    return "large"


def iou_matrix(pred, gt):
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), dtype=float)

    left_top = np.maximum(pred[:, None, :2], gt[None, :, :2])
    right_bottom = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    intersection_wh = np.maximum(0, right_bottom - left_top)
    intersection = intersection_wh[:, :, 0] * intersection_wh[:, :, 1]

    pred_area = (
        (pred[:, 2] - pred[:, 0]) *
        (pred[:, 3] - pred[:, 1])
    )
    gt_area = (
        (gt[:, 2] - gt[:, 0]) *
        (gt[:, 3] - gt[:, 1])
    )

    union = pred_area[:, None] + gt_area[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def read_labels(label_path, width, height):
    boxes = defaultdict(list)

    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")

    for line in label_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue

        cls = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])

        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height

        boxes[cls].append([x1, y1, x2, y2])

    return {
        cls: np.asarray(values, dtype=float).reshape(-1, 4)
        for cls, values in boxes.items()
    }


def metric_counts(TP, FP, FN):
    tp, fp, fn = TP, FP, FN
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "F1": round(f1, 6),
    }


def main():
    cfg = yaml.safe_load(DATA.read_text())
    root = Path(cfg["path"])
    image_dir = root / cfg["val"]
    label_dir = root / "labels/val"

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)

    print(f"Images: {len(image_paths)}")
    print(f"Confidence: {CONF}")
    print(f"Matching IoU: {MATCH_IOU}")
    print("Loading model...")

    model = YOLO(str(WEIGHTS))
    names = model.names

    totals = {
        cls: {"TP": 0, "FP": 0, "FN": 0}
        for cls in names
    }

    pothole_sizes = {
        size: {"TP": 0, "FP": 0, "FN": 0}
        for size in SIZE_BINS
    }

    print("Running predictions and matching detections...")

    predictions = model.predict(
        source=str(image_dir),
        stream=True,
        conf=CONF,
        iou=NMS_IOU,
        imgsz=IMGSZ,
        device=DEVICE,
        batch=BATCH,
        workers=0,
        verbose=False,
        save=False,
    )

    processed = 0

    for result in predictions:
        image_path = Path(result.path)
        height, width = result.orig_shape

        gt_by_class = read_labels(
            label_dir / f"{image_path.stem}.txt",
            width,
            height,
        )

        pred_by_class = defaultdict(list)

        if result.boxes is not None and len(result.boxes):
            pred_boxes = result.boxes.xyxy.cpu().numpy()
            pred_classes = result.boxes.cls.cpu().numpy().astype(int)
            pred_conf = result.boxes.conf.cpu().numpy()

            for box, cls, confidence in zip(
                pred_boxes, pred_classes, pred_conf
            ):
                pred_by_class[cls].append((box, float(confidence)))

        for cls in names:
            gt = gt_by_class.get(
                cls, np.empty((0, 4), dtype=float)
            )
            pred_items = sorted(
                pred_by_class.get(cls, []),
                key=lambda item: item[1],
                reverse=True,
            )

            pred = (
                np.asarray([item[0] for item in pred_items], dtype=float)
                .reshape(-1, 4)
            )

            overlaps = iou_matrix(pred, gt)
            matched_gt = set()
            matched_pred = set()

            for pi in range(len(pred)):
                if len(gt) == 0:
                    break

                candidates = np.argsort(overlaps[pi])[::-1]
                for gi in candidates:
                    if gi in matched_gt:
                        continue
                    if overlaps[pi, gi] >= MATCH_IOU:
                        matched_gt.add(int(gi))
                        matched_pred.add(pi)
                        totals[cls]["TP"] += 1

                        if cls == 3:
                            pothole_sizes[size_bin(gt[gi])]["TP"] += 1
                        break

            false_positives = len(pred) - len(matched_pred)
            false_negatives = len(gt) - len(matched_gt)

            totals[cls]["FP"] += false_positives
            totals[cls]["FN"] += false_negatives

            if cls == 3:
                for pi in range(len(pred)):
                    if pi not in matched_pred:
                        pothole_sizes[size_bin(pred[pi])]["FP"] += 1

                for gi in range(len(gt)):
                    if gi not in matched_gt:
                        pothole_sizes[size_bin(gt[gi])]["FN"] += 1

        processed += 1
        if processed % 500 == 0:
            print(f"Processed {processed}/{len(image_paths)} images")

    report = {
        "settings": {
            "confidence": CONF,
            "matching_iou": MATCH_IOU,
            "nms_iou": NMS_IOU,
            "imgsz": IMGSZ,
            "images": processed,
            "weights": str(WEIGHTS),
        },
        "classes": {
            names[cls]: metric_counts(**counts)
            for cls, counts in totals.items()
        },
        "pothole_by_size": {
            size: metric_counts(**counts)
            for size, counts in pothole_sizes.items()
        },
    }

    output_dir = Path("runs/fixed_confidence_diagnostics")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "fixed_confidence_report.json"
    output_file.write_text(json.dumps(report, indent=2))

    print("\nFIXED-CONFIDENCE RESULTS")
    print(json.dumps(report, indent=2))
    print(f"\nSaved report: {output_file}")


if __name__ == "__main__":
    main()
