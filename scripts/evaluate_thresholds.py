import json
from pathlib import Path

from core.detector import load
from core.data.yolo import check_layout

WEIGHTS = Path(
    "kaggle_training_files/yolo11n_rdd_full640/"
    "roadfusion_kaggle_full/runs/yolo11n_rdd_full640/"
    "weights/best.pt"
)

DATA = Path("data/processed/rdd_full640/data.yaml")

THRESHOLDS = [0.10, 0.184, 0.25, 0.35, 0.50]

def main():
    check_layout(DATA)
    model = load(str(WEIGHTS))

    all_results = []

    for conf in THRESHOLDS:
        name = f"conf_{str(conf).replace('.', '_')}"

        print(f"\n{'=' * 60}")
        print(f"Testing confidence threshold: {conf}")
        print(f"{'=' * 60}")

        metrics = model.val(
            data=str(DATA.resolve()),
            split="val",
            device=0,
            imgsz=640,
            batch=8,
            workers=0,
            conf=conf,
            plots=False,
            project="runs/evaluation_thresholds",
            name=name,
            exist_ok=True,
        )

        result = {
            "confidence": conf,
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "classes": {},
        }

        for i, class_name in model.names.items():
            result["classes"][class_name] = {
                "precision": float(metrics.box.p[i]),
                "recall": float(metrics.box.r[i]),
                "f1": float(metrics.box.f1[i]),
            }

        all_results.append(result)

        print(
            f"Precision: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"mAP50: {result['mAP50']:.4f} | "
            f"mAP50-95: {result['mAP50_95']:.4f}"
        )

    output = Path("runs/evaluation_thresholds")
    output.mkdir(parents=True, exist_ok=True)

    report = output / "threshold_comparison.json"
    report.write_text(json.dumps(all_results, indent=2))

    print(f"\nAll tests completed. Report saved to: {report}")


if __name__ == "__main__":
    main()
