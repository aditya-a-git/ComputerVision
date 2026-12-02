import json
from pathlib import Path

import yaml
from core.detector import load

WEIGHTS = Path(
    "kaggle_training_files/yolo11n_rdd_full640/"
    "roadfusion_kaggle_full/runs/yolo11n_rdd_full640/"
    "weights/best.pt"
)

COUNTRY_DIR = Path("data/processed/rdd_full640/country_validation")
OUTPUT_DIR = Path("runs/country_evaluation")

DEVICE = 0
IMGSZ = 640
BATCH = 8

def main():
    country_files = sorted(COUNTRY_DIR.glob("*.yaml"))

    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)

    if not country_files:
        raise FileNotFoundError(
            f"No country YAML files found in {COUNTRY_DIR}"
        )

    print(f"Loading baseline model: {WEIGHTS}")
    model = load(str(WEIGHTS))

    results = {}

    for yaml_file in country_files:
        country = yaml_file.stem

        print("\n" + "=" * 65)
        print(f"Evaluating: {country}")
        print("=" * 65)

        cfg = yaml.safe_load(yaml_file.read_text())
        val_file = Path(cfg["val"])

        if not val_file.exists():
            raise FileNotFoundError(val_file)

        image_count = len([
            line for line in val_file.read_text().splitlines()
            if line.strip()
        ])

        metrics = model.val(
            data=str(yaml_file.resolve()),
            split="val",
            device=DEVICE,
            imgsz=IMGSZ,
            batch=BATCH,
            workers=0,
            plots=False,
            project=str(OUTPUT_DIR.resolve()),
            name=country,
            exist_ok=True,
        )

        country_result = {
            "images": image_count,
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "classes": metrics.summary(),
        }

        results[country] = country_result

        print(
            f"Images: {image_count} | "
            f"mAP50: {country_result['mAP50']:.4f} | "
            f"mAP50-95: {country_result['mAP50_95']:.4f}"
        )

        print("\nPer-class results:")
        for row in country_result["classes"]:
            print(row)

        country_output = OUTPUT_DIR / country
        country_output.mkdir(parents=True, exist_ok=True)

        (country_output / "evaluation.json").write_text(
            json.dumps(country_result, indent=2, default=str)
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "weights": str(WEIGHTS),
        "imgsz": IMGSZ,
        "device": DEVICE,
        "countries": results,
    }

    report_file = OUTPUT_DIR / "country_comparison.json"
    report_file.write_text(json.dumps(report, indent=2, default=str))

    print("\n" + "=" * 65)
    print("COUNTRY COMPARISON")
    print("=" * 65)

    print(
        f"{'Country':<20} {'Images':>8} "
        f"{'mAP50':>10} {'mAP50-95':>10}"
    )

    for country, result in results.items():
        print(
            f"{country:<20} {result['images']:>8} "
            f"{result['mAP50']:>10.4f} "
            f"{result['mAP50_95']:>10.4f}"
        )

    print(f"\nSaved combined report: {report_file}")


if __name__ == "__main__":
    main()
