import argparse
from pathlib import Path

import torch

from core.data.yolo import check_layout


def main():
    p = argparse.ArgumentParser(description="Train RoadFusion YOLO model")

    p.add_argument("--data", type=Path, default=Path("data/processed/rdd/data.yaml"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/train")
    p.add_argument("--base", default="yolo11n.pt")
    p.add_argument("--patience", type=int, default=15)

    a = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the WSL GPU setup.")

    if a.batch < 1 or a.epochs < 1:
        raise ValueError("Batch size and epochs must be positive.")

    check_layout(a.data)

    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
    print("Training configuration:")
    print(f"  Epochs: {a.epochs}")
    print(f"  Image size: {a.imgsz}")
    print(f"  Batch size: {a.batch}")
    print("  AMP: enabled")
    print("  Workers: 0")

    from ultralytics import YOLO

    model = YOLO(a.base)

    model.train(
        data=str(a.data.resolve()),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        seed=a.seed,
        deterministic=True,
        project=str(Path(a.out).resolve()),
        name="rdd",
        workers=0,
        amp=True,
        cache=False,
        patience=a.patience,
        close_mosaic=10,
        plots=True,
        save=True,
        val=True,
        verbose=True,
    )

    best = Path(model.trainer.best)
    print("\nBest checkpoint:", best)

    # Evaluate the best checkpoint, not just the final epoch.
    best_model = YOLO(str(best))
    metrics = best_model.val(
        data=str(a.data.resolve()),
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=0,
        plots=True,
    )

    print("\nFinal validation metrics:")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")

    print("\nTraining and evaluation complete.")


if __name__ == "__main__":
    main()
