'''
pytorch yolo trainer for the automatic fallback for emden
'''

import os
import sys
import shutil
import argparse
from pathlib import Path

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import cv2
import worldconfig as cfg
from percept.yolodetector import YOLOUASDetector

DATASET_ROOT = cfg.DATASETS_DIR / "emden_uas"


def train_and_export_yolo(epochs: int = 90, batch: int = 24, imgsz: int = cfg.YOLO_IMGSZ) -> None:
    """Fine-tunes Ultralytics YOLO26n on CUDA and exports NMS-free ONNX to trainingmodels/."""
    from ultralytics import YOLO

    yaml_path = DATASET_ROOT / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {yaml_path}. Run `python src/phy_ai/bboxgen.py` first."
        )

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 4A: FINE-TUNING YOLO26n ({epochs} epochs, imgsz={imgsz}, batch={batch}) ===")

    model = YOLO("yolo26n.pt")
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        patience=20,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=2,
        project=str(cfg.DATASETS_DIR / "runs"),
        name="yolo26n_uas",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        scale=0.5,
        mosaic=0.75,
        close_mosaic=15,
        fliplr=0.5,
        flipud=0.0,
    )

    best_pt = cfg.DATASETS_DIR / "runs" / "yolo26n_uas" / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights missing: {best_pt}")

    print("\n=== VALIDATING & EXPORTING NMS-FREE ONNX ===")
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=str(yaml_path), imgsz=imgsz, device=0, workers=2)
    print(
        f"Validation | mAP50={metrics.box.map50:.4f} | mAP50-95={metrics.box.map:.4f} "
        f"| P={metrics.box.mp:.4f} | R={metrics.box.mr:.4f}"
    )

    exported = best_model.export(
        format="onnx",
        imgsz=imgsz,
        nms=False,
        simplify=True,
        opset=13,
    )
    exported_path = Path(str(exported))
    dest_path = Path(cfg.YOLO_ONNX_PATH)
    shutil.copy2(exported_path, dest_path)
    print(f"Exported ONNX copied -> {dest_path} ({dest_path.stat().st_size / 1e6:.2f} MB)")

    det = YOLOUASDetector(str(dest_path))
    val_imgs = sorted((DATASET_ROOT / "images" / "val").glob("val_pos_*.jpg"))
    if det.available and val_imgs:
        sample = cv2.imread(str(val_imgs[0]))
        res = []
        for _ in range(5):
            res = det.detect(sample)
        top_conf = res[0].conf if res else 0.0
        print(
            f"ONNXRuntime check OK | latency={det.last_ms:.2f} ms | "
            f"sample detections={len(res)} (top conf={top_conf:.3f})"
        )


def main():
    parser = argparse.ArgumentParser(description="Emden Stage 4A: YOLO26n GPU Trainer & ONNX Exporter")
    parser.add_argument("--epochs", type=int, default=90, help="Training epochs (default: 90)")
    parser.add_argument("--batch", type=int, default=24, help="Batch size (default: 24)")
    parser.add_argument("--imgsz", type=int, default=cfg.YOLO_IMGSZ, help="Input image size (default: 416)")
    args = parser.parse_args()
    train_and_export_yolo(epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
