"""
YOLO Training, Evaluation, and Export Pipeline for Egyptian Currency Detection.
Uses Ultralytics YOLO (supports YOLO11x, YOLO11m, YOLO11s, YOLOv8x, etc.).
Includes:
- Mixed precision (fp16) & Cosine Annealing LR.
- Auto device selection (CUDA / CPU).
- Validation & Test evaluation (mAP50, mAP50-95).
- Model export to ONNX for production edge/mobile deployment.
- Inference verification with automatic Egyptian Pound denomination sum calculation.
"""

import os
import sys
import glob
import random
import argparse
from pathlib import Path

import torch
import cv2
import numpy as np
from ultralytics import YOLO


DENOM_VALUES = {
    '5_EGP': 5,
    '10_EGP': 10,
    '10_EGP_paper': 10,
    '10_EGP_polymer': 10,
    '20_EGP': 20,
    '20_EGP_paper': 20,
    '20_EGP_polymer': 20,
    '50_EGP': 50,
    '100_EGP': 100,
    '200_EGP': 200
}


def get_optimal_device(requested_device: str = "auto") -> tuple:
    """Detects available hardware and configures device and fp16 settings."""
    if requested_device != "auto":
        device = requested_device
        fp16 = (device != "cpu" and torch.cuda.is_available())
        return device, fp16

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[+] CUDA GPU Detected: {gpu_name} ({gpu_vram:.2f} GB VRAM)")
        return 0, True
    else:
        print("[-] CUDA GPU not detected. Using CPU for execution.")
        print("    Tip: For fast training with large architectures (YOLO11x/YOLOv8x), use an NVIDIA GPU.")
        return "cpu", False


def train_yolo(
    data_yaml: str = "datasets/egyptian_currency/data.yaml",
    model_weights: str = "yolo11m.pt",
    epochs: int = 100,
    imgsz: int = 1024,
    batch: int = 8,
    device: str = "auto",
    project: str = "runs/train",
    name: str = "egyptian_currency_yolo",
    export_onnx: bool = True
):
    """
    Main training and evaluation routine.
    """
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Configuration file not found: {data_yaml}. Run generate_dataset.py first.")

    target_device, use_amp = get_optimal_device(device)
    
    # Adjust batch size for CPU if user kept default 8
    if target_device == "cpu" and batch > 4:
        print("[!] Adjusting batch size to 4 for CPU training efficiency.")
        batch = 4

    print(f"\n{'='*70}")
    print(f"[*] INITIALIZING YOLOV8 / YOLO11 TRAINING PIPELINE")
    print(f"{'='*70}")
    print(f"  Model Architecture : {model_weights}")
    print(f"  Dataset Config     : {data_yaml}")
    print(f"  Canvas Image Size  : {imgsz}x{imgsz}")
    print(f"  Epochs             : {epochs}")
    print(f"  Batch Size         : {batch}")
    print(f"  Hardware Device    : {target_device} (amp/mixed_precision={use_amp})")
    print(f"  Cosine LR Schedule : Enabled (cos_lr=True)")
    print(f"{'='*70}\n")

    # Load pretrained YOLO backbone
    model = YOLO(model_weights)

    # Launch training with precision hyperparameters
    train_results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=target_device,
        amp=use_amp,
        cos_lr=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        patience=25,
        close_mosaic=10,
        fliplr=0.5,
        flipud=0.5,
        degrees=15.0,
        shear=2.5,
        perspective=0.0005,
        mosaic=1.0,
        mixup=0.15,
        erasing=0.2,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        project=project,
        name=name,
        plots=True,
        save=True,
        save_period=10,
        val=True,
        workers=2 if target_device == "cpu" else 8
    )

    # Locate best weights directly from trainer
    best_weights_path = None
    if hasattr(model, "trainer") and model.trainer is not None:
        if getattr(model.trainer, "best", None) and Path(model.trainer.best).exists():
            best_weights_path = Path(model.trainer.best)
        elif getattr(model.trainer, "last", None) and Path(model.trainer.last).exists():
            best_weights_path = Path(model.trainer.last)

    if best_weights_path is None or not best_weights_path.exists():
        candidates = list(Path(".").glob(f"**/{name}/weights/best.pt"))
        if not candidates:
            candidates = list(Path(".").glob(f"**/{name}/weights/last.pt"))
        if candidates:
            best_weights_path = candidates[0]
        else:
            best_weights_path = Path(project) / name / "weights" / "best.pt"

    print(f"\n[+] Training Complete! Best model saved to: {best_weights_path}")

    # Reload best model for official evaluation
    trained_model = YOLO(str(best_weights_path))

    # 1. Validation set evaluation
    print("\n[*] Evaluating Best Weights on Validation Set...")
    val_metrics = trained_model.val(data=data_yaml, split="val", imgsz=imgsz, device=target_device)
    print_metrics_summary(val_metrics, "Validation")

    # 2. Test set evaluation
    print("\n[*] Evaluating Best Weights on Test Set...")
    test_metrics = trained_model.val(data=data_yaml, split="test", imgsz=imgsz, device=target_device)
    print_metrics_summary(test_metrics, "Test")

    # 3. Export to ONNX
    if export_onnx:
        print("\n[*] Exporting best model to ONNX for mobile/production deployment...")
        try:
            onnx_path = trained_model.export(format="onnx", imgsz=imgsz, dynamic=True, opset=17)
            print(f"[+] ONNX model exported: {onnx_path}")
        except Exception as e:
            print(f"[-] ONNX export skipped: {e}")

    # 4. Run sample inference demo on test split
    run_sample_inference(trained_model, data_yaml, imgsz=imgsz, target_dir=Path(project) / name / "test_predictions")

    return trained_model, best_weights_path


def print_metrics_summary(metrics, split_name: str = "Validation"):
    """Prints a clean tabular summary of detection metrics."""
    try:
        mp = metrics.box.mp        # Mean Precision
        mr = metrics.box.mr        # Mean Recall
        map50 = metrics.box.map50  # mAP@0.50
        map = metrics.box.map      # mAP@0.50:0.95
        
        print(f"\n{'-'*50}")
        print(f"  {split_name.upper()} SET METRICS SUMMARY")
        print(f"{'-'*50}")
        print(f"  Precision (P)       : {mp:.4f} ({mp*100:.1f}%)")
        print(f"  Recall (R)          : {mr:.4f} ({mr*100:.1f}%)")
        print(f"  mAP @ 0.50          : {map50:.4f} ({map50*100:.1f}%)")
        print(f"  mAP @ 0.50:0.95     : {map:.4f} ({map*100:.1f}%)")
        print(f"{'-'*50}\n")
    except Exception as e:
        print(f"[*] Could not format metrics summary: {e}")


def run_sample_inference(model: YOLO, data_yaml: str, imgsz: int = 1024, target_dir: Path = None):
    """
    Runs model inference on random test samples and calculates the total Egyptian money counted.
    """
    if target_dir is None:
        target_dir = Path("runs/detect/sample_eval")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Find test images
    dataset_root = Path(data_yaml).parent
    test_img_dir = dataset_root / "images" / "test"
    test_images = list(test_img_dir.glob("*.jpg")) + list(test_img_dir.glob("*.png"))

    if not test_images:
        print("[-] No test images found for inference demo.")
        return

    sample_imgs = random.sample(test_images, min(3, len(test_images)))
    print(f"\n[*] Running inference demo on {len(sample_imgs)} test images...")

    for img_path in sample_imgs:
        results = model.predict(str(img_path), imgsz=imgsz, conf=0.35, verbose=False)
        for res in results:
            orig_img = res.orig_img.copy()
            total_money = 0
            detected_notes = []

            for box in res.boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])
                denom_val = DENOM_VALUES.get(cls_name, 0)
                total_money += denom_val
                detected_notes.append(f"{cls_name} ({conf*100:.0f}%)")

                # Bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(orig_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                label_txt = f"{cls_name} {conf:.2f}"
                cv2.putText(orig_img, label_txt, (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Overlay total currency sum badge
            badge_text = f"Total Detected: {total_money} EGP"
            cv2.rectangle(orig_img, (15, 15), (420, 65), (0, 0, 0), -1)
            cv2.putText(orig_img, badge_text, (25, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            out_file = target_dir / f"pred_{img_path.name}"
            cv2.imwrite(str(out_file), orig_img)
            print(f"    Image: {img_path.name} -> Banknotes: {detected_notes} | Sum: {total_money} EGP")
            print(f"    Saved inference visualization: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO on synthetic Egyptian Banknotes dataset.")
    parser.add_argument("--data", type=str, default="datasets/egyptian_currency/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo11m.pt", help="YOLO model checkpoint (yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11x.pt, yolov8x.pt)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=1024, help="Canvas image resolution (1024 or 1280)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (e.g. 8 for GPU, 4 for CPU)")
    parser.add_argument("--device", type=str, default="auto", help="Hardware device ('auto', '0', 'cpu')")
    parser.add_argument("--project", type=str, default="runs/train", help="Training project folder")
    parser.add_argument("--name", type=str, default="egyptian_currency_yolo", help="Run experiment name")
    parser.add_argument("--no-onnx", action="store_true", help="Skip ONNX model export")

    args = parser.parse_args()
    train_yolo(
        data_yaml=args.data,
        model_weights=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        export_onnx=not args.no_onnx
    )


if __name__ == "__main__":
    main()
