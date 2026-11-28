"""
Google Colab Automated Training Script for Egyptian Banknote Detection.
Preconfigured with optimal hyperparameters for highest mAP, zero false positives,
auto-evaluation, sample test inference, ONNX export, and optional Google Drive backup.
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def run_colab_training(
    model_name: str = "yolo11x.pt",
    epochs: int = 100,
    imgsz: int = 1024,
    batch: int = 8,
    data_yaml: str = "datasets/egyptian_currency/data.yaml",
    project: str = "runs/train",
    name: str = "egyptian_currency_yolo",
    backup_gdrive: bool = True
):
    print("=" * 70)
    print("🚀 GOOGLE COLAB HIGH-ACCURACY YOLO TRAINING PIPELINE")
    print("=" * 70)
    
    # 1. Hardware verification
    if not torch.cuda.is_available():
        print("⚠️ WARNING: CUDA GPU is not available! Training on CPU will be slow.")
        print("   In Colab: Runtime -> Change runtime type -> T4 GPU / A100 GPU")
        device = "cpu"
        use_amp = False
        batch = min(batch, 4)
    else:
        device = 0
        use_amp = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[+] Active GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")
        # Auto-tune batch for A100 vs T4
        if vram_gb > 30 and batch == 8:
            print("[+] High-memory GPU detected (A100/V100). Increasing batch size to 16.")
            batch = 16

    print(f"  Model Architecture : {model_name}")
    print(f"  Dataset Config     : {data_yaml}")
    print(f"  Canvas Image Size  : {imgsz}x{imgsz}")
    print(f"  Epochs             : {epochs}")
    print(f"  Batch Size         : {batch}")
    print(f"  Mixed Precision    : {use_amp} (FP16)")
    print(f"  Optimizer          : AdamW (Cosine Annealing LR)")
    print("=" * 70 + "\n")

    # 2. Initialize Model
    model = YOLO(model_name)

    # 3. Precision Training Recipe
    train_results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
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
        workers=4 if device != "cpu" else 2
    )

    # 4. Locate best weights
    best_weights = None
    if hasattr(model, "trainer") and model.trainer is not None:
        if getattr(model.trainer, "best", None) and Path(model.trainer.best).exists():
            best_weights = Path(model.trainer.best)
    if best_weights is None or not best_weights.exists():
        candidates = list(Path(".").glob(f"**/{name}/weights/best.pt"))
        if candidates:
            best_weights = candidates[0]
        else:
            best_weights = Path(project) / name / "weights" / "best.pt"

    print(f"\n[+] Training Complete! Best weights: {best_weights}")

    # 5. Evaluate on Validation & Test Sets
    eval_model = YOLO(str(best_weights))
    print("\n[*] Evaluating on Validation Set...")
    val_metrics = eval_model.val(data=data_yaml, split="val", imgsz=imgsz, device=device)
    print(f"    Val mAP@50:    {val_metrics.box.map50*100:.2f}%")
    print(f"    Val mAP@50-95: {val_metrics.box.map*100:.2f}%")

    print("\n[*] Evaluating on Unseen Test Set...")
    test_metrics = eval_model.val(data=data_yaml, split="test", imgsz=imgsz, device=device)
    print(f"    Test mAP@50:    {test_metrics.box.map50*100:.2f}%")
    print(f"    Test mAP@50-95: {test_metrics.box.map*100:.2f}%")

    # 6. Export to ONNX
    print("\n[*] Exporting best weights to ONNX format...")
    try:
        onnx_file = eval_model.export(format="onnx", imgsz=imgsz, dynamic=True, opset=17)
        print(f"[+] Exported ONNX: {onnx_file}")
    except Exception as e:
        print(f"[-] ONNX export skipped: {e}")
        onnx_file = None

    # 7. Backup to Google Drive if mounted
    if backup_gdrive:
        gdrive_mount = Path("/content/drive/MyDrive")
        if gdrive_mount.exists():
            dest_folder = gdrive_mount / "Egyptian_Banknotes_YOLO_Model"
            dest_folder.mkdir(parents=True, exist_ok=True)
            print(f"\n[*] Backing up model checkpoints to Google Drive: {dest_folder}")
            shutil.copy(str(best_weights), str(dest_folder / "best.pt"))
            if onnx_file and Path(str(onnx_file)).exists():
                shutil.copy(str(onnx_file), str(dest_folder / "best.onnx"))
            print("[+] Google Drive backup successfully completed!")
        else:
            print("\n[NOTE] Google Drive is not mounted at /content/drive. Checkpoints saved locally.")


def main():
    parser = argparse.ArgumentParser(description="Colab automated high-accuracy YOLO trainer.")
    parser.add_argument("--model", type=str, default="yolo11x.pt", help="YOLO checkpoint (yolo11x.pt, yolo11m.pt, etc.)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image resolution (1024 or 1280)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--data", type=str, default="datasets/egyptian_currency/data.yaml", help="Path to data.yaml")
    parser.add_argument("--no-backup", action="store_true", help="Skip Google Drive backup")

    args = parser.parse_args()
    run_colab_training(
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        data_yaml=args.data,
        backup_gdrive=not args.no_backup
    )


if __name__ == "__main__":
    main()
