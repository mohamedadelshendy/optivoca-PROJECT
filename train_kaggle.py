"""
Kaggle-Optimized Training Script for Egyptian Banknote Detection.
Tailored for Kaggle Notebook environment:
- Supports Kaggle's dual GPU (GPU T4 x2) via DDP (device=[0, 1]) or single P100.
- Handles /kaggle/input (read-only) and /kaggle/working (writable output).
- High-accuracy training recipe (imgsz=1024, AdamW, Cosine LR, mixup, erasing).
- Validation & test evaluation with confusion matrix.
- Automatic ONNX export to /kaggle/working for 1-click download from Kaggle output tab.
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def setup_kaggle_data_yaml(input_dataset_dir: str, working_dir: str = "/kaggle/working") -> str:
    """
    Ensures data.yaml correctly points to image paths in Kaggle input or working directory.
    """
    os.makedirs(working_dir, exist_ok=True)
    target_yaml = os.path.join(working_dir, "data.yaml")

    # Find the dataset root
    candidate_dirs = [
        input_dataset_dir,
        os.path.join(input_dataset_dir, "datasets", "egyptian_currency"),
        os.path.join(input_dataset_dir, "egyptian_currency"),
        os.path.join(working_dir, "datasets", "egyptian_currency"),
        "datasets/egyptian_currency"
    ]
    
    dataset_root = None
    for cand in candidate_dirs:
        if os.path.exists(os.path.join(cand, "images", "train")):
            dataset_root = os.path.abspath(cand)
            break
            
    if dataset_root is None:
        raise FileNotFoundError(f"Could not locate train images under {candidate_dirs}")

    classes = ['5_EGP', '10_EGP', '20_EGP', '50_EGP', '100_EGP', '200_EGP']
    cfg = {
        "path": dataset_root.replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {i: name for i, name in enumerate(classes)}
    }

    with open(target_yaml, "w") as f:
        yaml.dump(cfg, f, sort_keys=False)

    print(f"[+] Prepared Kaggle data.yaml at: {target_yaml}")
    print(f"    Dataset Root: {dataset_root}")
    return target_yaml


def run_kaggle_training(
    dataset_input_dir: str = "/kaggle/input",
    model_name: str = "yolo11x.pt",
    epochs: int = 100,
    imgsz: int = 1024,
    batch: int = 8,
    working_dir: str = "/kaggle/working"
):
    print("=" * 70)
    print("🚀 KAGGLE GPU HIGH-ACCURACY YOLO TRAINING PIPELINE")
    print("=" * 70)

    # Prevent PyTorch CUDA allocator fragmentation
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 1. Hardware & Multi-GPU detection
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("⚠️ WARNING: No GPU detected! Set Accelerator to 'GPU T4 x2' or 'GPU P100' in Kaggle sidebar.")
        device = "cpu"
        use_amp = False
        batch = min(batch, 2)
    elif num_gpus >= 2:
        print(f"[+] Dual GPU Detected ({num_gpus}x {torch.cuda.get_device_name(0)}). Enabling Multi-GPU training!")
        device = [0, 1]
        use_amp = True
        batch = 8 if imgsz >= 1024 else 16  # 4 per GPU for 1024x1024 (prevents OOM on 15GB T4)
    else:
        print(f"[+] Single GPU Detected: {torch.cuda.get_device_name(0)}")
        device = 0
        use_amp = True
        batch = 4 if imgsz >= 1024 else 8

    # 2. Setup data.yaml
    data_yaml = setup_kaggle_data_yaml(dataset_input_dir, working_dir)

    print(f"  Model Architecture : {model_name}")
    print(f"  Dataset Config     : {data_yaml}")
    print(f"  Canvas Image Size  : {imgsz}x{imgsz}")
    print(f"  Epochs             : {epochs}")
    print(f"  Batch Size         : {batch}")
    print(f"  Device             : {device}")
    print(f"  Mixed Precision    : {use_amp} (FP16)")
    print(f"  Optimizer          : AdamW (Cosine Annealing LR)")
    print("=" * 70 + "\n")

    # 3. Initialize Model
    model = YOLO(model_name)

    # 4. High-Accuracy Training Recipe
    project_dir = os.path.join(working_dir, "runs", "train")
    name = "egyptian_currency_yolo"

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
        project=project_dir,
        name=name,
        plots=True,
        save=True,
        save_period=10,
        val=True,
        workers=4 if num_gpus > 0 else 2
    )

    # 5. Locate Best Weights
    best_weights = None
    if hasattr(model, "trainer") and model.trainer is not None:
        if getattr(model.trainer, "best", None) and Path(model.trainer.best).exists():
            best_weights = Path(model.trainer.best)
    if best_weights is None or not best_weights.exists():
        candidates = list(Path(working_dir).glob(f"**/{name}/weights/best.pt"))
        if candidates:
            best_weights = candidates[0]
        else:
            best_weights = Path(project_dir) / name / "weights" / "best.pt"

    print(f"\n[+] Training Complete! Best weights: {best_weights}")

    # Copy best.pt directly to /kaggle/working/ for instant access in Kaggle Output Tab
    direct_best = Path(working_dir) / "best.pt"
    if best_weights.exists():
        shutil.copy(str(best_weights), str(direct_best))
        print(f"[+] Copied best model directly to: {direct_best}")

    # 6. Evaluate on Validation & Test Sets
    eval_model = YOLO(str(best_weights))
    print("\n[*] Evaluating on Validation Set...")
    val_metrics = eval_model.val(data=data_yaml, split="val", imgsz=imgsz, device=0 if num_gpus > 0 else "cpu")
    print(f"    Val mAP@50:    {val_metrics.box.map50*100:.2f}%")
    print(f"    Val mAP@50-95: {val_metrics.box.map*100:.2f}%")

    print("\n[*] Evaluating on Unseen Test Set...")
    test_metrics = eval_model.val(data=data_yaml, split="test", imgsz=imgsz, device=0 if num_gpus > 0 else "cpu")
    print(f"    Test mAP@50:    {test_metrics.box.map50*100:.2f}%")
    print(f"    Test mAP@50-95: {test_metrics.box.map*100:.2f}%")

    # 7. Export to ONNX format
    print("\n[*] Exporting best weights to ONNX format...")
    try:
        onnx_file = eval_model.export(format="onnx", imgsz=imgsz, dynamic=True, opset=17)
        direct_onnx = Path(working_dir) / "best.onnx"
        if Path(str(onnx_file)).resolve() != direct_onnx.resolve():
            shutil.copy(str(onnx_file), str(direct_onnx))
            print(f"[+] Copied ONNX model directly to: {direct_onnx}")
        else:
            print(f"[+] ONNX model exported directly at: {direct_onnx}")
    except Exception as e:
        print(f"[-] ONNX export skipped: {e}")

    print("\n" + "=" * 70)
    print("🎉 ALL DONE! Check the Kaggle 'Output' tab on the right to download:")
    print("   1. best.pt (Trained PyTorch weights)")
    print("   2. best.onnx (Exported ONNX model)")
    print("   3. runs/train/... (Confusion matrix, PR curves, training graphs)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Kaggle automated high-accuracy YOLO trainer.")
    parser.add_argument("--input-dir", type=str, default="/kaggle/input", help="Directory where dataset or bundle is located")
    parser.add_argument("--model", type=str, default="yolo11x.pt", help="YOLO checkpoint (yolo11x.pt, yolo11m.pt, etc.)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image resolution (1024 or 1280)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (per GPU)")
    parser.add_argument("--working-dir", type=str, default="/kaggle/working", help="Kaggle working directory")

    args = parser.parse_args()
    run_kaggle_training(
        dataset_input_dir=args.input_dir,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        working_dir=args.working_dir
    )


if __name__ == "__main__":
    main()
