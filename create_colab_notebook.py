"""
Script to generate the production-ready Google Colab Jupyter Notebook.
"""

import json
import os


def generate_notebook(filename: str = "Egyptian_Banknotes_YOLO_Colab.ipynb"):
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 🇪🇬 Egyptian Banknote Detection & Classification (YOLO11 / YOLOv8)\n",
                "### Complete Deep Learning Pipeline: Synthetic Generation, GPU Training, Evaluation & Cash Counter\n",
                "\n",
                "This notebook trains a state-of-the-art **Ultralytics YOLO** model (`YOLO11x` / `YOLO11m`) to detect and classify circulating Egyptian banknotes (5, 10, 20, 50, 100, 200 EGP - paper & polymer).\n",
                "\n",
                "> 💡 **GPU Acceleration**: Ensure your Colab runtime is set to **GPU** (`Runtime` -> `Change runtime type` -> `T4 GPU` or `A100 GPU`)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 1. Verify GPU Hardware\n",
                "!nvidia-smi\n",
                "\n",
                "import torch\n",
                "print('CUDA Available:', torch.cuda.is_available())\n",
                "if torch.cuda.is_available():\n",
                "    print('GPU Device:', torch.cuda.get_device_name(0))\n",
                "    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB')\n",
                "else:\n",
                "    print('⚠️ WARNING: No GPU detected. Go to Runtime -> Change runtime type -> T4 GPU.')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 2. Install Required Packages\n",
                "!pip install -q ultralytics albumentations opencv-python pyyaml tqdm requests matplotlib"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Dataset Setup\n",
                "Choose one of the two options below:\n",
                "- **Option A (Recommended & Fastest ~14MB)**: Upload `egyptian_banknotes_bundle.zip` (contains scripts + 16 PNG assets). Colab's fast CPU will generate 2000 high-res synthetic images in under 3 minutes!\n",
                "- **Option B**: Upload pre-generated `egyptian_currency_dataset.zip` (~1.2 GB) or mount Google Drive."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 3. Extract Bundle or Dataset\n",
                "import os\n",
                "import zipfile\n",
                "\n",
                "# Check if bundle was uploaded\n",
                "if os.path.exists('egyptian_banknotes_bundle.zip'):\n",
                "    print('[*] Extracting lightweight bundle...')\n",
                "    with zipfile.ZipFile('egyptian_banknotes_bundle.zip', 'r') as zf:\n",
                "        zf.extractall('.')\n",
                "    print('[+] Extracted bundle successfully.')\n",
                "\n",
                "elif os.path.exists('egyptian_currency_dataset.zip'):\n",
                "    print('[*] Extracting pre-generated dataset...')\n",
                "    with zipfile.ZipFile('egyptian_currency_dataset.zip', 'r') as zf:\n",
                "        zf.extractall('.')\n",
                "    print('[+] Extracted pre-generated dataset.')\n",
                "else:\n",
                "    print('Please upload either egyptian_banknotes_bundle.zip or egyptian_currency_dataset.zip using Colab file browser.')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 4. Synthesize 2000+ Images on Colab (Only if using lightweight bundle)\n",
                "import os\n",
                "\n",
                "dataset_exists = os.path.exists('datasets/egyptian_currency/images/train') and len(os.listdir('datasets/egyptian_currency/images/train')) >= 100\n",
                "\n",
                "if not dataset_exists:\n",
                "    print('[*] Generating 2000 synthetic images (1400 train, 400 val, 200 test)...')\n",
                "    # 1. Download 100 diverse backgrounds\n",
                "    !python download_backgrounds.py --count 100 --width 1024 --height 1024\n",
                "    # 2. Generate 2000 synthetic canvases\n",
                "    !python generate_dataset.py --num-images 2000 --imgsz 1024 --workers 4\n",
                "else:\n",
                "    print('[+] Dataset already generated and ready to train!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 5. Verify data.yaml Configuration\n",
                "import yaml\n",
                "\n",
                "yaml_path = 'datasets/egyptian_currency/data.yaml'\n",
                "with open(yaml_path, 'r') as f:\n",
                "    cfg = yaml.safe_load(f)\n",
                "\n",
                "# Normalize path for Colab environment\n",
                "cfg['path'] = os.path.abspath('datasets/egyptian_currency')\n",
                "with open(yaml_path, 'w') as f:\n",
                "    yaml.dump(cfg, f, sort_keys=False)\n",
                "\n",
                "print('=== YOLO data.yaml ===')\n",
                "with open(yaml_path) as f:\n",
                "    print(f.read())"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 6. Train High-Accuracy YOLO Model (YOLO11x / YOLO11m)\n",
                "from ultralytics import YOLO\n",
                "\n",
                "# Choose backbone:\n",
                "# 'yolo11x.pt' -> Maximum accuracy (56.9M params, highest mAP)\n",
                "# 'yolo11m.pt' -> Balanced speed and high mAP (20M params)\n",
                "MODEL_NAME = 'yolo11x.pt'\n",
                "IMG_SIZE = 1024\n",
                "EPOCHS = 100\n",
                "BATCH_SIZE = 8  # Use 8 for T4 GPU (16GB VRAM); 16 for A100 GPU\n",
                "\n",
                "print(f'[*] Initializing {MODEL_NAME} with resolution {IMG_SIZE}x{IMG_SIZE}...')\n",
                "model = YOLO(MODEL_NAME)\n",
                "\n",
                "# High-accuracy training recipe\n",
                "results = model.train(\n",
                "    data='datasets/egyptian_currency/data.yaml',\n",
                "    epochs=EPOCHS,\n",
                "    imgsz=IMG_SIZE,\n",
                "    batch=BATCH_SIZE,\n",
                "    device=0,\n",
                "    amp=True,                  # FP16 mixed precision\n",
                "    cos_lr=True,               # Cosine annealing LR schedule\n",
                "    optimizer='AdamW',\n",
                "    lr0=0.001,\n",
                "    lrf=0.01,\n",
                "    weight_decay=0.0005,\n",
                "    warmup_epochs=3.0,\n",
                "    patience=25,               # Early stopping\n",
                "    close_mosaic=10,           # Refines crisp bounding boxes in final 10 epochs\n",
                "    fliplr=0.5,                # Left-right flips\n",
                "    flipud=0.5,                # Upside-down bills in cash register / hands\n",
                "    degrees=15.0,              # Rotation jitter\n",
                "    shear=2.5,\n",
                "    perspective=0.0005,\n",
                "    mosaic=1.0,\n",
                "    mixup=0.15,\n",
                "    erasing=0.2,               # Simulates fingers occluding bills\n",
                "    hsv_h=0.015, hsv_s=0.4, hsv_v=0.4,\n",
                "    project='runs/train',\n",
                "    name='egyptian_currency_yolo',\n",
                "    plots=True,\n",
                "    save=True,\n",
                "    save_period=10,\n",
                "    val=True,\n",
                "    workers=4\n",
                ")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 7. Evaluate on Validation & Test Sets\n",
                "from pathlib import Path\n",
                "from ultralytics import YOLO\n",
                "\n",
                "best_weights = 'runs/train/egyptian_currency_yolo/weights/best.pt'\n",
                "if not Path(best_weights).exists():\n",
                "    # Auto-find if saved under runs/detect\n",
                "    candidates = list(Path('.').glob('**/weights/best.pt'))\n",
                "    best_weights = str(candidates[0]) if candidates else best_weights\n",
                "\n",
                "print(f'[+] Loading Best Checkpoint: {best_weights}')\n",
                "eval_model = YOLO(best_weights)\n",
                "\n",
                "# Official Validation Set metrics\n",
                "print('\\n' + '='*50)\n",
                "print('VALIDATION METRICS:')\n",
                "val_res = eval_model.val(data='datasets/egyptian_currency/data.yaml', split='val', imgsz=1024)\n",
                "print(f'mAP@50:    {val_res.box.map50*100:.2f}%')\n",
                "print(f'mAP@50-95: {val_res.box.map*100:.2f}%')\n",
                "\n",
                "# Official Test Set metrics\n",
                "print('\\n' + '='*50)\n",
                "print('TEST METRICS (Unseen Test Split):')\n",
                "test_res = eval_model.val(data='datasets/egyptian_currency/data.yaml', split='test', imgsz=1024)\n",
                "print(f'mAP@50:    {test_res.box.map50*100:.2f}%')\n",
                "print(f'mAP@50-95: {test_res.box.map*100:.2f}%')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 8. Display Training Curves & Confusion Matrix\n",
                "import glob\n",
                "from IPython.display import Image, display\n",
                "\n",
                "plot_patterns = [\n",
                "    'runs/**/confusion_matrix.png',\n",
                "    'runs/**/results.png',\n",
                "    'runs/**/PR_curve.png',\n",
                "    'runs/**/F1_curve.png'\n",
                "]\n",
                "\n",
                "for pat in plot_patterns:\n",
                "    matches = glob.glob(pat, recursive=True)\n",
                "    if matches:\n",
                "        print(f'\\n[DISPLAYING] {matches[0]}')\n",
                "        display(Image(filename=matches[0], width=800))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 9. Run Inference Demo & Cash Counter HUD\n",
                "!python infer.py --weights {best_weights} --source datasets/egyptian_currency/images/test --conf 0.45 --imgsz 1024\n",
                "\n",
                "# Display 3 visual prediction samples with Cash Counter HUD\n",
                "import glob\n",
                "from IPython.display import Image, display\n",
                "\n",
                "pred_images = sorted(glob.glob('runs/detect/predict/*.jpg'))[:3]\n",
                "for img_p in pred_images:\n",
                "    display(Image(filename=img_p, width=700))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# @title 10. Export to ONNX & Backup to Google Drive\n",
                "from ultralytics import YOLO\n",
                "import shutil\n",
                "import os\n",
                "\n",
                "print('[*] Exporting model to ONNX for mobile and edge deployment...')\n",
                "model = YOLO(best_weights)\n",
                "onnx_file = model.export(format='onnx', imgsz=1024, dynamic=True, opset=17)\n",
                "print(f'[+] ONNX exported: {onnx_file}')\n",
                "\n",
                "# Optional Google Drive backup\n",
                "try:\n",
                "    from google.colab import drive\n",
                "    drive.mount('/content/drive')\n",
                "    backup_dir = '/content/drive/MyDrive/Egyptian_Banknotes_YOLO_Model'\n",
                "    os.makedirs(backup_dir, exist_ok=True)\n",
                "    shutil.copy(best_weights, os.path.join(backup_dir, 'best.pt'))\n",
                "    if os.path.exists(str(onnx_file)):\n",
                "        shutil.copy(str(onnx_file), os.path.join(backup_dir, 'best.onnx'))\n",
                "    print(f'[+] Model checkpoints successfully backed up to Google Drive: {backup_dir}')\n",
                "except Exception as e:\n",
                "    print(f'Google Drive backup skipped or not mounted: {e}')"
            ]
        }
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "Egyptian_Banknotes_YOLO_Colab.ipynb",
                "provenance": []
            },
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[+] Successfully generated Google Colab Notebook: '{filename}'")


if __name__ == "__main__":
    generate_notebook()
