# Egyptian Banknotes YOLO Detection & Synthetic Data Pipeline

A production-grade, modular Computer Vision and Deep Learning pipeline designed to synthesize photorealistic training data and train state-of-the-art **Ultralytics YOLO** models (`YOLO11x`, `YOLO11m`, `YOLOv8x`) for detecting and classifying Egyptian currency denominations.

---

## Table of Contents
1. [Overview & Architecture](#overview--architecture)
2. [Banknote Classes & Assets](#banknote-classes--assets)
3. [Synthetic Generation Mechanics](#synthetic-generation-mechanics)
4. [Installation & Requirements](#installation--requirements)
5. [Step-by-Step Execution Guide](#step-by-step-execution-guide)
   - [Step 1: Fetch High-Resolution Backgrounds](#step-1-fetch-high-resolution-backgrounds)
   - [Step 2: Generate 2000+ Synthetic Images](#step-2-generate-2000-synthetic-images)
   - [Step 3: Visually Inspect Ground Truth Annotations](#step-3-visually-inspect-ground-truth-annotations)
   - [Step 4: Train YOLO Model](#step-4-train-yolo-model)
   - [Step 5: Run Inference & Cash Counting](#step-5-run-inference--cash-counting)
6. [Hardware Acceleration & Hyperparameters](#hardware-acceleration--hyperparameters)
7. [Edge & Mobile Deployment (ONNX)](#edge--mobile-deployment-onnx)

---

## Overview & Architecture

Real-world currency detection encounters major computer vision challenges: severe out-of-plane viewing angles, camera motion blur, non-uniform indoor lighting, partial bill occlusion, and drop shadows on diverse textured surfaces.

This pipeline synthesizes these physics-based phenomena directly onto high-resolution canvases ($1024 \times 1024$ or $1280 \times 1280$):

```
egyptian banknotes/ (16 PNGs) ──┐
                                 ├──> [generate_dataset.py] ──> datasets/egyptian_currency/
backgrounds/ (Web / Procedural) ─┘        │                           ├── images/ (train, val, test)
                                          │                           ├── labels/ (train, val, test)
                                          ▼                           └── data.yaml
                              [visualize_dataset.py]                          │
                                          │                                   ▼
                                          └──────────────────────────> [train_yolo.py]
                                                                              │
                                                                              ├──> runs/train/.../best.pt
                                                                              └──> [infer.py] (Cash Counter)
```

---

## Banknote Classes & Assets

The pipeline loads 16 isolated transparent PNGs from the `egyptian banknotes/` folder covering all 6 circulating denominations in both **paper** and **polymer (plastic)** variants:

| Class ID | Denomination | Variant(s) Included | Material Note |
|---|---|---|---|
| `0` | **5 EGP** | Obverse & Reverse | Paper |
| `1` | **10 EGP** | Paper & Polymer (Plastic) | Traditional Paper + New Polymer |
| `2` | **20 EGP** | Paper & Polymer (Plastic) | Traditional Paper + New Polymer |
| `3` | **50 EGP** | Obverse & Reverse | Paper |
| `4` | **100 EGP** | Obverse & Reverse | Paper |
| `5` | **200 EGP** | Obverse & Reverse | Paper |

> **Polymer Breakdown Mode**: If you wish to train an 8-class model distinguishing paper from polymer (`10_EGP_paper`, `10_EGP_polymer`, `20_EGP_paper`, `20_EGP_polymer`), simply append the `--distinguish-poly` flag to `generate_dataset.py`.

---

## Synthetic Generation Mechanics

### 1. Tight Contour & Aspect Ratio Normalization
The raw transparent PNGs contain transparent margins. The generator tightly crops to the non-zero alpha mask (`alpha > 15`) and normalizes the banknote to horizontal orientation ($W > H$) before applying geometric transformations.

### 2. 3D Perspective Homography
Instead of simple 2D affine rotation, a $3 \times 3$ perspective projection matrix $H$ is computed for each banknote instance:
- **Scaling**: $s \sim \mathcal{U}(0.22, 0.75)$ relative to canvas size.
- **Rotation**: In-plane roll $\theta \sim \mathcal{U}(-180^\circ, 180^\circ)$.
- **Out-of-Plane Tilt**: Pitch and yaw angle perturbations simulating mobile cameras capturing notes on counters or tables.

### 3. Physics-Based Drop Shadow Synthesis
Real banknotes cast diffuse drop shadows that darken underlying textures without wiping them out:
- Light direction angle $\phi \sim \mathcal{U}(0, 2\pi)$.
- Offset displacement vector $(\delta x, \delta y) = (d \cos\phi, d \sin\phi)$ with $d \in [8, 26]\text{ px}$.
- Penumbra blur: Gaussian filter with $\sigma \in [6, 15]\text{ px}$.
- Non-destructive canvas darkening:
  $$\text{Canvas}_{\text{shadowed}} = \text{Canvas} \times \left(1.0 - \frac{\text{ShadowMask}}{255} \times \alpha_{\text{opacity}}\right)$$
  where $\alpha_{\text{opacity}} \in [0.35, 0.55]$.

### 4. Photometric & Sensor Augmentation
- **Directional Light Gradients**: Simulates overhead indoor bulbs or desk lamps.
- **Polymer Specular Sheen**: Simulates reflective gloss on 10 & 20 EGP plastic notes.
- **Paper Crease Lines**: Subtle fold lines simulating circulated currency.
- **Sensor Noise & Motion Blur**: Mobile camera sensor noise (Gaussian noise) and motion blur kernels.

### 5. Multi-Note Composition & Occlusion Handling
Pastes 1 to 3 notes per image. When notes overlap, occlusion masks are tracked. If a note retains $\ge 30\%$ visible area, an accurate bounding box is retained in standard normalized YOLO format:
`<class_id> <x_center> <y_center> <width> <height>`

---

## Installation & Requirements

Ensure Python 3.9+ is active:

```bash
pip install -r requirements.txt
```

Verify GPU acceleration (optional but recommended for large YOLO models):
```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
```

---

## Step-by-Step Execution Guide

### Step 1: Fetch High-Resolution Backgrounds
Download diverse real-world desk, countertop, and street photos via open endpoints (no API key needed), or provide your Unsplash API key:

```bash
# Option A: Open web fetching + procedural textures (100% Free, zero config)
python download_backgrounds.py --count 100 --width 1024 --height 1024

# Option B: Using Unsplash API (optional)
python download_backgrounds.py --count 100 --unsplash-key YOUR_UNSPLASH_KEY
```

---

### Step 2: Generate 2000+ Synthetic Images
Synthesize the complete dataset with a **70% Train / 20% Val / 10% Test** split:

```bash
python generate_dataset.py --num-images 2000 --imgsz 1024 --workers 4
```

This generates:
```
datasets/egyptian_currency/
├── images/
│   ├── train/  (1400 images)
│   ├── val/    (400 images)
│   └── test/   (200 images)
├── labels/
│   ├── train/  (1400 txt label files)
│   ├── val/    (400 txt label files)
│   └── test/   (200 txt label files)
└── data.yaml
```

---

### Step 3: Visually Inspect Ground Truth Annotations
Inspect sample outputs with labeled bounding boxes and denomination badges:

```bash
python visualize_dataset.py --dataset-dir datasets/egyptian_currency --split train --num-samples 10
```
Rendered visual checks are saved to the `visualizations/` folder.

---

### Step 4: Train YOLO Model

Train the state-of-the-art **YOLO11x** or **YOLO11m** backbone:

```bash
# Recommended for High Quality (GPU):
python train_yolo.py --model yolo11x.pt --epochs 100 --imgsz 1024 --batch 8 --device 0

# Medium Backbone (Balances speed & high mAP):
python train_yolo.py --model yolo11m.pt --epochs 80 --imgsz 1024 --batch 16 --device 0

# CPU fallback mode:
python train_yolo.py --model yolo11n.pt --epochs 10 --imgsz 640 --batch 4 --device cpu
```

#### Training Features:
- **Cosine Annealing LR**: Smooth learning rate decay (`cos_lr=True`).
- **Mixed Precision**: Automatic FP16 on NVIDIA GPUs for speed and memory efficiency.
- **Evaluation**: Automatically computes validation and test set $mAP_{50}$ and $mAP_{50-95}$.
- **Export**: Auto-exports the best weights (`best.pt`) to ONNX.

---

### Step 5: Run Inference & Cash Counting

The included inference tool detects banknotes, labels confidence, and **sums up the total Egyptian currency value (EGP)**:

For each processed image, it saves one English MP3 saying the detected total (for example, `detected_<name>_total_50_pounds.mp3`) next to the annotated image. No Arabic or RAW audio files are generated.

#### 1. Single Image or Folder:
```bash
python infer.py --weights runs/detect/runs/train/egyptian_currency_yolo/weights/best.pt --source test_photo.jpg --conf 0.40
```

#### Watch a Folder for New Images:
Start the watcher once and leave it running. Images already in `my_photos` are skipped; each new or replaced image is processed after copying finishes:
```bash
python infer.py --weights best.pt --source my_photos --show --watch
```
Press `Ctrl+C` in the terminal to stop watching.

#### 2. Live Webcam / Real-Time Cash Register:
```bash
python infer.py --weights runs/detect/runs/train/egyptian_currency_yolo/weights/best.pt --source 0 --conf 0.40
```
*Live Heads-Up Display (HUD) shows:*
> **`TOTAL DETECTED: 370 EGP`**
> `[200_EGP: 1] [100_EGP: 1] [50_EGP: 1] [20_EGP: 1]`

---

### Step 6: Train on Google Colab (Free NVIDIA T4 / A100 GPU)

You can train the flagship **YOLO11x** on Google Colab with zero local GPU requirements:

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **Upload Notebook** and choose `Egyptian_Banknotes_YOLO_Colab.ipynb` from this folder.
3. In Colab menu, choose: **Runtime** -> **Change runtime type** -> select **T4 GPU** (or A100).
4. Drag and drop `egyptian_banknotes_bundle.zip` (only 14 MB!) into the left file pane.
5. Click **Runtime** -> **Run all**.

Colab will automatically:
- Verify GPU and install dependencies.
- Synthesize 2000 high-res images in ~2.5 minutes using Colab's multi-core CPU.
- Train YOLO11x with mixed precision (`amp=True`, `imgsz=1024`, Cosine LR, AdamW).
- Compute test set mAP metrics and confusion matrices.
- Run the inference cash counter demo.
- Export to ONNX and back up `best.pt` to your Google Drive!

---

### Step 7: Train on Kaggle Notebooks (Free Dual T4 GPUs / P100)

Kaggle is an incredible platform for deep learning: **30 hours/week of free GPU**, **Dual T4 GPUs (32GB VRAM)**, and reliable execution without disconnects.

#### Step-by-Step Kaggle Setup:
1. Open [Kaggle](https://www.kaggle.com/) and click **`+ Create`** ➔ **`New Notebook`**.
2. In the top notebook menu, click **`File`** ➔ **`Import Notebook`** ➔ select [`Egyptian_Banknotes_YOLO_Kaggle.ipynb`](file:///c:/Users/QS/Desktop/detectmoney/Egyptian_Banknotes_YOLO_Kaggle.ipynb).
3. **Configure the Right Sidebar Settings**:
   * **Accelerator**: Select **`GPU T4 x2`** (Dual GPUs) or **`GPU P100`**.
   * **Internet**: Toggle **`Internet on`** (Essential for downloading weights & packages).
4. **Add Input Data (Two Easy Methods)**:
   * **Fast Method (Recommended ~14MB)**: In the right pane, click **`+ Add Input`** ➔ **`Upload Dataset`** ➔ drop [`egyptian_banknotes_bundle.zip`](file:///c:/Users/QS/Desktop/detectmoney/egyptian_banknotes_bundle.zip) (only 14 MB!).
   * **Pre-generated Dataset**: Click **`+ Add Input`** ➔ upload [`egyptian_currency_dataset.zip`](file:///c:/Users/QS/Desktop/detectmoney/egyptian_currency_dataset.zip).
5. Click **`Run All`**!

#### Kaggle Output Downloads:
Once training finishes, open the **`Output`** tab in the right sidebar. You can download with 1-click:
- `best.pt` (Trained PyTorch weights)
- `best.onnx` (Optimized ONNX model)
- `runs/train/...` (Confusion matrix, PR curves, and loss graphs)

---

## Hardware Acceleration & Hyperparameters

| Hyperparameter | Recommended Value | Description |
|---|---|---|
| `imgsz` | `1024` (or `1280`) | High resolution is critical for resolving fine Arabic numerals and intricate security guilloche patterns. |
| `model` | `yolo11x.pt` | Ultralytics YOLO11 Extra-Large model offers the highest classification fidelity between 10 EGP paper vs polymer. |
| `batch` | `8` or `16` | Adjust based on GPU VRAM (8 for 12GB VRAM at 1024px; 16 for 24GB VRAM). |
| `cos_lr` | `True` | Helps avoid local minima during fine-tuning. |
| `close_mosaic`| `10` | Disables mosaic augmentation during final 10 epochs for crisp bounding boxes. |

---

## Edge & Mobile Deployment (ONNX)

The model is automatically exported to ONNX by `train_yolo.py`:
```bash
python -c "from ultralytics import YOLO; model = YOLO('best.pt'); model.export(format='onnx', dynamic=True, opset=17)"
```

The resulting `best.onnx` can be deployed directly into:
- **Mobile Apps**: Flutter / React Native / Android via ONNX Runtime Mobile or TensorFlow Lite (`format='tflite'`).
- **Edge Devices**: NVIDIA Jetson, Raspberry Pi, or Intel OpenVINO (`format='openvino'`).
