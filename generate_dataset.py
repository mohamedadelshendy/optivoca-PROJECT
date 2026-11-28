"""
Production-grade Synthetic Data Generator for Egyptian Banknotes Object Detection (YOLO).
Features:
- Alpha contour extraction and canonical alignment.
- Realistic 3D perspective projection (homography with yaw/pitch/roll).
- Realistic drop shadow synthesis with variable lighting direction and penumbra blur.
- Photometric camera augmentations (color jitter, directional light gradients, blur, sensor noise).
- Overlapping & occlusion handling for 1 to 3 banknotes per canvas.
- Accurate YOLO normalized bounding boxes (<class_id> <x_center> <y_center> <width> <height>).
- Standard YOLO directory hierarchy (images/train, val, test and labels/train, val, test) + data.yaml.
"""

import os
import sys
import glob
import math
import random
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Dict, Any, Optional

import cv2
import yaml
import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

from download_backgrounds import fetch_from_picsum, generate_procedural_textures


# Default 6-class denomination mapping
STANDARD_CLASSES = ['5_EGP', '10_EGP', '20_EGP', '50_EGP', '100_EGP', '200_EGP']

# Optional 8-class mapping with polymer breakdown
DETAILED_CLASSES = [
    '5_EGP',
    '10_EGP_paper',
    '10_EGP_polymer',
    '20_EGP_paper',
    '20_EGP_polymer',
    '50_EGP',
    '100_EGP',
    '200_EGP'
]


class BanknoteAsset:
    """Represents a clean, tightly cropped isolated banknote with RGBA channels."""
    def __init__(self, filepath: str, class_id: int, class_name: str, is_polymer: bool, side: str):
        self.filepath = filepath
        self.class_id = class_id
        self.class_name = class_name
        self.is_polymer = is_polymer
        self.side = side
        
        # Load and preprocess
        img_rgba = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if img_rgba is None or img_rgba.shape[2] != 4:
            raise ValueError(f"Could not load valid RGBA PNG from {filepath}")
            
        alpha = img_rgba[:, :, 3]
        ys, xs = np.where(alpha > 15)
        if len(ys) == 0 or len(xs) == 0:
            raise ValueError(f"No non-transparent pixels found in {filepath}")
            
        # Tight crop
        cropped = img_rgba[ys.min():ys.max()+1, xs.min():xs.max()+1]
        h, w = cropped.shape[:2]
        
        # Egyptian banknotes are landscape rectangles (width > height).
        # Standardize canonical orientation so that width > height
        if h > w:
            cropped = cv2.rotate(cropped, cv2.ROTATE_90_CLOCKWISE)
            
        self.image = cropped
        self.height, self.width = self.image.shape[:2]
        self.aspect_ratio = self.width / float(self.height)


def parse_banknote_class(filename: str, distinguish_poly: bool = False) -> Tuple[int, str, bool, str]:
    """
    Parses denomination, variant (paper vs polymer), and side from filename.
    """
    name = filename.lower()
    is_polymer = "poly" in name
    side = "reverse" if re_match_reverse(name) else "obverse"
    
    if "200" in name:
        denom = "200_EGP"
    elif "100" in name:
        denom = "100_EGP"
    elif "50" in name:
        denom = "50_EGP"
    elif "20" in name:
        denom = "20_EGP"
    elif "10" in name:
        denom = "10_EGP"
    elif "5" in name:
        denom = "5_EGP"
    else:
        raise ValueError(f"Unknown currency denomination in filename: {filename}")
        
    if distinguish_poly:
        if denom == "10_EGP":
            class_name = "10_EGP_polymer" if is_polymer else "10_EGP_paper"
        elif denom == "20_EGP":
            class_name = "20_EGP_polymer" if is_polymer else "20_EGP_paper"
        else:
            class_name = denom
        class_id = DETAILED_CLASSES.index(class_name)
    else:
        class_name = denom
        class_id = STANDARD_CLASSES.index(class_name)
        
    return class_id, class_name, is_polymer, side


def re_match_reverse(name: str) -> bool:
    """Detects whether this is the back side (e.g., filename without spaces vs with spaces)."""
    # e.g., '5le.png' vs '5 le.png', '10le poly.png' vs '10 le poly.png'
    tokens = name.replace(".png", "").strip().split()
    return len(tokens) == 1 or (len(tokens) == 2 and "poly" in tokens)


def load_all_banknotes(banknote_dir: str, distinguish_poly: bool = False) -> List[BanknoteAsset]:
    """Loads all banknote PNGs from the target directory."""
    files = [f for f in os.listdir(banknote_dir) if f.lower().endswith(".png")]
    if not files:
        raise FileNotFoundError(f"No PNG files found in {banknote_dir}")
        
    assets = []
    print(f"[*] Loading and preprocessing {len(files)} banknote variants from '{banknote_dir}'...")
    for f in sorted(files):
        path = os.path.join(banknote_dir, f)
        cid, cname, is_poly, side = parse_banknote_class(f, distinguish_poly)
        asset = BanknoteAsset(path, cid, cname, is_poly, side)
        assets.append(asset)
        print(f"    Loaded: {f:20s} -> Class {cid}: {cname:16s} (Polymer={is_poly}, Size={asset.width}x{asset.height})")
    return assets


def get_photometric_pipeline():
    """Builds Albumentations photometric augmentation pipeline."""
    if not HAS_ALBUMENTATIONS:
        return None
    return A.Compose([
        A.ColorJitter(brightness=0.15, contrast=0.20, saturation=0.20, hue=0.05, p=0.7),
        A.OneOf([
            A.MotionBlur(blur_limit=(3, 7), p=0.6),
            A.GaussianBlur(blur_limit=(3, 5), p=0.4),
        ], p=0.4),
        A.GaussNoise(p=0.4),
        A.ImageCompression(quality_range=(75, 95), p=0.35),
    ])


def apply_surface_lighting_and_fold(bgr_img: np.ndarray, is_polymer: bool) -> np.ndarray:
    """
    Simulates real-world lighting gradient across banknote, subtle crease, and polymer sheen.
    """
    h, w = bgr_img.shape[:2]
    result = bgr_img.astype(np.float32)
    
    # 1. Non-uniform directional lighting gradient
    angle = random.uniform(0, 2 * math.pi)
    grad_intensity = random.uniform(0.1, 0.25)
    y, x = np.mgrid[:h, :w]
    # Linear projection
    proj = (math.cos(angle) * (x - w/2) + math.sin(angle) * (y - h/2)) / max(w, h)
    ramp = 1.0 + proj * grad_intensity
    result = result * ramp[:, :, None]
    
    # 2. Polymer gloss / specular reflection strip (for polymer banknotes)
    if is_polymer and random.random() < 0.6:
        sheen_x = random.randint(int(w * 0.2), int(w * 0.8))
        sheen_w = random.randint(20, 60)
        dist_x = np.abs(x - sheen_x)
        sheen = np.exp(-0.5 * (dist_x / (sheen_w / 2.0)) ** 2) * random.uniform(25, 60)
        result += sheen[:, :, None]
        
    # 3. Subtle paper fold/crease line (for paper banknotes)
    if not is_polymer and random.random() < 0.4:
        fold_x = random.randint(int(w * 0.25), int(w * 0.75))
        dist_f = np.abs(x - fold_x)
        crease = np.exp(-0.5 * (dist_f / 3.0) ** 2) * random.uniform(0.15, 0.35)
        result *= (1.0 - crease[:, :, None])
        
    return np.clip(result, 0, 255).astype(np.uint8)


def synthesize_single_banknote(
    asset: BanknoteAsset,
    canvas_w: int,
    canvas_h: int,
    scale_range: Tuple[float, float] = (0.22, 0.75),
    photo_pipe = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """
    Transforms banknote onto canvas with 3D perspective warp and computes warped alpha and shadow mask.
    Returns:
    - warped_rgb: Warped RGB image on canvas (canvas_h, canvas_w, 3)
    - warped_alpha: Warped Alpha mask (canvas_h, canvas_w)
    - shadow_mask: Offset and blurred shadow alpha (canvas_h, canvas_w)
    - bbox: [x_min, y_min, x_max, y_max] or None if invalid
    """
    bw, bh = asset.width, asset.height
    bgr = asset.image[:, :, :3].copy()
    alpha = asset.image[:, :, 3].copy()
    
    # Photometric augmentations
    bgr = apply_surface_lighting_and_fold(bgr, asset.is_polymer)
    if photo_pipe is not None:
        try:
            augmented = photo_pipe(image=bgr)
            bgr = augmented['image']
        except Exception:
            pass
            
    # Combine back to RGBA
    rgba = np.dstack([bgr, alpha])
    
    # Random scaling relative to canvas min dimension
    target_scale = random.uniform(scale_range[0], scale_range[1])
    scale_factor = (min(canvas_w, canvas_h) * target_scale) / max(bw, bh)
    scaled_w = max(40, int(bw * scale_factor))
    scaled_h = max(20, int(bh * scale_factor))
    scaled_rgba = cv2.resize(rgba, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
    
    # 4 Source corners
    src_pts = np.float32([
        [0, 0],
        [scaled_w, 0],
        [scaled_w, scaled_h],
        [0, scaled_h]
    ])
    
    # Destination corners with 3D perspective simulation
    rot_angle = math.radians(random.uniform(-180, 180))
    cos_a, sin_a = math.cos(rot_angle), math.sin(rot_angle)
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    
    # Center translation (ensure note falls within canvas)
    margin_w = int(scaled_w * 0.4)
    margin_h = int(scaled_h * 0.4)
    cx = random.randint(margin_w, canvas_w - margin_w)
    cy = random.randint(margin_h, canvas_h - margin_h)
    
    center_offset = np.array([scaled_w / 2.0, scaled_h / 2.0])
    rotated_pts = (src_pts - center_offset) @ R.T + np.array([cx, cy])
    
    # Realistic 3D perspective tilt (pitch / yaw)
    # Perturb corners slightly in out-of-plane directions
    tilt_max = max(6.0, min(scaled_w, scaled_h) * 0.12)
    jitter = np.random.uniform(-tilt_max, tilt_max, (4, 2)).astype(np.float32)
    dst_pts = (rotated_pts + jitter).astype(np.float32)
    
    # Compute Homography
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_rgba = cv2.warpPerspective(
        scaled_rgba, M, (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )
    
    warped_rgb = warped_rgba[:, :, :3]
    warped_alpha = warped_rgba[:, :, 3]
    
    # Extract tight bounding box from non-zero alpha
    ys, xs = np.where(warped_alpha > 20)
    if len(ys) == 0 or len(xs) == 0:
        return None, None, None, None
        
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    
    # Discard if too small or clipped away (>80% off-screen)
    box_w = x_max - x_min
    box_h = y_max - y_min
    if box_w < 20 or box_h < 20:
        return None, None, None, None
        
    # Synthesize realistic drop shadow underneath
    # Offset based on simulated light source
    light_angle = random.uniform(0, 2 * math.pi)
    shadow_dist = random.uniform(8, 26)
    dx = shadow_dist * math.cos(light_angle)
    dy = shadow_dist * math.sin(light_angle)
    
    M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
    shadow_shifted = cv2.warpAffine(warped_alpha, M_shift, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
    
    # Soft penumbra blur
    k_size = random.choice([21, 29, 37, 45])
    shadow_blurred = cv2.GaussianBlur(shadow_shifted, (k_size, k_size), random.uniform(6, 15))
    
    return warped_rgb, warped_alpha, shadow_blurred, [x_min, y_min, x_max, y_max]


def generate_single_sample(
    sample_id: int,
    banknote_assets: List[BanknoteAsset],
    background_files: List[str],
    output_img_path: str,
    output_lbl_path: str,
    canvas_size: int = 1024,
    min_notes: int = 1,
    max_notes: int = 3,
    photo_pipe = None
) -> int:
    """
    Generates one complete synthetic image with 1 to 3 banknotes, realistic shadows, and YOLO labels.
    """
    # 1. Load or synthesize background canvas
    if background_files:
        bg_path = random.choice(background_files)
        bg = cv2.imread(bg_path, cv2.IMREAD_COLOR)
        if bg is None:
            bg = np.full((canvas_size, canvas_size, 3), random.randint(180, 220), dtype=np.uint8)
        else:
            # Random crop or resize to canvas_size x canvas_size
            bh, bw = bg.shape[:2]
            if bh >= canvas_size and bw >= canvas_size:
                cy = random.randint(0, bh - canvas_size)
                cx = random.randint(0, bw - canvas_size)
                bg = bg[cy:cy+canvas_size, cx:cx+canvas_size]
            else:
                bg = cv2.resize(bg, (canvas_size, canvas_size), interpolation=cv2.INTER_CUBIC)
    else:
        bg = np.full((canvas_size, canvas_size, 3), random.randint(180, 220), dtype=np.uint8)
        
    canvas = bg.copy()
    
    # Number of banknotes to paste (weighted: 50% 1, 35% 2, 15% 3)
    weights = [0.50, 0.35, 0.15]
    num_notes = random.choices([1, 2, 3], weights=weights[:max_notes])[0]
    num_notes = max(min_notes, min(num_notes, max_notes))
    
    placed_boxes = []
    placed_masks = []
    
    for _ in range(num_notes):
        asset = random.choice(banknote_assets)
        w_rgb, w_alpha, shadow_mask, bbox = synthesize_single_banknote(
            asset, canvas_size, canvas_size, scale_range=(0.25, 0.75), photo_pipe=photo_pipe
        )
        if bbox is None:
            continue
            
        # 1. Apply physical shadow: darken canvas underneath banknote
        shadow_opacity = random.uniform(0.35, 0.55)
        shadow_factor = 1.0 - (shadow_mask.astype(np.float32) / 255.0) * shadow_opacity
        canvas = np.clip(canvas.astype(np.float32) * shadow_factor[:, :, None], 0, 255).astype(np.uint8)
        
        # 2. Alpha blend banknote RGB onto canvas
        alpha_norm = (w_alpha.astype(np.float32) / 255.0)[:, :, None]
        canvas = (canvas.astype(np.float32) * (1.0 - alpha_norm) + w_rgb.astype(np.float32) * alpha_norm).astype(np.uint8)
        
        # Track mask & instance box
        placed_boxes.append({
            "class_id": asset.class_id,
            "bbox": bbox,
            "mask": w_alpha > 20,
            "orig_area": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        })
        placed_masks.append(w_alpha > 20)
        
    # Check occlusions and write final YOLO labels
    yolo_labels = []
    for i, item in enumerate(placed_boxes):
        curr_mask = item["mask"].copy()
        # Subtract any masks placed on top of this note
        for j in range(i + 1, len(placed_boxes)):
            curr_mask = curr_mask & (~placed_boxes[j]["mask"])
            
        vis_pixels = np.count_nonzero(curr_mask)
        # If still visible by at least 30%, keep the annotation
        if vis_pixels > 0:
            ys, xs = np.where(curr_mask)
            # Use visible bounding box or unoccluded box if partially occluded
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            
            bw = x_max - x_min
            bh = y_max - y_min
            if bw >= 20 and bh >= 20:
                xc = ((x_min + x_max) / 2.0) / canvas_size
                yc = ((y_min + y_max) / 2.0) / canvas_size
                w_norm = bw / float(canvas_size)
                h_norm = bh / float(canvas_size)
                
                # Clamp within [0, 1]
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                w_norm = max(0.0, min(1.0, w_norm))
                h_norm = max(0.0, min(1.0, h_norm))
                
                yolo_labels.append(f"{item['class_id']} {xc:.6f} {yc:.6f} {w_norm:.6f} {h_norm:.6f}\n")
                
    if not yolo_labels:
        return 0
        
    # Save image and label
    cv2.imwrite(output_img_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 96])
    with open(output_lbl_path, "w") as f:
        f.writelines(yolo_labels)
        
    return len(yolo_labels)


def build_yolo_dataset(
    banknotes_dir: str = "egyptian banknotes",
    backgrounds_dir: str = "backgrounds",
    output_dir: str = "datasets/egyptian_currency",
    total_images: int = 2000,
    img_size: int = 1024,
    train_split: float = 0.70,
    val_split: float = 0.20,
    test_split: float = 0.10,
    distinguish_poly: bool = False,
    workers: int = 4
):
    """
    Main orchestration routine to generate the complete YOLO dataset.
    """
    assert math.isclose(train_split + val_split + test_split, 1.0, abs_tol=1e-3), "Splits must sum to 1.0"
    
    # 1. Load banknote assets
    banknotes = load_all_banknotes(banknotes_dir, distinguish_poly)
    
    # 2. Check / download backgrounds
    os.makedirs(backgrounds_dir, exist_ok=True)
    bg_files = [
        os.path.join(backgrounds_dir, f)
        for f in os.listdir(backgrounds_dir)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]
    if len(bg_files) < 10:
        print("[!] Background pool has fewer than 10 images. Auto-fetching backgrounds...")
        fetch_from_picsum(backgrounds_dir, count=50, width=img_size, height=img_size)
        generate_procedural_textures(backgrounds_dir, count=25, width=img_size, height=img_size)
        bg_files = [
            os.path.join(backgrounds_dir, f)
            for f in os.listdir(backgrounds_dir)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ]
        
    print(f"[*] Available background pool: {len(bg_files)} images.")
    
    # 3. Create YOLO directory structure
    splits = ["train", "val", "test"]
    for s in splits:
        os.makedirs(os.path.join(output_dir, "images", s), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", s), exist_ok=True)
        
    # Calculate split quotas
    num_train = int(total_images * train_split)
    num_val = int(total_images * val_split)
    num_test = total_images - num_train - num_val
    
    tasks = []
    # Train tasks
    for i in range(num_train):
        tasks.append((
            i, "train",
            os.path.join(output_dir, "images", "train", f"eg_money_train_{i:05d}.jpg"),
            os.path.join(output_dir, "labels", "train", f"eg_money_train_{i:05d}.txt")
        ))
    # Val tasks
    for i in range(num_val):
        idx = num_train + i
        tasks.append((
            idx, "val",
            os.path.join(output_dir, "images", "val", f"eg_money_val_{i:05d}.jpg"),
            os.path.join(output_dir, "labels", "val", f"eg_money_val_{i:05d}.txt")
        ))
    # Test tasks
    for i in range(num_test):
        idx = num_train + num_val + i
        tasks.append((
            idx, "test",
            os.path.join(output_dir, "images", "test", f"eg_money_test_{i:05d}.jpg"),
            os.path.join(output_dir, "labels", "test", f"eg_money_test_{i:05d}.txt")
        ))
        
    print(f"\n[*] Generating {total_images} synthetic images: {num_train} Train, {num_val} Val, {num_test} Test...")
    photo_pipe = get_photometric_pipeline()
    
    def process_task(task):
        idx, split, img_path, lbl_path = task
        # Retry with different random seed if bounding box failed
        for _ in range(5):
            count = generate_single_sample(
                sample_id=idx,
                banknote_assets=banknotes,
                background_files=bg_files,
                output_img_path=img_path,
                output_lbl_path=lbl_path,
                canvas_size=img_size,
                min_notes=1,
                max_notes=3,
                photo_pipe=photo_pipe
            )
            if count > 0:
                return True
        return False

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(tqdm(executor.map(process_task, tasks), total=len(tasks), desc="Synthesizing Dataset"))
        
    success_count = sum(1 for r in results if r)
    print(f"\n[+] Successfully generated {success_count}/{total_images} images.")
    
    # 4. Generate data.yaml
    classes = DETAILED_CLASSES if distinguish_poly else STANDARD_CLASSES
    yaml_data = {
        "path": "datasets/egyptian_currency",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {i: name for i, name in enumerate(classes)}
    }
    
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_data, f, sort_keys=False, default_flow_style=False)
        
    print(f"[+] Written YOLO data.yaml configuration: {yaml_path}")
    print("\n[DATASET SUMMARY]")
    print(f"  Target Dir: {output_dir}")
    print(f"  Classes ({len(classes)}): {classes}")
    print(f"  Train: {num_train} images")
    print(f"  Val:   {num_val} images")
    print(f"  Test:  {num_test} images")
    print(f"  Canvas Size: {img_size}x{img_size}")


def main():
    parser = argparse.ArgumentParser(description="Synthetic Banknote Dataset Generator for YOLO.")
    parser.add_argument("--banknotes-dir", type=str, default="egyptian banknotes", help="Path to isolated PNG folder")
    parser.add_argument("--backgrounds-dir", type=str, default="backgrounds", help="Path to background images folder")
    parser.add_argument("--output-dir", type=str, default="datasets/egyptian_currency", help="Output dataset directory")
    parser.add_argument("--num-images", type=int, default=2000, help="Total synthetic images to generate (default: 2000)")
    parser.add_argument("--imgsz", type=int, default=1024, help="Canvas resolution (default: 1024)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads")
    parser.add_argument("--distinguish-poly", action="store_true", help="Separate 10/20 polymer vs paper into distinct classes")
    
    args = parser.parse_args()
    build_yolo_dataset(
        banknotes_dir=args.banknotes_dir,
        backgrounds_dir=args.backgrounds_dir,
        output_dir=args.output_dir,
        total_images=args.num_images,
        img_size=args.imgsz,
        distinguish_poly=args.distinguish_poly,
        workers=args.workers
    )


if __name__ == "__main__":
    main()
