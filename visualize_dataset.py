"""
Visualization Tool for Egyptian Banknotes Dataset & Annotations.
Renders synthesized images with accurate bounding boxes and denomination badges
to verify pixel-level annotation precision before training.
"""

import os
import glob
import random
import argparse
from pathlib import Path
from typing import Tuple, List, Dict
import yaml
import cv2
import numpy as np


# Palette for 8 classes (BGR format for OpenCV)
CLASS_COLORS = [
    (0, 165, 255),   # 0: 5_EGP (Orange)
    (50, 205, 50),   # 1: 10_EGP (Lime Green)
    (238, 130, 238), # 2: 20_EGP (Violet / Purple)
    (255, 191, 0),   # 3: 50_EGP (Deep Sky Blue / Gold)
    (0, 69, 255),    # 4: 100_EGP (Red-Orange)
    (128, 0, 128),   # 5: 200_EGP (Deep Purple / Maroon)
    (0, 255, 127),   # 6: extra polymer/paper
    (255, 20, 147),  # 7: extra
]


def load_data_yaml(yaml_path: str):
    """Loads class names from data.yaml."""
    if not os.path.exists(yaml_path):
        return {0: '5_EGP', 1: '10_EGP', 2: '20_EGP', 3: '50_EGP', 4: '100_EGP', 5: '200_EGP'}
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    names = data.get("names", {})
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    return names


def draw_yolo_boxes(img: np.ndarray, label_path: str, class_names: dict) -> Tuple[np.ndarray, int]:
    """
    Parses a YOLO annotation file and overlays styled bounding boxes and labels.
    """
    if not os.path.exists(label_path):
        return img, 0
        
    h, w = img.shape[:2]
    annotated = img.copy()
    
    with open(label_path, "r") as f:
        lines = f.readlines()
        
    box_count = 0
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
            
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        
        # De-normalize
        x1 = int((xc - bw / 2.0) * w)
        y1 = int((yc - bh / 2.0) * h)
        x2 = int((xc + bw / 2.0) * w)
        y2 = int((yc + bh / 2.0) * h)
        
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        label_text = class_names.get(cls_id, f"Class {cls_id}")
        
        # Draw bounding rectangle
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        
        # Draw label background badge
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        
        badge_y1 = max(0, y1 - th - baseline - 8)
        badge_y2 = y1
        badge_x2 = min(w, x1 + tw + 14)
        
        # Filled badge background
        cv2.rectangle(annotated, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        # Text in contrasting white/black
        cv2.putText(annotated, label_text, (x1 + 6, badge_y2 - baseline - 2), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        box_count += 1
        
    return annotated, box_count


def visualize_dataset(
    dataset_dir: str = "datasets/egyptian_currency",
    split: str = "train",
    num_samples: int = 10,
    output_dir: str = "visualizations",
    show: bool = False
):
    """
    Visualizes random samples from dataset split and saves them to visualizations folder.
    """
    os.makedirs(output_dir, exist_ok=True)
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    class_names = load_data_yaml(yaml_path)
    
    img_dir = os.path.join(dataset_dir, "images", split)
    lbl_dir = os.path.join(dataset_dir, "labels", split)
    
    image_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png")))
    if not image_paths:
        print(f"[-] No images found in {img_dir}")
        return
        
    sample_paths = random.sample(image_paths, min(num_samples, len(image_paths)))
    print(f"[*] Visualizing {len(sample_paths)} samples from '{img_dir}'...")
    
    for p in sample_paths:
        stem = Path(p).stem
        lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
        img = cv2.imread(p)
        if img is None:
            continue
            
        annotated, count = draw_yolo_boxes(img, lbl_path, class_names)
        out_file = os.path.join(output_dir, f"vis_{stem}.jpg")
        cv2.imwrite(out_file, annotated)
        print(f"    Saved: {out_file} ({count} banknotes labeled)")
        
        if show:
            # Resize for screen preview if larger than 900px
            preview = annotated.copy()
            if preview.shape[0] > 900:
                s = 900.0 / preview.shape[0]
                preview = cv2.resize(preview, (int(preview.shape[1] * s), 900))
            cv2.imshow("Banknote Ground Truth Verification", preview)
            if cv2.waitKey(0) & 0xFF == 27:  # ESC to break
                break
                
    if show:
        cv2.destroyAllWindows()
    print(f"\n[+] Visualizations successfully saved to '{output_dir}'.")


def main():
    parser = argparse.ArgumentParser(description="Visualize synthesized YOLO dataset with ground truth boxes.")
    parser.add_argument("--dataset-dir", type=str, default="datasets/egyptian_currency", help="Path to dataset root")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of random samples to visualize")
    parser.add_argument("--output-dir", type=str, default="visualizations", help="Output directory")
    parser.add_argument("--show", action="store_true", help="Display window preview")
    
    args = parser.parse_args()
    visualize_dataset(
        dataset_dir=args.dataset_dir,
        split=args.split,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        show=args.show
    )


if __name__ == "__main__":
    main()
