"""
Standalone Inference and Money Counter for Egyptian Currency.
Supports:
- Single image detection.
- Folder of images / batch testing.
- Video files or live webcam stream (source=0).
- Automatic calculation of total Egyptian Pound (EGP) cash amount in view.
"""

import os
import sys
import argparse
import time
import traceback
from pathlib import Path
from collections import Counter
from typing import Optional

import cv2
import torch
import numpy as np
from ultralytics import YOLO


IMAGE_SUFFIXES = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp"}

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

CLASS_COLORS = {
    '5_EGP': (0, 165, 255),       # Orange
    '10_EGP': (50, 205, 50),      # Lime Green
    '10_EGP_paper': (50, 205, 50),
    '10_EGP_polymer': (0, 255, 127),
    '20_EGP': (238, 130, 238),    # Violet
    '20_EGP_paper': (238, 130, 238),
    '20_EGP_polymer': (255, 20, 147),
    '50_EGP': (255, 191, 0),      # Gold
    '100_EGP': (0, 69, 255),      # Red-Orange
    '200_EGP': (128, 0, 128),     # Purple
}


def run_inference(
    weights: str,
    source: str,
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.45,
    imgsz: int = 1024,
    device: str = "auto",
    output_dir: str = "runs/detect/predict",
    show: bool = False,
    limit: int = 0,
    model: Optional[YOLO] = None
):
    """
    Executes detection and annotates detected banknotes with total EGP sum badge.
    """
    if not os.path.exists(weights):
        raise FileNotFoundError(f"Model weights file not found: {weights}")

    if device == "auto":
        target_device = 0 if torch.cuda.is_available() else "cpu"
    else:
        target_device = device
    if model is None:
        model = YOLO(weights)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"[*] EGYPTIAN BANKNOTE DETECTION & CASH COUNTER")
    print(f"{'='*65}")
    print(f"  Weights   : {weights}")
    print(f"  Source    : {source}")
    print(f"  Conf/IoU  : {conf_thresh} / {iou_thresh}")
    print(f"  Device    : {target_device}")
    print(f"  Output Dir: {output_dir}")
    print(f"{'='*65}\n")

    # Check if stream (webcam, IP camera URL, RTSP)
    is_stream = (source.isdigit() or 
                 source.startswith(("/dev/video", "http://", "https://", "rtsp://")))
    if is_stream:
        from ip_camera_counter import run_ip_camera_counter
        run_ip_camera_counter(
            url=source,
            weights=weights,
            imgsz=imgsz if imgsz != 1024 else 640,
            conf=conf_thresh,
            iou=iou_thresh,
            device=target_device
        )
        return

    # Image / directory source
    results = model.predict(
        source=source,
        conf=conf_thresh,
        iou=iou_thresh,
        imgsz=imgsz,
        device=target_device,
        stream=True
    )

    processed_count = 0
    if show:
        print("[*] Display active. Press SPACE or any key for next image, or 'q'/ESC to quit.")
        
    for res in results:
        orig_img = res.orig_img.copy()
        annotated_img, total_val, counts = process_detection_result(res, model.names)
        
        src_path = Path(res.path)
        out_path = os.path.join(output_dir, f"detected_{src_path.name}")
        cv2.imwrite(out_path, annotated_img)
        english_audio_path = Path(output_dir) / (
            f"detected_{src_path.stem}_total_{total_val}_pounds.mp3"
        )
        save_total_speech(f"{total_val} pounds", english_audio_path, "en")
        
        breakdown_str = ", ".join([f"{count}x {name}" for name, count in counts.items()]) or "No notes detected"
        print(f"[+] [{processed_count+1}] {src_path.name:25s} -> Total: {total_val:4d} EGP ({breakdown_str})")
        print(f"    Saved: {out_path}")
        print(f"    English audio: {english_audio_path.name}")
        processed_count += 1
        
        if show:
            cv2.imshow("Banknote Detection Result", annotated_img)
            key = cv2.waitKey(0) & 0xFF
            if key in [27, ord('q')]:
                break
                
        if limit > 0 and processed_count >= limit:
            print(f"[*] Reached limit of {limit} images. Stopping.")
            break
            
    if show:
        cv2.destroyAllWindows()
    print(f"\n[DONE] Processed {processed_count} images. Outputs saved to '{output_dir}'.")


def save_total_speech(text: str, output_path: Path, language: str):
    """Save the detected total as an MP3 speech clip."""
    from gtts import gTTS
    from gtts.tts import gTTSError

    output_path = Path(output_path)
    try:
        gTTS(text=text, lang=language).save(str(output_path))

    except (gTTSError, OSError) as error:
        print(
            f"[ERROR] Could not create speech MP3 '{output_path}': {error}",
            file=sys.stderr
        )


def watch_directory(
    weights: str,
    source: str,
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.45,
    imgsz: int = 1024,
    device: str = "auto",
    output_dir: str = "runs/detect/predict",
    show: bool = False
):
    """Process each new or changed image placed directly in a directory."""
    watch_path = Path(source)
    if not watch_path.is_dir():
        raise NotADirectoryError(f"Watch source must be an existing directory: {source}")
    if not os.path.exists(weights):
        raise FileNotFoundError(f"Model weights file not found: {weights}")

    model = YOLO(weights)
    handled = {}
    for path in watch_path.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            handled[path.resolve()] = (stat.st_size, stat.st_mtime_ns)

    pending = {}
    print(f"[*] Watching '{watch_path}' for new images. Press Ctrl+C to stop.")
    if handled:
        print(f"[*] Ignoring {len(handled)} image(s) already in the folder.")

    try:
        while True:
            for path in sorted(watch_path.iterdir()):
                if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue

                resolved_path = path.resolve()
                try:
                    stat = resolved_path.stat()
                except FileNotFoundError:
                    pending.pop(resolved_path, None)
                    continue

                signature = (stat.st_size, stat.st_mtime_ns)
                if stat.st_size == 0 or handled.get(resolved_path) == signature:
                    pending.pop(resolved_path, None)
                    continue

                previous = pending.get(resolved_path)
                stable_checks = (
                    previous[1] + 1
                    if previous is not None and previous[0] == signature
                    else 0
                )
                if stable_checks < 2:
                    pending[resolved_path] = (signature, stable_checks)
                    continue

                pending.pop(resolved_path, None)
                handled[resolved_path] = signature
                print(f"\n[*] New image ready: {resolved_path.name}")
                try:
                    run_inference(
                        weights=weights,
                        source=str(resolved_path),
                        conf_thresh=conf_thresh,
                        iou_thresh=iou_thresh,
                        imgsz=imgsz,
                        device=device,
                        output_dir=output_dir,
                        show=show,
                        model=model
                    )
                except Exception as error:
                    print(
                        f"[ERROR] Failed to process '{resolved_path}': {error}",
                        file=sys.stderr
                    )
                    traceback.print_exc()

            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[*] Stopped watching.")


def process_detection_result(res, names_dict) -> tuple:
    """
    Annotates image with styled bounding boxes, confidence badges, and cash summary header.
    """
    img = res.orig_img.copy()
    h, w = img.shape[:2]
    
    total_egp = 0
    detected_counts = Counter()
    
    for box in res.boxes:
        cls_id = int(box.cls[0])
        cls_name = names_dict.get(cls_id, f"Class_{cls_id}")
        conf = float(box.conf[0])
        denom = DENOM_VALUES.get(cls_name, 0)
        
        total_egp += denom
        detected_counts[cls_name] += 1
        
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = CLASS_COLORS.get(cls_name, (0, 255, 0))
        
        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        
        # Label badge
        label = f"{cls_name} ({conf*100:.0f}%)"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        badge_y1 = max(0, y1 - th - baseline - 6)
        badge_x2 = min(w, x1 + tw + 10)
        
        cv2.rectangle(img, (x1, badge_y1), (badge_x2, y1), color, -1)
        cv2.putText(img, label, (x1 + 5, y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        
    # Top HUD banner with total amount
    hud_h = 70
    hud_bg = img[:hud_h, :].copy()
    cv2.rectangle(img, (0, 0), (w, hud_h), (20, 20, 20), -1)
    
    total_str = f"TOTAL DETECTED: {total_egp} EGP"
    cv2.putText(img, total_str, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3, cv2.LINE_AA)
    
    # Subtitle with count breakdown
    sub_str = f"Notes: {sum(detected_counts.values())} | " + " ".join([f"[{k}: {v}]" for k, v in detected_counts.items()])
    cv2.putText(img, sub_str, (25, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    
    return img, total_egp, detected_counts


def main():
    parser = argparse.ArgumentParser(description="Run inference and cash counting on Egyptian banknotes.")
    parser.add_argument("--weights", type=str, default="runs/train/egyptian_currency_yolo/weights/best.pt", help="Path to best.pt weights")
    parser.add_argument("--source", type=str, required=True, help="Image path, folder path, video, or webcam index (e.g. 0)")
    parser.add_argument("--conf", type=float, default=0.40, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=1024, help="Inference resolution")
    parser.add_argument("--device", type=str, default="auto", help="Hardware device ('auto', '0', 'cpu')")
    parser.add_argument("--output-dir", type=str, default="runs/detect/predict", help="Destination folder")
    parser.add_argument("--show", action="store_true", help="Display visual window")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of images to test from folder (0 = all)")
    parser.add_argument("--watch", action="store_true", help="Watch a source directory and process new or changed images")
    
    args = parser.parse_args()
    if args.watch:
        watch_directory(
            weights=args.weights,
            source=args.source,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            output_dir=args.output_dir,
            show=args.show
        )
        return

    run_inference(
        weights=args.weights,
        source=args.source,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        output_dir=args.output_dir,
        show=args.show,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
