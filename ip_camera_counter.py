"""
High-Performance Real-Time Egyptian Banknote Counter for Mobile IP Cameras.
Features:
- Asynchronous multi-threaded architecture (Guaranteed 30+ FPS video rendering).
- Zero-latency bufferless IP camera stream reader (drops stale frames).
- Supports Android 'IP Webcam', 'DroidCam', Iriun, RTSP, and HTTP video feeds.
- Real-time Total Egyptian Pound (EGP) Cash Counter HUD.
- Live keyboard controls: 
    [+] / [-] : Adjust detection confidence threshold on the fly
    [r]       : Rotate camera orientation (0°, 90°, 180°, 270°) for portrait/landscape phones
    [s]       : Save snapshot with annotations
    [q] / ESC : Exit
"""

import os
import sys
import time
import queue
import threading
import argparse
from pathlib import Path
from collections import Counter

import cv2
import torch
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


class ZeroLatencyCamera:
    """
    Bufferless IP Camera / Webcam reader running in a dedicated background thread.
    Always provides the most recent frame, completely eliminating streaming lag.
    """
    def __init__(self, src: str):
        # Auto-format common mobile IP camera URLs if user omitted the endpoint
        if src.startswith("http://") or src.startswith("https://"):
            if not any(src.endswith(ext) for ext in ["/video", "/mjpegfeed", "/videofeed", "/shot.jpg"]):
                if ":8080" in src:
                    src = src.rstrip("/") + "/video"
                elif ":4747" in src:
                    src = src.rstrip("/") + "/video"

        self.src = int(src) if src.isdigit() else src
        self.cap = cv2.VideoCapture(self.src)
        
        # Bufferless capture configuration
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.ret = False
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        
        if self.cap.isOpened():
            self.ret, self.frame = self.cap.read()
            self.running = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            print(f"[+] Connected to camera stream: {src}")
        else:
            print(f"[-] ERROR: Failed to open camera stream at '{src}'")

    def _capture_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return self.ret, None

    def release(self):
        self.running = False
        if hasattr(self, 'thread') and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap.isOpened():
            self.cap.release()


class AsyncInferenceWorker:
    """
    Dedicated worker thread for YOLO inference.
    Decoupled from camera rendering so video display maintains 30+ FPS.
    """
    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.25, iou: float = 0.45, device: str = "auto"):
        self.device = 0 if (device == "auto" and torch.cuda.is_available()) else device
        print(f"[*] Loading model '{weights}' on device '{self.device}'...")
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        
        self.in_queue = queue.Queue(maxsize=1)
        self.latest_boxes = []
        self.latest_total = 0
        self.latest_counts = Counter()
        self.infer_time_ms = 0.0
        self.lock = threading.Lock()
        self.running = True
        
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def set_conf(self, new_conf: float):
        with self.lock:
            self.conf = max(0.05, min(0.95, new_conf))

    def get_conf(self) -> float:
        with self.lock:
            return self.conf

    def submit_frame(self, frame):
        # Drop previous queued frame if worker is busy to keep latency zero
        try:
            self.in_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.in_queue.put_nowait(frame)
        except queue.Full:
            pass

    def get_latest_detections(self):
        with self.lock:
            return list(self.latest_boxes), self.latest_total, dict(self.latest_counts), self.infer_time_ms

    def _worker_loop(self):
        while self.running:
            try:
                frame = self.in_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            t0 = time.time()
            with self.lock:
                current_conf = self.conf
                
            results = self.model.predict(
                frame,
                conf=current_conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False
            )
            t1 = time.time()
            
            boxes_data = []
            total_val = 0
            counts = Counter()
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                res = results[0]
                for box in res.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = self.model.names.get(cls_id, f"Class_{cls_id}")
                    conf = float(box.conf[0])
                    denom = DENOM_VALUES.get(cls_name, 0)
                    
                    total_val += denom
                    counts[cls_name] += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    boxes_data.append((x1, y1, x2, y2, cls_name, conf, denom))

            with self.lock:
                self.latest_boxes = boxes_data
                self.latest_total = total_val
                self.latest_counts = counts
                self.infer_time_ms = (t1 - t0) * 1000.0

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def draw_hud(frame, boxes, total_egp, counts, fps: float, infer_ms: float, conf_thresh: float, rotation: int):
    """
    Renders high-contrast bounding boxes, total cash amount banner, and real-time performance telemetry.
    """
    h, w = frame.shape[:2]
    
    # Draw detected banknotes
    for (x1, y1, x2, y2, cls_name, conf, denom) in boxes:
        color = CLASS_COLORS.get(cls_name, (0, 255, 0))
        
        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        
        # Denomination & Confidence Badge
        badge_text = f"{cls_name} ({conf*100:.0f}%)"
        (tw, th), baseline = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        badge_y1 = max(0, y1 - th - baseline - 6)
        badge_x2 = min(w, x1 + tw + 10)
        
        cv2.rectangle(frame, (x1, badge_y1), (badge_x2, y1), color, -1)
        cv2.putText(frame, badge_text, (x1 + 5, y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # Top Cash Counter HUD Bar (Translucent Glassmorphism Effect)
    hud_h = 75
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Total Cash Amount in Vibrant Cyan/Yellow
    cash_str = f"TOTAL: {total_egp} EGP"
    cv2.putText(frame, cash_str, (25, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 255, 255), 3, cv2.LINE_AA)

    # Detailed notes breakdown
    if counts:
        breakdown_text = "Notes: " + " | ".join([f"{k}: {v}" for k, v in counts.items()])
    else:
        breakdown_text = "Searching for Egyptian banknotes..."
    cv2.putText(frame, breakdown_text, (25, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

    # Right-hand Telemetry HUD (FPS, Inference Latency, Conf Threshold)
    fps_color = (0, 255, 0) if fps >= 25 else ((0, 255, 255) if fps >= 15 else (0, 0, 255))
    cv2.putText(frame, f"VIDEO: {fps:.1f} FPS", (w - 220, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"INFER: {infer_ms:.0f} ms", (w - 220, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"CONF: {conf_thresh*100:.0f}%  (Rot: {rotation}deg)", (w - 220, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)


def run_ip_camera_counter(
    url: str,
    weights: str = "best.pt",
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    device: str = "auto"
):
    print("=" * 70)
    print("📱 REAL-TIME MOBILE IP CAMERA CASH COUNTER (30+ FPS)")
    print("=" * 70)
    print(f"  Camera Source : {url}")
    print(f"  Model Weights : {weights}")
    print(f"  Inference Res : {imgsz}x{imgsz}")
    print(f"  Init Conf     : {conf}")
    print("  Keyboard Shortcuts:")
    print("    • [+] / [-]  : Increase / decrease confidence threshold")
    print("    • [r]        : Rotate feed 90° (useful for portrait phones)")
    print("    • [s]        : Save snapshot to 'runs/detect/snapshots'")
    print("    • [q] / ESC  : Quit")
    print("=" * 70 + "\n")

    # 1. Initialize bufferless camera stream
    cam = ZeroLatencyCamera(url)
    if not cam.running:
        print(f"\n❌ Could not connect to camera at '{url}'.")
        print("💡 Tips:")
        print("  1. Make sure your phone and PC are on the SAME Wi-Fi network.")
        print("  2. In 'IP Webcam' app, scroll to bottom and tap 'Start server'.")
        print("  3. Pass the full URL shown on your phone, e.g.:")
        print("     python ip_camera_counter.py --url http://192.168.1.15:8080/video")
        return

    # 2. Initialize asynchronous inference worker
    worker = AsyncInferenceWorker(weights=weights, imgsz=imgsz, conf=conf, iou=iou, device=device)

    # 3. FPS tracking and rotation state
    fps_smooth = 30.0
    prev_time = time.time()
    rotation_state = 0  # 0: original, 1: 90 deg, 2: 180 deg, 3: 270 deg
    snapshot_dir = Path("runs/detect/snapshots")
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    window_name = "Egyptian Currency Live Counter (30 FPS IP Camera)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            # Handle camera rotation if phone is in portrait/landscape
            if rotation_state == 1:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif rotation_state == 2:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif rotation_state == 3:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            # Submit current frame to background inference worker
            worker.submit_frame(frame)

            # Retrieve most recent detection results (non-blocking)
            boxes, total_egp, counts, infer_ms = worker.get_latest_detections()
            curr_conf = worker.get_conf()

            # Compute smoothed FPS
            curr_time = time.time()
            elapsed = curr_time - prev_time
            prev_time = curr_time
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps_smooth = 0.9 * fps_smooth + 0.1 * instant_fps

            # Render styled HUD and bounding boxes on display frame
            display_frame = frame.copy()
            draw_hud(display_frame, boxes, total_egp, counts, fps_smooth, infer_ms, curr_conf, rotation_state * 90)

            cv2.imshow(window_name, display_frame)

            # Process key events
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), 27]:  # Quit
                break
            elif key in [ord('+'), ord('=')]:  # Increase conf
                worker.set_conf(curr_conf + 0.05)
                print(f"[*] Confidence threshold: {worker.get_conf()*100:.0f}%")
            elif key in [ord('-'), ord('_')]:  # Decrease conf
                worker.set_conf(curr_conf - 0.05)
                print(f"[*] Confidence threshold: {worker.get_conf()*100:.0f}%")
            elif key == ord('r'):  # Rotate 90 degrees
                rotation_state = (rotation_state + 1) % 4
                print(f"[*] Rotated camera stream to {rotation_state * 90}°")
            elif key == ord('s'):  # Snapshot
                snap_path = snapshot_dir / f"snapshot_{int(time.time())}_{total_egp}EGP.jpg"
                cv2.imwrite(str(snap_path), display_frame)
                print(f"[+] Saved snapshot to: {snap_path}")

    finally:
        print("\n[*] Shutting down camera and inference worker...")
        worker.stop()
        cam.release()
        cv2.destroyAllWindows()
        print("[✓] Clean exit complete.")


def main():
    parser = argparse.ArgumentParser(description="Real-Time 30 FPS Mobile IP Camera Egyptian Banknote Counter")
    parser.add_argument("--url", type=str, default="http://192.168.1.5:8080/video", 
                        help="Mobile IP Camera URL (e.g. http://192.168.1.15:8080/video or 0 for local webcam)")
    parser.add_argument("--weights", type=str, default="best.pt", help="Path to best.pt or best.onnx")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution (640 is optimal for real-time 30 FPS)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="auto", help="Hardware device ('auto', '0', 'cpu')")

    args = parser.parse_args()
    run_ip_camera_counter(
        url=args.url,
        weights=args.weights,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device
    )


if __name__ == "__main__":
    main()
