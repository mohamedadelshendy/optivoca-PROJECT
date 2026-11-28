"""
Background Fetcher & Generator for Synthetic Currency Pipeline.
Supports:
1. Direct open web fetching (Picsum / Public Domain) - NO API key required.
2. Official Unsplash API (when UNSPLASH_ACCESS_KEY or --unsplash-key is provided).
3. Procedural realistic surface textures (wood, marble, fabric, concrete) for offline resilience.
"""

import os
import sys
import time
import random
import argparse
import requests
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm


def fetch_from_picsum(output_dir: str, count: int, width: int = 1280, height: int = 1280):
    """
    Downloads diverse, high-resolution real-world images from Lorem Picsum.
    No API key required; perfect for immediate background synthesis.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Downloading {count} high-resolution backgrounds ({width}x{height}) via open web endpoints...")
    
    success = 0
    # Use randomized seeds to ensure maximum visual diversity
    seeds = [random.randint(1000, 999999) for _ in range(count)]
    
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SyntheticMoneyEngine/1.0"
    })
    
    for i, seed in enumerate(tqdm(seeds, desc="Fetching Backgrounds")):
        file_path = os.path.join(output_dir, f"bg_web_{seed}_{i:04d}.jpg")
        if os.path.exists(file_path):
            success += 1
            continue
            
        url = f"https://picsum.photos/seed/{seed}/{width}/{height}"
        try:
            resp = session.get(url, timeout=12)
            if resp.status_code == 200 and len(resp.content) > 10000:
                # Validate image integrity
                arr = np.frombuffer(resp.content, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None and img.shape[0] >= 300 and img.shape[1] >= 300:
                    with open(file_path, "wb") as f:
                        f.write(resp.content)
                    success += 1
            else:
                time.sleep(0.5)
        except Exception as e:
            # Gentle retry pause
            time.sleep(0.5)
            
    print(f"[+] Successfully saved {success} backgrounds to '{output_dir}'.")
    return success


def fetch_from_unsplash(access_key: str, output_dir: str, count: int, width: int = 1280, height: int = 1280):
    """
    Downloads targeted surfaces using Unsplash API.
    Requires an Unsplash Access Key.
    """
    os.makedirs(output_dir, exist_ok=True)
    queries = [
        "wooden table", "desk surface", "marble countertop", 
        "cash counter", "fabric texture", "concrete pavement", 
        "living room table", "office desk", "tablecloth"
    ]
    
    headers = {"Authorization": f"Client-ID {access_key}"}
    per_page = 30
    downloaded = 0
    
    print(f"[*] Fetching backgrounds from Unsplash API for {len(queries)} surface queries...")
    for query in queries:
        if downloaded >= count:
            break
        page = 1
        while downloaded < count:
            url = f"https://api.unsplash.com/search/photos?query={query}&per_page={per_page}&page={page}&orientation=squarish"
            try:
                r = requests.get(url, headers=headers, timeout=10)
                if r.status_code != 200:
                    print(f"[-] Unsplash API error ({r.status_code}): {r.text[:100]}")
                    break
                data = r.json()
                results = data.get("results", [])
                if not results:
                    break
                
                for photo in results:
                    if downloaded >= count:
                        break
                    photo_id = photo.get("id")
                    img_url = photo["urls"].get("regular", photo["urls"].get("raw"))
                    img_data = requests.get(img_url, timeout=15).content
                    out_path = os.path.join(output_dir, f"bg_unsplash_{photo_id}.jpg")
                    with open(out_path, "wb") as f:
                        f.write(img_data)
                    downloaded += 1
                page += 1
            except Exception as e:
                print(f"[-] Unsplash fetch error: {e}")
                break
                
    print(f"[+] Unsplash fetched {downloaded} images.")
    return downloaded


def generate_procedural_textures(output_dir: str, count: int = 25, width: int = 1280, height: int = 1280):
    """
    Generates photorealistic procedural textures (wood, marble, granite, fabric, pavement).
    Acts as an offline fail-safe and enhances background domain variety.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Generating {count} procedural realistic textures ({width}x{height})...")
    
    for i in range(count):
        tex_type = random.choice(["wood", "marble", "fabric", "granite", "pavement"])
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        
        if tex_type == "wood":
            # Procedural wood grain with directional frequency and ring curvature
            y, x = np.ogrid[:height, :width]
            scale = random.uniform(0.015, 0.035)
            rings = np.sin(x * scale + 3.0 * np.sin(y * 0.005))
            noise = np.random.normal(0, 0.15, (height, width))
            grain = ((rings + noise) * 0.5 + 0.5)
            grain = np.clip(grain, 0, 1)
            
            # Base wood tones (warm oak, walnut, pine)
            base_color = random.choice([
                np.array([45, 90, 160]),   # Oak BGR
                np.array([25, 50, 100]),   # Dark Walnut BGR
                np.array([70, 130, 200]),  # Pine BGR
            ])
            wood = grain[:, :, None] * base_color + (1 - grain[:, :, None]) * (base_color * 0.6)
            canvas = np.clip(wood, 0, 255).astype(np.uint8)
            
        elif tex_type == "marble":
            # Multi-octave turbulent noise for marble veins
            noise = np.zeros((height, width), dtype=np.float32)
            for octave in [1, 2, 4, 8, 16]:
                sub_h, sub_w = max(4, height // octave), max(4, width // octave)
                sub_noise = np.random.uniform(-1, 1, (sub_h, sub_w)).astype(np.float32)
                sub_resized = cv2.resize(sub_noise, (width, height), interpolation=cv2.INTER_CUBIC)
                noise += sub_resized / octave
                
            x = np.arange(width)[None, :]
            marble_val = np.sin(x * 0.008 + noise * 4.0)
            marble_val = (marble_val + 1.0) * 0.5
            
            # Marble color palette (white carrara, gray, green marble)
            c1 = np.array([245, 245, 245], dtype=np.float32)
            c2 = np.array([120, 130, 135], dtype=np.float32)
            marble = marble_val[:, :, None] * c1 + (1 - marble_val[:, :, None]) * c2
            canvas = np.clip(marble, 0, 255).astype(np.uint8)
            
        elif tex_type == "fabric":
            # Cross-hatched thread frequency pattern
            y, x = np.ogrid[:height, :width]
            fx = (np.sin(x * 0.5) + 1.0) * 0.5
            fy = (np.sin(y * 0.5) + 1.0) * 0.5
            fabric = (fx * 0.5 + fy * 0.5)
            noise = np.random.normal(0, 0.08, (height, width))
            fabric = np.clip(fabric + noise, 0, 1)
            
            base_col = np.array([random.randint(60, 200), random.randint(60, 200), random.randint(60, 200)])
            canvas = np.clip(fabric[:, :, None] * base_col, 0, 255).astype(np.uint8)
            
        elif tex_type in ["granite", "pavement"]:
            # High-frequency speckled multi-scale noise
            base = np.random.randint(110, 170, (height, width), dtype=np.uint8)
            noise1 = np.random.randint(-40, 40, (height, width), dtype=np.int16)
            noise2 = np.random.randint(-25, 25, (height, width), dtype=np.int16)
            noise2 = cv2.GaussianBlur(noise2.astype(np.float32), (9, 9), 0)
            combined = np.clip(base + noise1 + noise2, 0, 255).astype(np.uint8)
            canvas = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
            
        out_path = os.path.join(output_dir, f"bg_procedural_{tex_type}_{i:03d}.jpg")
        cv2.imwrite(out_path, canvas)
        
    print(f"[+] Procedural generation complete: {count} textures saved.")


def main():
    parser = argparse.ArgumentParser(description="Download & generate diverse backgrounds for banknote synthesis.")
    parser.add_argument("--count", type=int, default=100, help="Target number of background images (default: 100)")
    parser.add_argument("--width", type=int, default=1280, help="Target background width (default: 1280)")
    parser.add_argument("--height", type=int, default=1280, help="Target background height (default: 1280)")
    parser.add_argument("--output-dir", type=str, default="backgrounds", help="Output directory (default: backgrounds)")
    parser.add_argument("--unsplash-key", type=str, default=os.getenv("UNSPLASH_ACCESS_KEY", ""), help="Unsplash API Access Key")
    parser.add_argument("--include-procedural", action="store_true", default=True, help="Include procedural textures")
    
    args = parser.parse_args()
    
    total = 0
    if args.unsplash_key:
        print("[*] Detected Unsplash API key. Querying Unsplash...")
        total += fetch_from_unsplash(args.unsplash_key, args.output_dir, args.count, args.width, args.height)
    
    # Always ensure we have enough backgrounds via Picsum open web endpoint
    remaining = max(0, args.count - total)
    if remaining > 0:
        total += fetch_from_picsum(args.output_dir, remaining, args.width, args.height)
        
    if args.include_procedural:
        generate_procedural_textures(args.output_dir, count=25, width=args.width, height=args.height)
        
    # Count total files in directory
    actual_count = len([f for f in os.listdir(args.output_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    print(f"\n[DONE] Background pool ready! Total usable backgrounds: {actual_count} in '{args.output_dir}'.")


if __name__ == "__main__":
    main()
