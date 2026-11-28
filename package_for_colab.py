"""
Package scripts, assets, or pre-generated dataset into ready-to-upload ZIP archives for Google Colab.
"""

import os
import sys
import zipfile
import argparse
from pathlib import Path
from tqdm import tqdm


def create_lightweight_bundle(output_zip: str = "egyptian_banknotes_bundle.zip"):
    """
    Creates a lightweight bundle (~15 MB) containing:
    - isolated banknote PNGs (egyptian banknotes/)
    - generation scripts
    - training scripts
    - requirements
    This allows uploading in 5 seconds to Colab and generating 2000 images directly on Colab's fast CPU!
    """
    files_to_include = [
        "requirements.txt",
        "download_backgrounds.py",
        "generate_dataset.py",
        "train_yolo.py",
        "train_colab.py",
        "train_kaggle.py",
        "infer.py",
        "visualize_dataset.py",
        "README.md",
        "Egyptian_Banknotes_YOLO_Colab.ipynb",
        "Egyptian_Banknotes_YOLO_Kaggle.ipynb"
    ]
    
    banknotes_dir = "egyptian banknotes"
    if not os.path.exists(banknotes_dir):
        print(f"[-] '{banknotes_dir}' directory not found!")
        return

    print(f"[*] Creating lightweight Colab bundle: '{output_zip}'...")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add root files
        for f in files_to_include:
            if os.path.exists(f):
                zf.write(f, arcname=f)
                print(f"    Added: {f}")
                
        # Add banknote PNGs
        for f in os.listdir(banknotes_dir):
            if f.lower().endswith(".png"):
                full_path = os.path.join(banknotes_dir, f)
                arc_name = os.path.join("egyptian banknotes", f)
                zf.write(full_path, arcname=arc_name)
                print(f"    Added: {arc_name}")
                
    size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print(f"\n[+] Lightweight bundle created: '{output_zip}' ({size_mb:.2f} MB).")
    print("    Upload this directly to Google Colab in seconds!")


def create_dataset_archive(dataset_dir: str = "datasets/egyptian_currency", output_zip: str = "egyptian_currency_dataset.zip"):
    """
    Creates a complete archive of the pre-generated 2000-image dataset (~1.2 GB).
    """
    if not os.path.exists(dataset_dir):
        print(f"[-] Dataset directory '{dataset_dir}' does not exist. Run generate_dataset.py first.")
        return

    all_files = []
    for root, dirs, files in os.walk(dataset_dir):
        for f in files:
            all_files.append(os.path.join(root, f))

    print(f"[*] Packaging {len(all_files)} dataset files into '{output_zip}'...")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in tqdm(all_files, desc="Compressing Dataset"):
            arcname = os.path.relpath(f, start=Path(dataset_dir).parent)
            zf.write(f, arcname=arcname)

    size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print(f"\n[+] Full dataset archive created: '{output_zip}' ({size_mb:.2f} MB).")


def main():
    parser = argparse.ArgumentParser(description="Package project for Google Colab.")
    parser.add_argument("--bundle-only", action="store_true", help="Only build lightweight 15MB bundle")
    parser.add_argument("--dataset-only", action="store_true", help="Only build pre-generated dataset zip")
    
    args = parser.parse_args()
    
    if args.bundle_only:
        create_lightweight_bundle()
    elif args.dataset_only:
        create_dataset_archive()
    else:
        # Default: create lightweight bundle (fastest for user)
        create_lightweight_bundle()
        print("\nTip: To also compress the full 1.2GB pre-generated dataset into a zip, run:")
        print("     python package_for_colab.py --dataset-only\n")


if __name__ == "__main__":
    main()
