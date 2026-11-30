# runs everything and puts it all into a .csv file
import requests
import os
import sys
from pathlib import Path
import pandas as pd

import api.api as api
import api.airquality as aq
import base_and_object_detection.base as base
import base_and_object_detection.OD as OD

# Configuration
IMAGE_ROOT = Path("data/image/cctv_images")
CCTV_INFO_CSV = Path("data/raw/cctv_info.csv")
PATH_CARCOUNTS = Path("data/processed/Carcounts.csv")

# Google Drive download link - UPDATE THIS with your actual Google Drive link
CCTV_IMAGES_DRIVE_URL = "https://drive.google.com/drive/folders/YOUR_GOOGLE_DRIVE_FOLDER_ID_HERE"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        done, next_report = 0, 0.1
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and done / total >= next_report:
                    print(f"[de] downloading {dest.name}: {done / total:.0%}")
                    next_report += 0.1
    os.replace(tmp, dest)


def check_cctv_images() -> bool:
    """Check if CCTV images directory exists and has camera subdirectories with images.
    Returns True if data is present, False if missing (with instructions printed)."""
    if not IMAGE_ROOT.exists():
        _print_missing_images_error()
        return False

    # Check for at least some camera folders with images
    camera_dirs = [d for d in IMAGE_ROOT.iterdir() if d.is_dir()]
    if not camera_dirs:
        print(f"[de] ERROR: {IMAGE_ROOT} exists but contains no camera subdirectories.")
        _print_missing_images_error()
        return False

    # Quick check: at least one camera has some images
    total_images = sum(len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))) for d in camera_dirs)
    if total_images == 0:
        print(f"[de] ERROR: Camera directories exist but contain no image files.")
        _print_missing_images_error()
        return False

    print(f"[de] Found CCTV images: {len(camera_dirs)} cameras, {total_images} images in {IMAGE_ROOT}")
    return True


def _print_missing_images_error() -> None:
    """Print user-friendly instructions for downloading CCTV images from Google Drive."""
    print("\n" + "=" * 70)
    print("CCTV IMAGES NOT FOUND")
    print("=" * 70)
    print(f"Expected location: {IMAGE_ROOT.resolve()}")
    print()
    print("The CCTV frame images are required for vehicle detection (YOLOv8).")
    print("They are NOT included in the repo due to size (~several GB).")
    print()
    print("⚠  IMPORTANT: The download is ~1.5 GB and comes as a ZIP file.")
    print("   You MUST unzip it after downloading.")
    print()
    print("TO FIX:")
    print(f"  1. Download the ZIP from Google Drive:")
    print(f"     {CCTV_IMAGES_DRIVE_URL}")
    print()
    print(f"  2. UNZIP the downloaded file.")
    print()
    print(f"  3. Place the extracted folder structure exactly as:")
    print(f"     {IMAGE_ROOT}/")
    print(f"       141/")
    print(f"         141_<location>_20260825_060123.jpg")
    print(f"         141_<location>_20260825_061123.jpg")
    print(f"         ...")
    print(f"       142/")
    print(f"         ...")
    print(f"       (one subfolder per camera_id)")
    print()
    print("  The folder names must match the camera_id values in")
    print(f"  {CCTV_INFO_CSV} (e.g., 141, 142, etc.)")
    print()
    print("  After placing the images, re-run this script.")
    print("=" * 70 + "\n")


def check_and_create_carcsv(base_df: pd.DataFrame, run_detection: bool = False) -> None:
    if PATH_CARCOUNTS.exists():
        print("[de] Carcounts.csv already exists, skipping.")
        return
    if run_detection:
        print("[de] Running car detection to create Carcounts.csv...")
        cars = OD.CarsDetection_df(base_df)
        cars.to_csv(PATH_CARCOUNTS, index=False)
    else:
        print("[de] Downloading pre-computed Carcounts.csv...")
        _download("https://github.com/5frx/dsde-project/releases/download/processed_data/Carcounts.csv", PATH_CARCOUNTS)


def main() -> None:
    # 0. Verify CCTV images are present before doing anything
    if not check_cctv_images():
        sys.exit(1)

    # 1. Build base dataframe (reads cctv_info.csv + image metadata)
    base_df = base.create_df()

    # 2. Get or create vehicle counts
    check_and_create_carcsv(base_df, run_detection=False)

    # 3. Enrich with weather, PM2.5, POI
    df = api.make_df(base_df)

    # 4. Merge vehicle counts
    od_df = pd.read_csv(PATH_CARCOUNTS)
    merged = df.merge(od_df, on=["image_name", "camera_id", "latitude", "longitude", "raw_timestamp", "hourly_timestamp"], how="left")

    # 5. Save final processed dataset
    merged.to_csv("data/processed/data.csv", index=False)
    print("[de] Pipeline complete. Output: data/processed/data.csv")


if __name__ == "__main__":
    main()