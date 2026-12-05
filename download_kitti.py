"""Download and extract real-world KITTI Raw Data sequences (RGB camera + OXTS telemetry)."""

import argparse
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_DRIVES = [
    ("2011_09_26", "0048"),
    ("2011_09_26", "0052"),
    ("2011_09_26", "0002"),
    ("2011_09_26", "0001"),
    ("2011_09_26", "0005"),
    ("2011_09_26", "0013"),
]


def _extract_kitti_zip(zip_path: Path, output_dir: Path) -> int:
    """Selectively extracts only RGB camera frames (image_02) and OXTS telemetry, guarding against zip-slip."""
    extracted_imgs = 0
    out_root = output_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            # Skip LiDAR point clouds and grayscale cameras to keep disk footprint small
            is_img = "/image_02/data/" in member and member.endswith(".png")
            is_oxts = "/oxts/" in member and (member.endswith(".txt") or member.endswith("dataformat.txt"))
            if not (is_img or is_oxts):
                continue
            # Prevent path-traversal (zip-slip) attacks outside output_dir
            dest = (out_root / member).resolve()
            if not dest.is_relative_to(out_root):
                raise ValueError(f"Unsafe zip member path detected: {member}")
            zf.extract(member, output_dir)
            if is_img:
                extracted_imgs += 1
    return extracted_imgs


def download_and_extract_drive(date_str: str, drive_id: str, output_dir: Path) -> int:
    """Downloads a synced KITTI raw drive zip and extracts only image_02 and oxts."""
    drive_name = f"{date_str}_drive_{drive_id}_sync"
    target_drive_dir = output_dir / date_str / drive_name
    existing_imgs = list((target_drive_dir / "image_02" / "data").glob("*.png"))
    existing_oxts = list((target_drive_dir / "oxts" / "data").glob("*.txt"))
    if existing_imgs and len(existing_imgs) == len(existing_oxts):
        print(f"[SKIP] {drive_name} already extracted ({len(existing_imgs)} frames).", flush=True)
        return len(existing_imgs)

    url = (
        f"https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
        f"{date_str}_drive_{drive_id}/{drive_name}.zip"
    )
    print(f"[DOWNLOAD] {drive_name} from {url} ...", flush=True)

    temp_root = Path(tempfile.gettempdir())
    fd, tmp_zip_path = tempfile.mkstemp(prefix=f"{drive_name}_", suffix=".zip", dir=str(temp_root))
    os.close(fd)
    try:
        curl_exe = shutil.which("curl.exe") or shutil.which("curl")
        if curl_exe:
            subprocess.run(
                [curl_exe, "-L", "-f", "-s", "-S", "--connect-timeout", "15", "-o", tmp_zip_path, url],
                check=True,
            )
        else:
            urllib.request.urlretrieve(url, tmp_zip_path)

        extracted_imgs = _extract_kitti_zip(Path(tmp_zip_path), output_dir)
        print(f"[OK] Extracted {extracted_imgs} RGB+OXTS frames for {drive_name}.", flush=True)
        return extracted_imgs
    finally:
        if os.path.exists(tmp_zip_path):
            os.remove(tmp_zip_path)


def main():
    parser = argparse.ArgumentParser(description="Download real KITTI raw sequences.")
    parser.add_argument("--out", default="kitti_data", help="Destination directory for extracted sequences.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for date_str, drive_id in DEFAULT_DRIVES:
        total += download_and_extract_drive(date_str, drive_id, out_dir)
    print(f"[DONE] Total real-world KITTI frames available: {total}", flush=True)


if __name__ == "__main__":
    main()
