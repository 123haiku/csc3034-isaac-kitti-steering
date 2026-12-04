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
    extracted_imgs = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if "/image_02/data/" in member and member.endswith(".png"):
                zf.extract(member, output_dir)
                extracted_imgs += 1
            elif "/oxts/" in member and (member.endswith(".txt") or member.endswith("dataformat.txt")):
                zf.extract(member, output_dir)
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

    temp_root = Path("D:/") if Path("D:/").exists() else Path(tempfile.gettempdir())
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

    # Extract pre-downloaded drive 0048 if present on D:\
    pre_0048 = Path("D:/kitti_0048.zip")
    if pre_0048.exists():
        drive_dir = out_dir / "2011_09_26" / "2011_09_26_drive_0048_sync"
        if not list((drive_dir / "image_02" / "data").glob("*.png")):
            n = _extract_kitti_zip(pre_0048, out_dir)
            print(f"[OK] Extracted {n} frames from {pre_0048}.", flush=True)
        pre_0048.unlink()

    total = 0
    for date_str, drive_id in DEFAULT_DRIVES:
        total += download_and_extract_drive(date_str, drive_id, out_dir)
    print(f"[DONE] Total real-world KITTI frames available: {total}", flush=True)


if __name__ == "__main__":
    main()
