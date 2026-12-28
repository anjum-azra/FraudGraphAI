"""Dataset download helper and checksum verifier for PaySim (ealaxi/paysim1)."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import zipfile
from pathlib import Path

import requests

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.data.schema import load_data_config  # noqa: E402


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def print_manual_instructions(target_path: Path, source_url: str) -> None:
    """Print clear manual download instructions when Kaggle credentials are unavailable."""
    print("\n=== Manual PaySim Dataset Download Instructions ===")
    print(f"1. Open Kaggle dataset page: {source_url}")
    print("2. Sign in to Kaggle and download the dataset archive (paysim1.zip).")
    print(f"3. Extract the CSV file to: {target_path.resolve()}")
    print("4. Verify it exists in PowerShell:")
    print(f"   Get-Item '{target_path}'")
    print("5. Alternatively, place your Kaggle API token at:")
    print(f"   {Path.home() / '.kaggle' / 'kaggle.json'}")
    print("   or set $env:KAGGLE_USERNAME and $env:KAGGLE_KEY and re-run this script.")


def try_kaggle_api_download(kaggle_slug: str, raw_dir: Path, expected_filename: str) -> Path | None:
    """Attempt download via official Kaggle API if credentials exist."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")

    if not username and not key and kaggle_json.exists():
        import json

        creds = json.loads(kaggle_json.read_text(encoding="utf-8"))
        username = creds.get("username")
        key = creds.get("key")

    if not (username and key):
        return None

    url = f"https://www.kaggle.com/api/v1/datasets/download/{kaggle_slug}"
    zip_path = raw_dir / "paysim1.zip"
    print(f"Downloading {kaggle_slug} via Kaggle API...")
    with requests.get(url, auth=(username, key), stream=True, timeout=60) as resp:
        if resp.status_code != 200:
            print(f"Kaggle API returned HTTP {resp.status_code}.", file=sys.stderr)
            return None
        with zip_path.open("wb") as out:
            shutil.copyfileobj(resp.raw, out)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    zip_path.unlink(missing_ok=True)

    target = raw_dir / expected_filename
    if target.exists():
        return target
    csv_files = list(raw_dir.glob("*.csv"))
    return csv_files[0] if csv_files else None


def main(argv: list[str] | None = None) -> int:
    """Check dataset availability or download PaySim CSV with checksum reporting."""
    parser = argparse.ArgumentParser(description="Download or verify the PaySim raw CSV dataset.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument("--check-only", action="store_true", help="Only check local presence")
    args = parser.parse_args(argv)

    cfg = load_data_config(args.config)
    ds_cfg = cfg["dataset"]
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = raw_dir / ds_cfg["expected_filename"]

    if target_path.exists():
        sha256 = compute_sha256(target_path)
        size_mb = round(target_path.stat().st_size / (1024 * 1024), 2)
        print(f"Dataset found: {target_path} ({size_mb} MB)")
        print(f"SHA-256: {sha256}")
        return 0

    if not args.check_only:
        downloaded = try_kaggle_api_download(
            ds_cfg["kaggle_slug"], raw_dir, ds_cfg["expected_filename"]
        )
        if downloaded and downloaded.exists():
            sha256 = compute_sha256(downloaded)
            print(f"Downloaded dataset to: {downloaded}")
            print(f"SHA-256: {sha256}")
            return 0

    print(
        f"PaySim CSV not found at '{target_path}' and Kaggle API credentials are unavailable.",
        file=sys.stderr,
    )
    print_manual_instructions(target_path, ds_cfg["source_url"])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
