"""Download the Lending Club Loan Granting Model Dataset from Zenodo."""

import urllib.request
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path


def main() -> None:
    cfg = load_config()
    url = cfg["data"]["dataset_url"]
    dest = resolve_path(cfg["paths"]["raw_data"])
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"Dataset already exists at {dest} ({dest.stat().st_size / 1e6:.1f} MB).")
        return

    print(f"Downloading dataset from {url}")
    print(f"Destination: {dest}")
    urllib.request.urlretrieve(url, dest)
    print(f"Download complete ({dest.stat().st_size / 1e6:.1f} MB).")


if __name__ == "__main__":
    main()
