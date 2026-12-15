"""Download and extract the ESC-50 dataset (Piczak, 2015) into data/.

Source: https://github.com/karolpiczak/ESC-50  (CC BY-NC 3.0)
Usage:  uv run python -m esc50_sound.download
"""

import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ESC_DIR = DATA_DIR / "ESC-50-master"


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc="ESC-50") as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def main() -> None:
    if (ESC_DIR / "meta" / "esc50.csv").exists():
        print(f"ESC-50 already present at {ESC_DIR}")
        return
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "esc50.zip"
    if not zip_path.exists():
        download(URL, zip_path)
    print("Extracting...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    zip_path.unlink()
    n = len(list((ESC_DIR / "audio").glob("*.wav")))
    print(f"Done: {n} clips in {ESC_DIR / 'audio'}")


if __name__ == "__main__":
    main()
