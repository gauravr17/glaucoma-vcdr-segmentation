"""Download and extract PAPILA (figshare) and RIM-ONE DL (Google Drive links from the official repo).

  python -m src.prep.download
"""
from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.common import load_config

SOURCES = {
    "PAPILA.zip": "https://ndownloader.figshare.com/files/35013982",
    "rimone_images.zip": "https://drive.usercontent.google.com/download?id=1teYi_smpLiNZNJcTWdxXgKKLW2fkUQr4&export=download&confirm=t",
    "rimone_segs.zip": "https://drive.usercontent.google.com/download?id=1eb1V9V65TuwFNYmYsIzgdAgdWyD6o7bG&export=download&confirm=t",
}


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print("exists:", dst.name)
        return
    print("downloading", dst.name)
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def main():
    raw: Path = load_config()["paths"]["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        fetch(url, raw / name)
    if not (raw / "papila" / "PAPILA").exists():
        with zipfile.ZipFile(raw / "PAPILA.zip") as z:
            z.extractall(raw / "papila")
        inner = next(p for p in (raw / "papila").iterdir() if p.is_dir() and p.name.startswith("PapilaDB"))
        inner.rename(raw / "papila" / "PAPILA")
    if not (raw / "RIM-ONE_DL_images").exists():
        with zipfile.ZipFile(raw / "rimone_images.zip") as z:
            z.extractall(raw)
    if not (raw / "rimone_segs").exists():
        with zipfile.ZipFile(raw / "rimone_segs.zip") as z:
            z.extractall(raw / "rimone_segs")
    print("done:", raw)


if __name__ == "__main__":
    main()
