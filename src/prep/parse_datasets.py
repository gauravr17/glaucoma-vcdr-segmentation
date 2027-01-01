"""Parse raw datasets into a single manifest with full-resolution binary masks.

PAPILA  : contours -> masks (expert 1 and expert 2), labels from clinical xlsx
          Diagnosis codes: 0 = healthy, 1 = glaucoma, 2 = suspect
RIM-ONE DL: PNG reference masks, labels from folder (glaucoma / normal), hospital from prefix r1/r2/r3

Output: data/processed/manifest.csv and data/processed/<source>/masks/*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.common import imread_rgb, imwrite, load_config

DIAG = {0: "healthy", 1: "glaucoma", 2: "suspect"}


def contour_mask(txt: Path, shape: tuple[int, int]) -> np.ndarray:
    c = np.loadtxt(txt)  # columns: x, y
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(c).astype(np.int32).reshape(-1, 1, 2)], 1)
    return mask


def read_papila_clinical(xlsx: Path) -> pd.DataFrame:
    """Sheet layout: row 0 = group headers, row 1 = column names, row 2 = 'ID', then one row per patient."""
    raw = pd.read_excel(xlsx, header=None)
    names = ["ID"] + [str(c).strip() for c in raw.iloc[1, 1:]]
    df = raw.iloc[2:].copy()
    df.columns = names
    df = df[df["ID"].astype(str).str.startswith("#")].copy()
    df["patient_id"] = df["ID"].astype(str).str.replace("#", "").astype(int)
    # IOP: prefer pneumatic, fall back to Perkins
    df["IOP"] = pd.to_numeric(df.get("Pneumatic"), errors="coerce").fillna(pd.to_numeric(df.get("Perkins"), errors="coerce"))
    return df.reset_index(drop=True)


def parse_papila(raw: Path, out: Path) -> list[dict]:
    root = raw / "papila" / "PAPILA"
    rows = []
    for eye, fname in (("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")):
        df = read_papila_clinical(root / "ClinicalData" / fname)
        diag_col = next(c for c in df.columns if c.lower().startswith("diagnosis"))
        for _, r in df.iterrows():
            pid = int(r["patient_id"])
            iid = f"RET{pid:03d}{eye}"
            img_path = root / "FundusImages" / f"{iid}.jpg"
            if not img_path.exists():
                continue
            d = int(r[diag_col])
            extra = {}
            for key in ("Age", "Gender", "IOP", "dioptre_1", "Pachymetry", "Axial_Length"):
                if key in df.columns:
                    extra[key.lower()] = pd.to_numeric(r[key], errors="coerce")
            rows.append(dict(id=iid, source="papila", image=str(img_path), patient_id=f"papila_{pid}",
                             eye=eye, diagnosis=DIAG[d], label={0: 0, 1: 1, 2: -1}[d], site="papila", **extra))

    for row in tqdm(rows, desc="papila masks"):
        h, w = imread_rgb(row["image"]).shape[:2]
        for exp in (1, 2):
            for s in ("disc", "cup"):
                txt = root / "ExpertsSegmentations" / "Contours" / f"{row['id']}_{s}_exp{exp}.txt"
                key = f"{s}_mask" + ("" if exp == 1 else "2")
                if txt.exists():
                    p = out / "papila" / "masks" / f"{row['id']}_{s}_exp{exp}.png"
                    imwrite(p, contour_mask(txt, (h, w)) * 255)
                    row[key] = str(p)
                else:
                    row[key] = ""
    return rows


def parse_rimone(raw: Path, out: Path) -> list[dict]:
    img_root = raw / "RIM-ONE_DL_images" / "partitioned_by_hospital"
    seg_root = raw / "rimone_segs" / "RIM-ONE_DL_reference_segmentations"
    if not img_root.exists():
        return []
    # r1/r2/r3 prefixes are the original RIM-ONE releases, not hospitals. In the by-hospital partition
    # the training set is HUC (Tenerife) and the test set is HUMS + HCSC (Zaragoza, Madrid).
    hospital = {"training_set": "HUC", "test_set": "HUMS+HCSC"}
    rows = []
    for img_path in sorted(img_root.rglob("*.png")):
        cls = img_path.parent.name  # glaucoma / normal
        part = img_path.parent.parent.name
        iid = img_path.stem
        row = dict(id=f"rimone_{iid}", source="rimone", image=str(img_path), patient_id=f"rimone_{iid}",
                   eye="", diagnosis="glaucoma" if cls == "glaucoma" else "healthy",
                   label=1 if cls == "glaucoma" else 0, site=hospital[part],
                   rimone_partition=part)
        for s, tag in (("disc", "Disc"), ("cup", "Cup")):
            cands = sorted((seg_root / cls).glob(f"{iid}-*-{tag}-*.png"))
            if cands:
                m = cv2.imread(str(cands[0]), cv2.IMREAD_GRAYSCALE)
                p = out / "rimone" / "masks" / f"{iid}_{s}.png"
                imwrite(p, ((m > 127).astype(np.uint8) * 255))
                row[f"{s}_mask"] = str(p)
            else:
                row[f"{s}_mask"] = ""
        row["disc_mask2"] = row["cup_mask2"] = ""
        rows.append(row)
    return rows


def parse_refuge(raw: Path, out: Path) -> list[dict]:
    """Optional REFUGE parser if data/raw/refuge/ is present.

    REFUGE ground-truth BMP/PNG masks encode: 0 = optic cup, 128 = optic rim (disc minus cup), 255 = background.
    Glaucoma filenames start with 'g' or sit inside a 'Glaucoma' folder; non-glaucoma start with 'n' / 'Non-Glaucoma'.
    """
    root = raw / "refuge"
    if not root.exists():
        return []
    mask_map = {p.stem.lower(): p for p in root.rglob("*") if p.suffix.lower() in (".bmp", ".png") and "mask" in str(p).lower() or p.suffix.lower() == ".bmp"}
    rows = []
    for img_path in sorted(root.rglob("*.jpg")):
        stem = img_path.stem
        mp = mask_map.get(stem.lower())
        if mp is None:
            continue
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        disc = (m < 200).astype(np.uint8) * 255
        cup = (m < 64).astype(np.uint8) * 255
        dp = out / "refuge" / "masks" / f"{stem}_disc.png"
        cp = out / "refuge" / "masks" / f"{stem}_cup.png"
        imwrite(dp, disc)
        imwrite(cp, cup)
        is_glauc = stem.lower().startswith("g") or ("glaucoma" in str(img_path.parent).lower() and "non" not in str(img_path.parent).lower())
        rows.append(dict(id=f"refuge_{stem}", source="refuge", image=str(img_path), patient_id=f"refuge_{stem}",
                         eye="", diagnosis="glaucoma" if is_glauc else "healthy",
                         label=1 if is_glauc else 0, site="refuge",
                         disc_mask=str(dp), cup_mask=str(cp), disc_mask2="", cup_mask2=""))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    raw, out = cfg["paths"]["raw"], cfg["paths"]["processed"]
    rows = parse_papila(raw, out) + parse_rimone(raw, out) + parse_refuge(raw, out)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "manifest_raw.csv", index=False)
    print(df.groupby(["source", "diagnosis"]).size())


if __name__ == "__main__":
    main()
