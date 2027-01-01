"""Step 4 + 6: run the full pipeline on every image and write per-image predictions.

  python -m src.evaluate [--splits train val test external] [--no-refine] [--overlays 6]

Output: reports/predictions.csv with, per image:
  predicted shape features (vcdr, hcdr, acdr, rim_*), ground-truth vCDR (expert 1 and 2),
  Dice for disc and cup against expert 1 (in the final crop frame), crop method.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.cdr import crop_square, vcdr
from src.common import imread_rgb, imwrite, load_config
from src.infer import Segmenter, crop_gt, shape_features
from src.metrics import dice
from src.prep.localize import Localizer


def overlay(crop: np.ndarray, disc, cup, gt_disc=None, gt_cup=None) -> np.ndarray:
    out = crop.copy()
    for m, col, th in ((gt_disc, (255, 255, 255), 1), (gt_cup, (255, 255, 255), 1),
                       (disc, (0, 255, 0), 2), (cup, (0, 128, 255), 2)):
        if m is None:
            continue
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, col, th)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "external"])
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--weights", default="seg.pt")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    size = cfg["crop"]["size"]
    df = pd.read_csv(cfg["paths"]["processed"] / "manifest.csv")
    df = df[df.split.isin(args.splits)]
    if args.limit:
        df = df.groupby("split").head(args.limit)
    seg, loc = Segmenter(cfg, args.weights), Localizer(cfg)
    ov_dir = cfg["paths"]["reports"] / "overlays_all"
    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc="evaluate"):
        img = imread_rgb(r.image)
        if r.source == "rimone":  # already centred on the disc
            h, w = img.shape[:2]
            s = max(h, w)
            box0, how = ((h - s) // 2, (w - s) // 2, s), "full_image"
        else:
            box0, how = loc.box(img)
        res = seg.run(img, box0, refine=not args.no_refine)
        gd = cv2.imread(r.disc_mask, cv2.IMREAD_GRAYSCALE)
        gc = cv2.imread(r.cup_mask, cv2.IMREAD_GRAYSCALE)
        gd_c, gc_c = crop_gt(gd, res["box"], size), crop_gt(gc, res["box"], size)
        row = dict(id=r.id, source=r.source, site=r.site, split=r.split, diagnosis=r.diagnosis, label=r.label,
                   patient_id=r.patient_id, crop_method=how,
                   dice_disc=dice(res["disc"], gd_c), dice_cup=dice(res["cup"], gc_c),
                   vcdr_gt=vcdr(gd > 127, gc > 127), vcdr_gt_raw=vcdr(gd > 127, gc > 127, method="raw"))
        if isinstance(r.disc_mask2, str) and r.disc_mask2:
            gd2 = cv2.imread(r.disc_mask2, cv2.IMREAD_GRAYSCALE)
            gc2 = cv2.imread(r.cup_mask2, cv2.IMREAD_GRAYSCALE)
            row["vcdr_gt2"] = vcdr(gd2 > 127, gc2 > 127)
        for k in ("age", "iop"):
            if hasattr(r, k):
                row[k] = getattr(r, k)
        row.update(shape_features(res["disc"], res["cup"]))
        rows.append(row)
        if r.split in ("test", "external"):
            y0, x0, s = res["box"]
            crop = cv2.resize(crop_square(img, y0, x0, s), (size, size), interpolation=cv2.INTER_AREA)
            imwrite(ov_dir / f"{r.id}.png", overlay(crop, res["disc"], res["cup"], gd_c, gc_c))
    out = pd.DataFrame(rows)
    rep = cfg["paths"]["reports"]
    rep.mkdir(parents=True, exist_ok=True)
    out.to_csv(rep / "predictions.csv", index=False)
    print(out.groupby("split")[["dice_disc", "dice_cup"]].mean())


if __name__ == "__main__":
    main()
