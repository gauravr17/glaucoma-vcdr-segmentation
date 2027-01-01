"""Predict on a single fundus photo.

  python -m src.predict path/to/fundus.jpg [--out overlay.png] [--threshold 0.6]

Prints vCDR and the screening flag, writes an overlay (green = disc, orange = cup).
Research tool only, not a medical device.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from src.cdr import crop_square
from src.common import imread_rgb, imwrite, load_config
from src.evaluate import overlay
from src.infer import Segmenter, shape_features
from src.prep.localize import Localizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threshold", type=float, default=None, help="default: threshold chosen on validation")
    ap.add_argument("--disc-centred", action="store_true", help="image is already a crop around the disc")
    args = ap.parse_args()
    cfg = load_config()
    t = args.threshold
    if t is None:
        rj = cfg["paths"]["reports"] / "results_model.json"
        t = json.loads(rj.read_text())["threshold_from_val"] if rj.exists() else cfg["screen"]["reference_threshold"]
    img = imread_rgb(args.image)
    if args.disc_centred:
        h, w = img.shape[:2]
        s = max(h, w)
        box0, how = ((h - s) // 2, (w - s) // 2, s), "full_image"
    else:
        box0, how = Localizer(cfg).box(img)
    res = Segmenter(cfg).run(img, box0)
    f = shape_features(res["disc"], res["cup"])
    y0, x0, s = res["box"]
    size = cfg["crop"]["size"]
    crop = cv2.resize(crop_square(img, y0, x0, s), (size, size), interpolation=cv2.INTER_AREA)
    ov = overlay(crop, res["disc"], res["cup"])
    label = f"vCDR {f['vcdr']:.2f} {'REFER' if f['vcdr'] >= t else 'ok'}"
    cv2.putText(ov, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    out = Path(args.out or Path(args.image).with_name(Path(args.image).stem + "_overlay.png"))
    imwrite(out, ov)
    print(json.dumps(dict(image=args.image, vcdr=round(f["vcdr"], 3), threshold=round(t, 3),
                          flag_glaucoma_suspect=bool(f["vcdr"] >= t), localisation=how,
                          crop_box=dict(y0=y0, x0=x0, size=s), overlay=str(out)), indent=2))


if __name__ == "__main__":
    main()
