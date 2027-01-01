"""Step 2: coarse optic-disc localisation on downscaled full fundus images, then square crops.

  python -m src.prep.localize train      # train disc-only U-Net at low resolution
  python -m src.prep.localize crops      # write crops for every image in the manifest

Train/val crops use the ground-truth disc box (the seg net is trained with jitter augmentation
to tolerate localisation error). Test and external crops use the *predicted* disc box, so the
reported numbers include localisation error. Falls back to "brightest blob" if the net finds nothing.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.cdr import crop_square, disc_crop_box, largest_component
from src.common import imread_rgb, imwrite, load_config, seed_everything
from src.torch_utils import DEVICE, SegDataset, fit, make_unet, to_tensor, train_aug


def _square_pad(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pad to square (centred). Returns padded image and (top, left) offsets."""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return crop_square(img, -top, -left, s), top, left


def prepare_lowres(cfg, df: pd.DataFrame) -> pd.DataFrame:
    size = cfg["localizer"]["img_size"]
    out = cfg["paths"]["processed"] / "localizer"
    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc="lowres"):
        ip, mp = out / f"{r.id}.png", out / f"{r.id}_disc.png"
        if not ip.exists():
            img, _, _ = _square_pad(imread_rgb(r.image))
            m, _, _ = _square_pad(cv2.imread(r.disc_mask, cv2.IMREAD_GRAYSCALE))
            imwrite(ip, cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
            imwrite(mp, (cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8) * 255)
        rows.append(dict(id=r.id, split=r.split, lr_image=str(ip), lr_disc=str(mp)))
    return pd.DataFrame(rows)


def train(cfg):
    seed_everything(cfg["seed"])
    df = pd.read_csv(cfg["paths"]["processed"] / "manifest.csv")
    df = df[(df.source == "papila") & df.split.isin(["train", "val"])]
    lr = prepare_lowres(cfg, df)
    lc = cfg["localizer"]
    size = lc["img_size"]
    tr, va = lr[lr.split == "train"], lr[lr.split == "val"]
    tr_ds = SegDataset(tr.lr_image.tolist(), [[m] for m in tr.lr_disc], size, train_aug(size))
    va_ds = SegDataset(va.lr_image.tolist(), [[m] for m in va.lr_disc], size, None)
    model = make_unet(lc["encoder"], 1)
    best, hist = fit(model, DataLoader(tr_ds, lc["batch_size"], shuffle=True, drop_last=True),
                     DataLoader(va_ds, lc["batch_size"]), lc["epochs"], lc["lr"],
                     cfg["paths"]["models"] / "localizer.pt", patience=8, monitor_channel=0)
    (cfg["paths"]["reports"]).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(cfg["paths"]["reports"] / "localizer_history.csv", index=False)
    print("best val disc dice (low-res):", best)


class Localizer:
    def __init__(self, cfg):
        lc = cfg["localizer"]
        self.size, self.pad = lc["img_size"], cfg["crop"]["pad"]
        self.model = make_unet(lc["encoder"], 1, pretrained=False)
        self.model.load_state_dict(torch.load(cfg["paths"]["models"] / "localizer.pt", map_location=DEVICE))
        self.model.eval()

    @torch.no_grad()
    def disc_prob(self, img: np.ndarray) -> np.ndarray:
        """Full-resolution disc probability map."""
        sq, top, left = _square_pad(img)
        x = to_tensor(cv2.resize(sq, (self.size, self.size), interpolation=cv2.INTER_AREA))[None].to(DEVICE)
        p = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()
        p = cv2.resize(p, (sq.shape[1], sq.shape[0]), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        return p[top:top + h, left:left + w]

    def box(self, img: np.ndarray) -> tuple[tuple[int, int, int], str]:
        m = largest_component(self.disc_prob(img) > 0.5)
        if m.sum() > 50:
            return disc_crop_box(m, self.pad), "unet"
        return brightest_box(img, self.pad), "brightest"


def brightest_box(img: np.ndarray, pad: float) -> tuple[int, int, int]:
    """Fallback: the disc is usually the brightest blob in the red/green channels."""
    h, w = img.shape[:2]
    g = cv2.GaussianBlur(img[..., :2].mean(-1).astype(np.float32), (0, 0), sigmaX=max(h, w) / 60)
    cy, cx = np.unravel_index(int(np.argmax(g)), g.shape)
    d = int(0.16 * min(h, w))  # typical disc diameter relative to field of view
    half = int(d * (1 + pad) / 2)
    return cy - half, cx - half, 2 * half


def write_crops(cfg):
    proc = cfg["paths"]["processed"]
    df = pd.read_csv(proc / "manifest.csv")
    size, pad = cfg["crop"]["size"], cfg["crop"]["pad"]
    loc = Localizer(cfg)
    out = proc / "crops"
    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc="crops"):
        img = imread_rgb(r.image)
        masks = {k: cv2.imread(getattr(r, k), cv2.IMREAD_GRAYSCALE)
                 for k in ("disc_mask", "cup_mask", "disc_mask2", "cup_mask2")
                 if isinstance(getattr(r, k), str) and getattr(r, k)}
        gt_box = disc_crop_box(masks["disc_mask"] > 127, pad)
        if r.source == "rimone":
            # RIM-ONE images are already centred on the disc: use the whole (square-padded) image
            h, w = img.shape[:2]
            s = max(h, w)
            box, how = ((h - s) // 2, (w - s) // 2, s), "full_image"
        elif r.split in ("train", "val"):
            box, how = gt_box, "gt"
        else:
            box, how = loc.box(img)
        y0, x0, s = box
        ip = out / f"{r.id}.png"
        imwrite(ip, cv2.resize(crop_square(img, y0, x0, s), (size, size), interpolation=cv2.INTER_AREA))
        row = dict(id=r.id, crop_image=str(ip), crop_y0=y0, crop_x0=x0, crop_size=s, crop_method=how)
        for k, m in masks.items():
            mp = out / f"{r.id}_{k}.png"
            c = cv2.resize(crop_square(m, y0, x0, s), (size, size), interpolation=cv2.INTER_AREA)
            imwrite(mp, (c > 127).astype(np.uint8) * 255)
            row[f"crop_{k}"] = str(mp)
        # how much of the true disc is inside the crop (localisation success)
        dm = masks["disc_mask"] > 127
        row["disc_in_crop"] = float(crop_square(dm.astype(np.uint8), y0, x0, s).sum() / max(1, dm.sum()))
        rows.append(row)
    cdf = df.merge(pd.DataFrame(rows), on="id")
    cdf.to_csv(proc / "manifest_crops.csv", index=False)
    loc_stats = cdf[cdf.split == "test"].agg(
        {"disc_in_crop": ["mean", "min"]}).to_dict()
    loc_stats["fallback_count"] = int((cdf.crop_method == "brightest").sum())
    loc_stats["fully_contained_frac_test"] = float((cdf[cdf.split == "test"].disc_in_crop > 0.99).mean())
    cfg["paths"]["reports"].mkdir(parents=True, exist_ok=True)
    (cfg["paths"]["reports"] / "localization.json").write_text(json.dumps(loc_stats, indent=2))
    print(json.dumps(loc_stats, indent=2))


if __name__ == "__main__":
    c = load_config()
    {"train": train, "crops": write_crops}[sys.argv[1]](c)
