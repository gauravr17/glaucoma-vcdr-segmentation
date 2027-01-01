"""Step 3: train the disc/cup U-Net on square crops (channel 0 = disc, channel 1 = cup).

  python -m src.train_seg [--epochs N] [--limit N]   # --limit for a smoke test
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.common import load_config, seed_everything
from src.torch_utils import SegDataset, fit, make_unet, train_aug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="seg.pt")
    args = ap.parse_args()
    cfg = load_config()
    seed_everything(cfg["seed"])
    sc, size = cfg["seg"], cfg["crop"]["size"]
    df = pd.read_csv(cfg["paths"]["processed"] / "manifest_crops.csv")
    df = df[df.source == "papila"]
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if args.limit:
        tr, va = tr.head(args.limit), va.head(max(4, args.limit // 4))
    masks = lambda d: [[a, b] for a, b in zip(d.crop_disc_mask, d.crop_cup_mask)]
    tr_ds = SegDataset(tr.crop_image.tolist(), masks(tr), size, train_aug(size))
    va_ds = SegDataset(va.crop_image.tolist(), masks(va), size, None)
    print(f"train {len(tr_ds)}  val {len(va_ds)}  size {size}  threads {torch.get_num_threads()}")
    model = make_unet(sc["encoder"], 2)
    out = cfg["paths"]["models"] / args.out
    best, hist = fit(model,
                     DataLoader(tr_ds, sc["batch_size"], shuffle=True, drop_last=True, num_workers=sc["num_workers"]),
                     DataLoader(va_ds, sc["batch_size"], num_workers=sc["num_workers"]),
                     args.epochs or sc["epochs"], sc["lr"], out, sc["patience"], monitor_channel=1)
    rep = cfg["paths"]["reports"]
    rep.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(rep / f"{out.stem}_history.csv", index=False)
    (rep / f"{out.stem}_train.json").write_text(json.dumps({"best_val_cup_dice": best, "epochs_run": len(hist)}, indent=2))
    print("best val cup dice:", best)


if __name__ == "__main__":
    main()
