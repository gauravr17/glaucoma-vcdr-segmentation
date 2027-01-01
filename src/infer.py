"""Inference pipeline: full fundus image -> disc crop -> disc/cup masks -> vCDR.

Two passes: (1) crop from the localiser, segment; (2) re-centre the crop on the predicted disc,
segment again. The second pass makes the result robust to an off-centre first crop.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from src.cdr import crop_square, disc_crop_box, ellipse_height, height, postprocess
from src.torch_utils import DEVICE, make_unet, to_tensor


class Segmenter:
    def __init__(self, cfg, weights: str = "seg.pt"):
        self.size, self.pad = cfg["crop"]["size"], cfg["crop"]["pad"]
        self.model = make_unet(cfg["seg"]["encoder"], 2, pretrained=False)
        self.model.load_state_dict(torch.load(cfg["paths"]["models"] / weights, map_location=DEVICE))
        self.model.eval()

    @torch.no_grad()
    def probs(self, crop: np.ndarray) -> np.ndarray:
        """crop: HxWx3 uint8 (any size) -> 2xSxS probabilities (with horizontal-flip TTA)."""
        x = to_tensor(cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA))[None].to(DEVICE)
        p = torch.sigmoid(self.model(x))[0]
        pf = torch.sigmoid(self.model(torch.flip(x, dims=[3])))[0].flip(dims=[2])
        return ((p + pf) / 2).cpu().numpy()

    def segment_box(self, img: np.ndarray, box):
        y0, x0, s = box
        pr = self.probs(crop_square(img, y0, x0, s))
        disc, cup = postprocess(pr[0], pr[1])
        return disc, cup, pr

    def run(self, img: np.ndarray, box0, refine: bool = True) -> dict:
        disc, cup, pr = self.segment_box(img, box0)
        box = box0
        if refine and disc.sum() > 20:
            # map predicted disc back to full image coordinates and re-crop around it
            y0, x0, s = box0
            scale = s / self.size
            dy, dx, ds = disc_crop_box(disc, self.pad)
            box = (int(y0 + dy * scale), int(x0 + dx * scale), max(32, int(ds * scale)))
            disc, cup, pr = self.segment_box(img, box)
        return dict(box=box, disc=disc, cup=cup, prob=pr)


def crop_gt(mask: np.ndarray, box, size: int) -> np.ndarray:
    y0, x0, s = box
    c = crop_square((mask > 127).astype(np.uint8) * 255, y0, x0, s)
    return (cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)


def shape_features(disc: np.ndarray, cup: np.ndarray) -> dict:
    """Features for the optional classifier (all scale-free ratios)."""
    d_area, c_area = float(disc.sum()), float(cup.sum())
    f = dict(vcdr=0.0, vcdr_raw=0.0, hcdr=0.0, acdr=0.0, rim_sup=0.0, rim_inf=0.0, rim_horiz=0.0, rim_min=0.0)
    if d_area == 0:
        return f
    dh = ellipse_height(disc)
    f["vcdr"] = ellipse_height(cup) / dh if dh else 0.0
    f["vcdr_raw"] = height(cup) / max(1, height(disc))
    f["hcdr"] = height(cup.T) / max(1, height(disc.T))
    f["acdr"] = c_area / d_area
    # rim thickness along vertical / horizontal lines through the cup centre, normalised by disc height
    dys, dxs = np.where(disc > 0)
    if c_area > 0:
        cys, cxs = np.where(cup > 0)
        cy, cx = int(cys.mean()), int(cxs.mean())
        col_d, col_c = np.where(disc[:, cx])[0], np.where(cup[:, cx])[0]
        row_d, row_c = np.where(disc[cy])[0], np.where(cup[cy])[0]
        H = float(np.ptp(dys) + 1)
        if len(col_d) and len(col_c):
            f["rim_sup"] = (col_c.min() - col_d.min()) / H
            f["rim_inf"] = (col_d.max() - col_c.max()) / H
        if len(row_d) and len(row_c):
            f["rim_horiz"] = ((row_c.min() - row_d.min()) + (row_d.max() - row_c.max())) / (2 * H)
        f["rim_min"] = min(f["rim_sup"], f["rim_inf"], f["rim_horiz"])
    else:
        f["rim_sup"] = f["rim_inf"] = f["rim_horiz"] = f["rim_min"] = 0.5
    return f
