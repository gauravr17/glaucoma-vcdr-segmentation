"""Shared torch pieces: datasets, model factory, losses, training loop helpers."""
from __future__ import annotations

import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def make_unet(encoder: str, classes: int, pretrained: bool = True) -> nn.Module:
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=classes).to(DEVICE)


class BCEDice(nn.Module):
    def __init__(self, dice_w: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_w = dice_w

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        inter = (p * target).sum((2, 3))
        den = p.sum((2, 3)) + target.sum((2, 3))
        dice = 1 - (2 * inter + 1) / (den + 1)
        return self.bce(logits, target) + self.dice_w * dice.mean()


def train_aug(size: int, strong_geom: bool = True) -> A.Compose:
    t = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.2)]
    if strong_geom:
        t.append(A.Affine(scale=(0.85, 1.15), translate_percent=(-0.08, 0.08), rotate=(-20, 20),
                          border_mode=cv2.BORDER_CONSTANT, p=0.9))
    t += [
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.04, p=0.8),
        A.RandomGamma(gamma_limit=(70, 140), p=0.5),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.GaussNoise(std_range=(0.02, 0.06))], p=0.3),
        A.CLAHE(p=0.1),
        A.Resize(size, size),
    ]
    return A.Compose(t)


class SegDataset(Dataset):
    """Images + list of binary masks (each saved as 0/255 PNG) -> (3,H,W), (C,H,W)."""

    def __init__(self, images: list[str], masks: list[list[str]], size: int, aug: A.Compose | None):
        self.images, self.masks, self.size, self.aug = images, masks, size, aug

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.images[i]), cv2.COLOR_BGR2RGB)
        ms = [(cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) for p in self.masks[i]]
        if self.aug is not None:
            r = self.aug(image=img, masks=ms)
            img, ms = r["image"], r["masks"]
        if img.shape[0] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            ms = [cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_NEAREST) for m in ms]
        y = torch.from_numpy(np.stack(ms).astype(np.float32))
        return to_tensor(img), y


def batch_dice(logits: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    p = (torch.sigmoid(logits) > 0.5).float()
    inter = (p * y).sum((2, 3))
    den = p.sum((2, 3)) + y.sum((2, 3))
    d = torch.where(den > 0, 2 * inter / den.clamp(min=1e-7), torch.ones_like(den))
    return d.mean(0).cpu().numpy()


def fit(model, train_dl, val_dl, epochs, lr, out_path: Path, patience: int, monitor_channel: int, log=print):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_dl), pct_start=0.1)
    loss_fn = BCEDice()
    best, bad, history = -1.0, 0, []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tl = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(x)
        tl /= len(train_dl.dataset)
        model.eval()
        ds, n = 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                ds = ds + batch_dice(model(x), y) * len(x)
                n += len(x)
        vd = ds / n
        score = float(vd[monitor_channel])
        history.append(dict(epoch=ep, train_loss=tl, **{f"val_dice_{c}": float(v) for c, v in enumerate(vd)}))
        improved = score > best
        if improved:
            best, bad = score, 0
            torch.save(model.state_dict(), out_path)
        else:
            bad += 1
        log(f"ep {ep:3d} loss {tl:.4f} val_dice {np.round(vd, 4)} {'*' if improved else ''} ({time.time() - t0:.0f}s)")
        if bad >= patience:
            log(f"early stop at epoch {ep}")
            break
    return best, history
