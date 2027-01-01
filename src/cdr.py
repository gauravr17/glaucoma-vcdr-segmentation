"""Mask geometry: disc crop, vertical heights, ellipse fit, vertical cup-to-disc ratio."""
from __future__ import annotations

import cv2
import numpy as np


def disc_crop_box(disc_mask: np.ndarray, pad: float = 0.6) -> tuple[int, int, int]:
    """Return (y0, x0, size) of a square box centred on the disc, padded by `pad` on each side."""
    ys, xs = np.where(disc_mask > 0)
    if len(ys) == 0:
        raise ValueError("empty disc mask")
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = int(max(np.ptp(ys), np.ptp(xs)) * (1 + pad) / 2)
    half = max(half, 16)
    y0, x0 = int(cy) - half, int(cx) - half
    return y0, x0, 2 * half


def crop_square(img: np.ndarray, y0: int, x0: int, size: int) -> np.ndarray:
    """Crop a square that may extend past the image; out-of-bounds area is zero-padded."""
    h, w = img.shape[:2]
    out = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + size), min(w, x0 + size)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def disc_crop(img: np.ndarray, disc_mask: np.ndarray, pad: float = 0.6) -> np.ndarray:
    y0, x0, size = disc_crop_box(disc_mask, pad)
    return crop_square(img, y0, x0, size)


def height(mask: np.ndarray) -> int:
    """Vertical extent in pixels."""
    rows = np.where(mask.any(axis=1))[0]
    return 0 if len(rows) == 0 else int(rows[-1] - rows[0] + 1)


def largest_component(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8)


def ellipse_height(mask: np.ndarray) -> float:
    """Vertical extent of the ellipse fitted to the largest contour (falls back to raw height)."""
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return float(height(m))
    (_, _), (w, h), ang = cv2.fitEllipse(c)
    a, b = w / 2.0, h / 2.0
    t = np.deg2rad(ang)
    # vertical half-extent of a rotated ellipse: sqrt((a sin t)^2 + (b cos t)^2)
    return float(2.0 * np.sqrt((a * np.sin(t)) ** 2 + (b * np.cos(t)) ** 2))


def vcdr(disc: np.ndarray, cup: np.ndarray, method: str = "ellipse") -> float:
    """Vertical cup-to-disc ratio."""
    f = ellipse_height if method == "ellipse" else height
    d = f(disc)
    return 0.0 if d == 0 else float(f(cup)) / float(d)


def screen(disc: np.ndarray, cup: np.ndarray, threshold: float = 0.65) -> bool:
    return vcdr(disc, cup) >= threshold


def postprocess(disc_prob: np.ndarray, cup_prob: np.ndarray, thr: float = 0.5):
    """Binarise, keep largest component, fill holes, enforce cup within disc."""
    disc = largest_component(disc_prob > thr)
    cup = largest_component((cup_prob > thr) & (disc > 0))
    disc = fill_holes(disc)
    cup = fill_holes(cup) & disc
    return disc.astype(np.uint8), cup.astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, thickness=-1)
    return out
