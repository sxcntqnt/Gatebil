"""
Sanity-probe the ID card detector with synthetic images whose corners we KNOW.

Why: without ground-truth labels we can only eyeball overlays. Here every image
is a generated card (text bars, photo box, stripes) placed on a cluttered
background with random scale, rotation and perspective, so the true quad is
exact. Contains no real people or IDs, so it is safe to run and share.

    python -m scripts.probe_id_detector --n 80 --out /tmp/probe

It reports, per input-preprocessing variant (imagenet / minus1_1 / zero_one /
bgr_imagenet; the module docstring says [-1, 1] while the code uses ImageNet):

  median err %   median mean-corner error as % of the image diagonal
  within 3% / 6% share of images where EVERY corner is within that distance
  prior err %    error of predicting one constant quad for every image
                 (the "model is just a prior" baseline)
  r cx / cy / area   correlation between true and predicted card centre/size.
                 ~0 means the output does not track the card at all.

Reading it: a competent detector gets a few % error, r near 1, and clearly
beats the prior. If error ~ prior and r ~ 0 for every variant, the checkpoint
has learned a fixed prior and retraining (not tuning) is needed. If one
preprocessing variant is far better, serving has a preprocessing mismatch.

It also prints the quad the model draws on blank, noise and gradient inputs;
near-identical quads across them is another sign of a learned prior.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from services.id_card.ekyc import _write_debug_overlay, order_corners

CARD_W, CARD_H = 640, 404          # ID-1 proportions


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def _card_texture(rng: np.random.Generator) -> np.ndarray:
    base = rng.integers(170, 245, 3)
    card = np.empty((CARD_H, CARD_W, 3), np.uint8)
    card[:] = base
    stripe = rng.integers(40, 200, 3).tolist()
    cv2.rectangle(card, (0, 0), (CARD_W, 60), stripe, -1)
    cv2.rectangle(card, (36, 100), (200, 300), rng.integers(60, 160, 3).tolist(), -1)   # photo box
    cv2.ellipse(card, (118, 170), (40, 55), 0, 0, 360, (200, 180, 170), -1)
    for i in range(6):
        y = 110 + i * 32
        cv2.rectangle(card, (240, y), (240 + int(rng.integers(120, 360)), y + 14), (50, 50, 50), -1)
    cv2.rectangle(card, (0, 0), (CARD_W - 1, CARD_H - 1), (60, 60, 60), 4)
    return card


def _background(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    small = rng.integers(40, 200, (6, 6, 3)).astype(np.uint8)
    bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(rng.integers(3, 9))):                     # clutter
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        bw, bh = int(rng.integers(30, 200)), int(rng.integers(20, 120))
        cv2.rectangle(bg, (x, y), (x + bw, y + bh), rng.integers(0, 255, 3).tolist(), -1)
    noise = rng.normal(0, 6, bg.shape)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def make_synthetic(n: int, seed: int = 0, size: Tuple[int, int] = (600, 800)) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return [(rgb_image, gt_quad_TL_TR_BR_BL)], quads in pixels, all inside the frame."""
    rng = np.random.default_rng(seed)
    w, h = size
    out = []
    src = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], np.float32)
    while len(out) < n:
        cw = rng.uniform(0.35, 0.85) * w
        s = cw / CARD_W
        angle = rng.uniform(-30, 30) + (90 * rng.choice([0, 0, 0, 1]))
        jitter = rng.uniform(-0.04, 0.04, (4, 2)) * CARD_W * s
        quad = (src - [CARD_W / 2, CARD_H / 2]) * s
        th = np.deg2rad(angle)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        quad = quad @ rot.T + jitter
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        quad = (quad + [cx, cy]).astype(np.float32)
        if (quad < [2, 2]).any() or (quad > [w - 2, h - 2]).any() \
                or not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            continue
        bg = _background(rng, w, h)
        m = cv2.getPerspectiveTransform(src, quad)
        card = cv2.warpPerspective(_card_texture(rng), m, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((CARD_H, CARD_W), 255, np.uint8), m, (w, h))
        img = np.where(mask[..., None] > 127, card, bg)
        out.append((img, quad))
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _stats(quads_norm: np.ndarray) -> np.ndarray:
    """(N,4,2) normalised quads -> (N,3): centre x, centre y, area fraction."""
    cx, cy = quads_norm[..., 0].mean(1), quads_norm[..., 1].mean(1)
    x, y = quads_norm[..., 0], quads_norm[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1)).sum(1))
    return np.stack([cx, cy, area], 1)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def score(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray], size: Tuple[int, int]) -> Dict[str, float]:
    """Compare predicted corner sets with ground-truth quads (order-invariant)."""
    w, h = size
    diag = float(np.hypot(w, h))
    p = np.stack([order_corners(x) for x in preds])
    g = np.stack([order_corners(x) for x in gts])
    err = np.linalg.norm(p - g, axis=2) / diag * 100                  # (N,4) % of diagonal
    prior = np.median(p / [w, h], axis=0) * [w, h]                     # one constant quad
    prior_err = np.linalg.norm(prior[None] - g, axis=2) / diag * 100
    sp, sg = _stats(p / [w, h]), _stats(g / [w, h])
    return {
        "median_err_pct": float(np.median(err.mean(1))),
        "within_3pct": float((err.max(1) <= 3).mean()),
        "within_6pct": float((err.max(1) <= 6).mean()),
        "prior_err_pct": float(np.median(prior_err.mean(1))),
        "r_cx": _corr(sp[:, 0], sg[:, 0]), "r_cy": _corr(sp[:, 1], sg[:, 1]),
        "r_area": _corr(sp[:, 2], sg[:, 2]),
    }


def run_probe(detector, data, collect: List | None = None) -> Dict[str, float]:
    preds = []
    for img, _ in data:
        kp = detector.detect(img)
        preds.append(kp.coords)
        if collect is not None:
            collect.append(kp)
    h, w = data[0][0].shape[:2]
    return score(preds, [q for _, q in data], (w, h))


def print_row(name: str, s: Dict[str, float]) -> None:
    print(f"{name:14} {s['median_err_pct']:>10.1f} {s['within_3pct']:>9.0%} {s['within_6pct']:>9.0%} "
          f"{s['prior_err_pct']:>10.1f} {s['r_cx']:>7.2f} {s['r_cy']:>6.2f} {s['r_area']:>7.2f}")


HEADER = f"{'variant':14} {'median err %':>10} {'within 3%':>9} {'within 6%':>9} {'prior err %':>10} {'r cx':>7} {'r cy':>6} {'r area':>7}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _prior_probe(detector, size=(600, 800)) -> None:
    w, h = size
    rng = np.random.default_rng(0)
    probes = {
        "blank grey": np.full((h, w, 3), 128, np.uint8),
        "noise": rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
        "gradient": np.tile(np.linspace(0, 255, w, dtype=np.uint8)[None, :, None], (h, 1, 3)),
    }
    print("\nquad drawn on content-free inputs (normalised x,y; TL,TR,BR,BL after ordering):")
    for name, img in probes.items():
        q = order_corners(detector.detect(img).coords) / [w, h]
        print(f"  {name:11}", np.array2string(q.round(2), separator=",").replace("\n", ""))


def _transform_variants(input_size) -> Dict[str, Callable]:
    from torchvision import transforms as T
    w, h = input_size
    resize = T.Resize((h, w), interpolation=T.InterpolationMode.BILINEAR)
    imn = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return {
        "imagenet": T.Compose([resize, T.ToTensor(), imn]),
        "minus1_1": T.Compose([resize, T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]),
        "zero_one": T.Compose([resize, T.ToTensor()]),
        "bgr_imagenet": T.Compose([resize, T.ToTensor(), T.Lambda(lambda t: t[[2, 1, 0]]), imn]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--portrait", action="store_true", help="600x800 frames (default) ...")
    ap.add_argument("--landscape", action="store_true", help="... or 800x600 frames")
    ap.add_argument("--out", type=Path, default=None, help="write overlays (GT in green) for the first 8")
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args(argv)

    from core.config import settings
    from model.id_detector import IDDetector

    detector = IDDetector.from_checkpoint(
        args.checkpoint or settings.id_detector_checkpoint,
        confidence_threshold=settings.id_detector_confidence_threshold,
    )
    size = (800, 600) if args.landscape else (600, 800)
    data = make_synthetic(args.n, args.seed, size)
    original = detector._transform
    print(HEADER)
    for name, tf in _transform_variants(detector.input_size).items():
        detector._transform = tf
        kps: List = []
        print_row(name, run_probe(detector, data, kps))
        if args.out and name == "imagenet":
            for i, ((img, gt), kp) in enumerate(zip(data[:8], kps)):
                vis = img.copy()
                cv2.polylines(vis, [gt.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3)
                _write_debug_overlay(args.out, f"synthetic_{i:02d}", vis, kp, order_corners(kp.coords), None)
    detector._transform = original
    _prior_probe(detector, size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
