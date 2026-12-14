"""
Batch-evaluate the ID card detector on a folder of photos.

For every image it prints one row: confidence as a multiple of a uniform
heatmap, the geometry verdict from the eKYC gate, the measured card aspect and
area, and which corners the model put where. It also writes an annotated
overlay per image so you can SEE whether the quad hugs the card.

    python -m scripts.eval_id_detector  ~/test_cards  --out /tmp/id-eval

Use TEST CARDS ONLY. Overlays contain the card image.

Reading the table
-----------------
  conf x   peak heatmap probability / (1 / heatmap cells). 1x is a flat,
           clueless heatmap; a sharp, trained one is far higher.
  geom     "ok" or the gate's reason for rejecting the outline.
  swap?    "yes" when raw channels 2 and 3 are on the wrong sides of each
           other (channel order is TL, TR, BL, BR rather than TL, TR, BR, BL).

--variants re-runs every image under five input treatments (stretch, letterbox,
rot90, rot180, rot270) and prints one summary row per treatment. If one
treatment lifts confidence and geometry across the whole set, the checkpoint
was trained on that input geometry and serving should match it.

--preprocess overrides the detector's input preprocessing. 'zero_one' (resize +
scale to [0,1], no mean/std) is what the ORIGINAL training script used, while
serving applies ImageNet mean/std; compare the two on the same folder.

Then compare against what the overlay shows. Fill in the last column by hand
(good / off / wrong): that is your ground truth for choosing a threshold.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import numpy as np

from services.id_card.ekyc import (
    _load_image, _write_debug_overlay, analyze_corners, card_aspect,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def channels_swapped(coords: np.ndarray) -> bool:
    """True when 'bottom_right' (2) sits left of 'bottom_left' (3)."""
    return bool(coords[2, 0] < coords[3, 0] - 1e-6) and bool(coords[0, 0] < coords[1, 0])


def evaluate(detector, paths: Iterable[Path], out_dir: Path | None = None) -> List[dict]:
    """Run the detector over `paths`; returns one dict per image (also printed)."""
    rows = []
    print(f"{'image':28} {'conf x (4 corners)':>26} {'geom':>34} {'aspect':>6} {'area':>5} {'swap?':>5}  truth")
    for path in paths:
        try:
            img = _load_image(path.read_bytes())
        except ValueError as exc:
            print(f"{path.name:28} could not decode: {exc}")
            continue
        h, w = img.shape[:2]
        kp = detector.detect(img)
        cells = kp.heatmaps.shape[1] * kp.heatmaps.shape[2]
        mult = kp.confidence * cells
        quad, verdict = analyze_corners(kp.coords, w, h)
        area = abs(float(cv2.contourArea(quad.reshape(-1, 1, 2)))) / (w * h)
        row = {
            "image": path.name, "conf_x": mult.round(1).tolist(),
            "geometry": verdict or "ok", "aspect": round(card_aspect(quad), 2),
            "area": round(area, 2), "swapped": channels_swapped(kp.coords),
            "all_valid": bool(kp.all_valid),
        }
        rows.append(row)
        print(f"{path.name[:28]:28} {np.array2string(mult, precision=1, separator=' '):>26} "
              f"{(verdict or 'ok')[:34]:>34} {row['aspect']:>6} {area:>5.0%} "
              f"{'yes' if row['swapped'] else 'no':>5}  ?")
        if out_dir is not None:
            _write_debug_overlay(out_dir, path.stem, img, kp, quad, verdict)

    if rows:
        swapped = sum(r["swapped"] for r in rows)
        ok = sum(r["geometry"] == "ok" for r in rows)
        valid = sum(r["all_valid"] for r in rows)
        print(f"\n{len(rows)} images | geometry ok: {ok} | passes confidence gate: {valid} "
              f"| channels 2/3 swapped: {swapped}")
    return rows


def letterbox(img: np.ndarray, ratio: float) -> np.ndarray:
    """Pad `img` with grey to width/height == ratio, keeping the content unscaled."""
    h, w = img.shape[:2]
    if w / h >= ratio:
        nh, nw = int(round(w / ratio)), w
    else:
        nh, nw = h, int(round(h * ratio))
    t, l = (nh - h) // 2, (nw - w) // 2
    return cv2.copyMakeBorder(img, t, nh - h - t, l, nw - w - l,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def input_variants(img: np.ndarray, ratio: float) -> dict:
    return {
        "stretch": img,
        "letterbox": letterbox(img, ratio),
        "rot90": np.ascontiguousarray(np.rot90(img, 1)),
        "rot180": np.ascontiguousarray(np.rot90(img, 2)),
        "rot270": np.ascontiguousarray(np.rot90(img, 3)),
    }


def evaluate_variants(detector, paths: Iterable[Path], out_dir: Path | None = None) -> dict:
    """
    Run each image under every input treatment and summarise per treatment.
    Returns {variant: {...stats...}}. With out_dir, writes each image's overlay
    for the treatment that gave it the highest mean peak.
    """
    w_in, h_in = getattr(detector, "input_size", (256, 160))
    ratio = w_in / h_in
    gate = getattr(detector, "confidence_threshold", 0.15)
    per = {}      # variant -> list of dicts
    best = []     # (path, variant, img, kp, quad, verdict)
    for path in paths:
        try:
            img = _load_image(path.read_bytes())
        except ValueError:
            continue
        top = None
        for name, v in input_variants(img, ratio).items():
            vh, vw = v.shape[:2]
            kp = detector.detect(v)
            cells = kp.heatmaps.shape[1] * kp.heatmaps.shape[2]
            mult = kp.confidence * cells
            quad, verdict = analyze_corners(kp.coords, vw, vh)
            per.setdefault(name, []).append({
                "path": path.name, "mean": float(mult.mean()), "min": float(mult.min()),
                "corners_ok": int((kp.confidence >= gate).sum()),
                "geom_ok": verdict is None, "aspect": card_aspect(quad),
            })
            if top is None or mult.mean() > top[0]:
                top = (mult.mean(), name, v, kp, quad, verdict)
        best.append((path, *top[1:]))

    wins = {}
    for _, name, *_ in best:
        wins[name] = wins.get(name, 0) + 1
    n = max(len(next(iter(per.values()), [])), 1)
    print(f"{'treatment':10} {'mean conf x':>11} {'median min-corner x':>20} {'corners>=gate':>14} "
          f"{'geom ok':>8} {'median aspect':>14} {'best for':>9}")
    summary = {}
    for name, rs in per.items():
        summary[name] = {
            "mean_conf_x": float(np.mean([r["mean"] for r in rs])),
            "median_min_x": float(np.median([r["min"] for r in rs])),
            "corners_over_gate": int(sum(r["corners_ok"] for r in rs)),
            "geom_ok": int(sum(r["geom_ok"] for r in rs)),
            "median_aspect": float(np.median([r["aspect"] for r in rs])),
            "wins": wins.get(name, 0),
        }
        m = summary[name]
        print(f"{name:10} {m['mean_conf_x']:>11.1f} {m['median_min_x']:>20.1f} "
              f"{m['corners_over_gate']:>9}/{4 * n:<4} {m['geom_ok']:>5}/{n:<2} "
              f"{m['median_aspect']:>14.2f} {m['wins']:>9}")
    if out_dir is not None:
        for path, name, v, kp, quad, verdict in best:
            _write_debug_overlay(out_dir, f"{path.stem}_{name}", v, kp, quad, verdict)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder of TEST card photos")
    ap.add_argument("--out", type=Path, default=None, help="write overlays here")
    ap.add_argument("--variants", action="store_true",
                    help="compare stretch / letterbox / rot90 / rot180 / rot270 input treatments")
    ap.add_argument("--preprocess", choices=["imagenet", "zero_one", "minus1_1", "bgr_imagenet"], default=None,
                    help="override input preprocessing ('zero_one' = the original training script's)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: settings.id_detector_checkpoint")
    args = ap.parse_args(argv)

    from core.config import settings
    from model.id_detector import IDDetector

    detector = IDDetector.from_checkpoint(
        args.checkpoint or settings.id_detector_checkpoint,
        confidence_threshold=settings.id_detector_confidence_threshold,
    )
    if args.preprocess:
        from scripts.probe_id_detector import _transform_variants
        detector._transform = _transform_variants(detector.input_size)[args.preprocess]
        print(f"preprocessing override: {args.preprocess}")
    paths = find_images(args.folder)
    if not paths:
        print(f"no images found under {args.folder}", file=sys.stderr)
        return 1
    (evaluate_variants if args.variants else evaluate)(detector, paths, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
