"""Try a trained v2 candidate on ANY folder of photos (no deployment approval needed).

    python check_candidate.py --checkpoint runs/id_detector_v2/id_detector.pt \\
        --images my_photos --out candidate_check

For every photo it reports the presence probability, the four corner peaks, whether the outline
passes the same geometry gate the app uses, and whether the candidate would ACCEPT it under the
thresholds saved in the checkpoint (presence >= saved threshold AND every peak >= 0.15 AND plausible
geometry). It writes one overlay per photo and a contact sheet: green quad = accepted, red =
rejected, numbered dots = the raw corner channels.

The overlays contain the photos. Run this locally for real ID cards; do not use a hosted runtime.
Decoding applies the EXIF rotation tag, exactly like the production decoder.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from id_detector_v2 import id_detector_v2 as det

SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def decode_like_production(path):
    data = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)   # applies EXIF orientation
    return None if data is None else cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def make_detect_fn(checkpoint, device=None):
    """Returns (detect(rgb)->dict, settings). Mirrors V2Detector.detect without the policy gate."""
    import torch
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, cfg, ckpt = det.load_checkpoint(checkpoint, dev)
    policy = ckpt.get('policy', {})

    @torch.inference_mode()
    def detect(rgb):
        h, w = rgb.shape[:2]
        out = model(det.preprocess(rgb, cfg)[None].to(dev))
        return dict(coords=(out['coords'][0].cpu().numpy() + 1) / 2 * np.array([w - 1, h - 1], np.float32),
                    peaks=out['heatmaps'][0].flatten(1).amax(-1).cpu().numpy(),
                    presence=float(out['presence_logit'].sigmoid()[0]))

    return detect, dict(presence_threshold=policy.get('presence_threshold'),
                        peak_threshold=policy.get('peak_threshold', .15),
                        ready=bool(policy.get('ready_for_integration', False)))


def run_folder(detect_fn, settings, folder, out, cell=320):
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in folder.rglob('*') if p.suffix.lower() in SUFFIXES and not p.name.startswith('._'))
    thr_p, thr_k = settings['presence_threshold'], settings['peak_threshold']
    rows, tiles = [], []
    print(f"{'image':28} {'presence':>8} {'min peak':>8} {'geometry':>8} {'accept':>6}")
    for path in paths:
        rgb = decode_like_production(path)
        if rgb is None:
            print(f'{path.name[:28]:28} could not decode')
            continue
        h, w = rgb.shape[:2]
        res = detect_fn(rgb)
        geometry = bool(det.geometry_valid(res['coords'], w, h))
        accepted = bool(thr_p is not None and res['presence'] >= thr_p and res['peaks'].min() >= thr_k and geometry)
        rows.append(dict(image=path.name, presence=res['presence'], min_peak=float(res['peaks'].min()),
                         geometry=geometry, accepted=accepted))
        print(f"{path.name[:28]:28} {res['presence']:>8.3f} {res['peaks'].min():>8.3f} {str(geometry):>8} {str(accepted):>6}")
        vis = rgb.copy()
        color = (0, 255, 0) if accepted else (255, 0, 0)
        try:
            ring = det.order_quad(res['coords'])
            cv2.polylines(vis, [np.rint(ring).astype(np.int32).reshape(-1, 1, 2)], True, color, max(3, w // 250))
        except ValueError:
            pass
        for i, (x, y) in enumerate(res['coords']):
            cv2.circle(vis, (int(x), int(y)), max(5, w // 150), (255, 255, 0), -1)
            cv2.putText(vis, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, max(.8, w / 1200), (255, 255, 0), max(2, w // 400))
        label = f"presence {res['presence']:.2f} peak {res['peaks'].min():.2f} {'ACCEPT' if accepted else 'REJECT'}"
        cv2.putText(vis, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, max(1., w / 900), color, max(2, w // 350))
        ok, buf = cv2.imencode('.jpg', cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        buf.tofile(str(out / f'{path.stem}_candidate.jpg'))
        s = (cell - 4) / max(h, w)
        tiles.append(cv2.resize(vis, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA))
    if tiles:
        cols = min(4, len(tiles))
        rows_n = -(-len(tiles) // cols)
        sheet = np.full((rows_n * cell, cols * cell, 3), 30, np.uint8)
        for i, tile in enumerate(tiles):
            y, x = (i // cols) * cell, (i % cols) * cell
            sheet[y + 2:y + 2 + tile.shape[0], x + 2:x + 2 + tile.shape[1]] = tile
        ok, buf = cv2.imencode('.jpg', cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        buf.tofile(str(out / 'candidate_contact_sheet.jpg'))
    if rows:
        print(f"\n{len(rows)} photos | accepted {sum(r['accepted'] for r in rows)} | geometry plausible {sum(r['geometry'] for r in rows)}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('candidate_check'))
    ap.add_argument('--device', default=None)
    args = ap.parse_args(argv)
    detect_fn, settings = make_detect_fn(args.checkpoint, args.device)
    if settings['presence_threshold'] is None:
        print('NOTE: this checkpoint has no calibrated presence threshold, so nothing can be ACCEPTED.')
    if not settings['ready']:
        print('NOTE: checkpoint is NOT approved for integration; this is a research check only.')
    run_folder(detect_fn, settings, args.images, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
