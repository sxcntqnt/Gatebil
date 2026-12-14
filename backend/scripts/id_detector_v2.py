"""Training and inference for Gatebil's version-2 card detector.

Coordinates: screen-space clockwise ring, starting at minimum x+y.
Pixel centres map to [-1, 1] with denominators width-1 and height-1.
This is a new architecture; do not load with the old IDCardModel.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

KEYPOINT_NAMES = ['top_left', 'top_right', 'bottom_right', 'bottom_left']
XY = [f'{a}{i}' for i in range(1, 5) for a in ('x', 'y')]
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)
ARCH = 'mobilenet_v3_small_fpn_dsnt_presence_v2'


@dataclass
class Config:
    width: int = 256
    height: int = 160
    batch_size: int = 32
    epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-4
    sigma_px: float = .75  # HEATMAP pixels, not input pixels or normalized units
    js_weight: float = .5
    presence_weight: float = .5
    seed: int = 42
    workers: int = 0  # safe for Windows/Jupyter
    patience: int = 12
    peak_threshold: float = .15  # preserve existing corner gate
    synthetic_share: float = .25  # max sampling share of train-only synthetic rows, per class


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def order_quad(q):
    q = np.asarray(q, np.float32).reshape(4, 2)
    if not np.isfinite(q).all():
        raise ValueError('Non-finite corners')
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1]-c[1], q[:, 0]-c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(1))), axis=0).copy()
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)) or cv2.contourArea(q) < 4:
        raise ValueError('Corners must form a non-degenerate convex quad')
    return q


def read_rgb(path):
    # imdecode supports Windows Unicode paths. Labels refer to stored raster,
    # not an EXIF-auto-rotated viewer. Label script uses this exact decoder.
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f'Cannot decode {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def import_midv(root, allowed_documents):
    """Original MIDV layout: doc/images/clip/frame.tif + ground_truth/clip/frame.json.

    All clips of one document specimen remain in one group. Out-of-frame
    positives are excluded (not turned into negatives) because bounded DSNT
    cannot represent their targets. Select only document types in your policy.
    """
    root = Path(root)
    rows, excluded = [], []
    if not allowed_documents:
        raise ValueError('Explicitly select MIDV document directories')
    for name in allowed_documents:
        doc = root / name
        annotations = sorted((doc / 'ground_truth').glob('*/*.json'))
        if not annotations:
            raise ValueError(f'No frame annotations in {doc}')
        for label in annotations:
            data = json.loads(label.read_text(encoding='utf-8'))
            if 'quad' not in data:
                raise ValueError(f'Expected top-level quad: {label}')
            candidates = [p for p in (doc/'images'/label.parent.name).glob(label.stem+'.*')
                          if p.suffix.lower() in {'.tif', '.tiff', '.jpg', '.jpeg', '.png'}]
            if len(candidates) != 1:
                raise ValueError(f'Expected exactly one matching image: {label}')
            path = candidates[0].resolve()
            h, w = read_rgb(path).shape[:2]
            q = order_quad(data['quad'])
            if (q < 0).any() or (q > [w-1, h-1]).any():
                excluded.append(str(path))
                continue
            rows.append(dict(path=str(path), group=f'midv:{name}', source='midv500',
                             present=1, **dict(zip(XY, q.flatten()))))
    if not rows:
        raise ValueError('No usable MIDV samples')
    return pd.DataFrame(rows), excluded


def read_manifest(path):
    path = Path(path).resolve()
    df = pd.read_csv(path, dtype={'group': str, 'source': str})
    df['path'] = [str((path.parent / str(p)).resolve()) for p in df.path]
    return df


def audit_manifest(df):
    required = {'path', 'group', 'source', 'present', *XY}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required-set(df.columns)}')
    if df[['path', 'group', 'source', 'present']].isna().any().any():
        raise ValueError('Missing metadata')
    if not df.present.isin([0, 1]).all():
        raise ValueError('present must be 0 or 1')
    if not df.present.eq(1).any() or not df.present.eq(0).any():
        raise ValueError('Need positive cards AND real hard negatives')
    df = df.copy().reset_index(drop=True)
    seen = {}
    for i, row in df.iterrows():
        p = Path(row.path)
        image = read_rgb(p)
        h, w = image.shape[:2]
        if min(h, w) < 16:
            raise ValueError(f'Image too small: {p}')
        if row.present:
            q = order_quad(row[XY].to_numpy(float).reshape(4, 2))
            if (q < 0).any() or (q > [w-1, h-1]).any():
                raise ValueError(f'Out-of-frame corners: {p}')
            df.loc[i, XY] = q.flatten()
        elif row[XY].notna().any():
            raise ValueError(f'Negative must have blank corners: {p}')
        # Pixel hash catches renamed/recompressed lossless duplicates too.
        digest = hashlib.sha256(image.tobytes()+str(image.shape).encode()).hexdigest()
        if digest in seen:
            raise ValueError(f'Duplicate raster: {p} and {seen[digest]}; remove duplicate')
        seen[digest] = str(p)
        df.loc[i, 'sha256'] = digest
        df.loc[i, 'width'], df.loc[i, 'height'] = w, h
    # One identity/document/session belongs to one group even across sources.
    return df


TRAIN_ONLY_SOURCES = ('synthetic',)


def split_groups(df, seed=42, attempts=2000, train_only_sources=TRAIN_ONLY_SOURCES):
    """Approximate 70/15/15 by group, find both classes in all partitions.

    Metadata, never pixel statistics or model scores, selects the split.
    Freeze the resulting CSV before training. A group is the physical
    document/identity (all sessions), or the negative capture session.

    Rows whose source is in `train_only_sources` (synthetic data) always go to
    train and never take part in the 70/15/15 balance: validation and test must
    measure real photos only, or synthetic ease inflates every metric.
    """
    forced = df.source.isin(train_only_sources)
    real = df[~forced]
    mixed = set(df.loc[forced, 'group']) & set(real.group)
    if mixed:
        raise ValueError(f'Groups mix train-only and real rows: {sorted(mixed)[:5]}')
    groups = np.array(sorted(real.group.unique()))
    if len(groups) < 9:
        raise ValueError('Need at least 9 independent REAL groups; ideally many more')
    rng = np.random.default_rng(seed)
    n_hold = max(1, round(len(groups)*.15))
    best, best_cost = None, float('inf')
    for _ in range(attempts):
        g = rng.permutation(groups)
        assignment = {x: ('test' if i < n_hold else 'val' if i < 2*n_hold else 'train')
                      for i, x in enumerate(g)}
        part = real.group.map(assignment)
        if any(set(real.loc[part.eq(s), 'present']) != {0, 1}
               for s in ['train', 'val', 'test']):
            continue
        cost = sum(abs(part.eq(s).mean()-f) for s, f in
                   [('train', .7), ('val', .15), ('test', .15)])
        cost += sum(abs(real.loc[part.eq(s), 'present'].mean()-real.present.mean())
                    for s in ['train', 'val', 'test'])
        if cost < best_cost:
            best, best_cost = part.copy(), cost
    if best is None:
        raise ValueError('Cannot make both-class group splits; collect more independent negative/positive groups')
    split = pd.Series('train', index=df.index)
    split.loc[real.index] = best
    out = df.assign(split=split)
    assert out.groupby('group').split.nunique().max() == 1
    return out


def _sample_angle(rng):
    """Mostly near-upright phone photos, some quarter turns, a few arbitrary angles."""
    r = rng.random()
    if r < .6:
        return float(rng.normal(0, math.radians(15)))
    if r < .85:
        return float(rng.choice([-1, 1, 2]) * math.pi/2 + rng.normal(0, math.radians(15)))
    return float(rng.uniform(-math.pi, math.pi))


def warp_augment(image, q, rng, fill=None):
    """Whole-image homography with jointly transformed corners.

    Sampling is conditioned on feasibility: pick the rotation, compute the
    largest scale at which the rotated quad still fits in the frame, then draw
    the card area up to that limit and place the quad so it stays visible. (The
    previous rejection sampler asked for 15-95% area but almost only produced
    15-35%, because large rotated cards rarely fit a random placement.)

    `fill` is an image of the same size used behind the warped photo instead of
    a flat colour; flat borders cover a third to a half of every augmented frame
    and never occur in real photos. Pass the SAME kind of fill for negatives.
    """
    h, w = image.shape[:2]
    src = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    for _ in range(40):
        theta = _sample_angle(rng)
        rot = np.array([[math.cos(theta), -math.sin(theta)],
                        [math.sin(theta), math.cos(theta)]], np.float32)
        if q is not None:
            centroid = q.mean(0)
            old_area = max(abs(cv2.contourArea(q))/(w*h), 1e-4)
            centered = (q-centroid) @ rot.T
            ext = centered.max(0)-centered.min(0)
            fit = min(.98*(w-1)/max(ext[0], 1e-3), .98*(h-1)/max(ext[1], 1e-3))
            lo, hi = math.sqrt(.15/old_area), min(math.sqrt(.95/old_area), fit)
            if hi < lo:
                continue                      # this rotation cannot host a 15% card
            scale = float(rng.uniform(lo, hi))
            half = ext*scale/2
            box_c = np.array([rng.uniform(half[0]+1, w-1-half[0]-1),
                              rng.uniform(half[1]+1, h-1-half[1]-1)])
            place = box_c-((centered.max(0)+centered.min(0))/2)*scale
        else:
            centroid = np.array([w/2, h/2])
            scale = float(rng.uniform(.8, 1.3))
            place = np.array([w/2, h/2]) + rng.uniform(-.1, .1, 2)*[w, h]
        dst = (src-centroid) @ rot.T * scale + place
        dst += rng.uniform(-.03, .03, (4, 2))*[w, h]
        mat = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        qt = None if q is None else cv2.perspectiveTransform(q[None], mat)[0]
        if qt is not None:
            if not np.isfinite(qt).all() or (qt < 0).any() or (qt > [w-1, h-1]).any():
                continue
            if not .12 <= abs(cv2.contourArea(qt))/(w*h) <= .97:
                continue
            try:
                qt = order_quad(qt)
            except ValueError:
                continue
        if fill is None:
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            canvas = np.full((h, w, 3), color, np.uint8)
        else:
            canvas = fill.copy()
        # BORDER_TRANSPARENT leaves `canvas` untouched wherever the photo is absent.
        warped = cv2.warpPerspective(image, mat, (w, h), dst=canvas, flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_TRANSPARENT)
        return warped, qt
    return image, q  # preserve a valid label; do not clip or invent corners


def preprocess(image, cfg):
    # Same OpenCV interpolation and RGB order in training and deployment.
    a = cv2.resize(image, (cfg.width, cfg.height), interpolation=cv2.INTER_LINEAR)
    a = (a.astype(np.float32)/255-MEAN)/STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


class CardDataset(Dataset):
    def __init__(self, frame, cfg, augment=False):
        self.frame = frame.reset_index(drop=True)
        self.cfg, self.augment = cfg, augment
        self.backgrounds = self.frame.loc[self.frame.present.eq(0), 'path'].tolist()

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image = read_rgb(row.path)
        q = row[XY].to_numpy(np.float32).reshape(4, 2) if row.present else None
        if self.augment:
            rng = np.random.default_rng(int(np.random.randint(0, 2**31)))
            if rng.random() < .85:
                fill = None
                if self.backgrounds and rng.random() < .8:
                    fill = cv2.resize(read_rgb(self.backgrounds[int(rng.integers(len(self.backgrounds)))]),
                                      (image.shape[1], image.shape[0]))
                image, q = warp_augment(image, q, rng, fill)
            if q is not None and self.backgrounds and rng.random() < .25:
                # Backgrounds come ONLY from this training partition. The
                # remaining 75% retain natural card boundaries and context.
                bg = read_rgb(self.backgrounds[int(rng.integers(len(self.backgrounds)))])
                bg = cv2.resize(bg, (image.shape[1], image.shape[0]))
                mask = np.zeros(image.shape[:2], np.uint8)
                cv2.fillConvexPoly(mask, np.rint(q).astype(np.int32), 255)
                image = np.where(mask[..., None] > 0, image, bg)
            if rng.random() < .7:
                image = np.clip(image.astype(np.float32)*rng.uniform(.65, 1.4)
                                + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
            if rng.random() < .25:
                k = int(rng.choice([3, 5, 7]))
                image = cv2.GaussianBlur(image, (k, k), rng.uniform(.3, 2.))
            if rng.random() < .25:
                # Smooth directional lighting without changing the label.
                ramp = np.linspace(rng.uniform(.5, 1.), rng.uniform(1., 1.5), image.shape[1])
                image = np.clip(image.astype(float)*ramp[None, :, None], 0, 255).astype(np.uint8)
            if rng.random() < .2:
                noise = rng.normal(0, rng.uniform(2, 10), image.shape)
                image = np.clip(image.astype(float)+noise, 0, 255).astype(np.uint8)
        h, w = image.shape[:2]
        # Normalize in ORIGINAL frame: direct resize preserves these fractions.
        target = np.zeros((4, 2), np.float32) if q is None else 2*q/[w-1, h-1]-1
        return dict(image=preprocess(image, self.cfg),
                    corners=torch.tensor(target, dtype=torch.float32),
                    present=torch.tensor(float(row.present)),
                    size=torch.tensor([w, h], dtype=torch.float32), index=index)


def conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(8, cout), nn.SiLU())


def dsnt(logits):
    b, c, h, w = logits.shape
    p = logits.float().flatten(2).softmax(-1).reshape(b, c, h, w)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=p.device),
                            torch.linspace(-1, 1, w, device=p.device), indexing='ij')
    xy = torch.stack([(p*xx).sum((-2, -1)), (p*yy).sum((-2, -1))], -1)
    return xy, p


class CardNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights).features
        # Torchvision 0.20 feature taps: 1=/4,16; 3=/8,24; 8=/16,48; 12=/32,576.
        self.lateral = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in [16, 24, 48, 576])
        self.smooth = nn.ModuleList(conv(64, 64) for _ in range(3))
        self.heatmap = nn.Sequential(conv(64, 64), nn.Conv2d(64, 4, 1))
        self.presence = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Linear(576, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.normal_(self.heatmap[-1].weight, std=.01)
        nn.init.zeros_(self.heatmap[-1].bias)

    def forward(self, image):
        taps, x = [], image
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in (1, 3, 8, 12):
                taps.append(x)
        p = self.lateral[3](taps[3])
        for i in (2, 1, 0):
            p = self.smooth[i](F.interpolate(p, size=taps[i].shape[-2:],
                                            mode='bilinear', align_corners=False)
                                      + self.lateral[i](taps[i]))
        xy, heatmaps = dsnt(self.heatmap(p))
        return dict(coords=xy, heatmaps=heatmaps,
                    presence_logit=self.presence(taps[3]).squeeze(-1))


def gaussian_targets(centers, height, width, sigma_px):
    # Construct in heatmap PIXEL coordinates. Equivalent normalized standard
    # deviations are 2*sigma/(W-1), 2*sigma/(H-1), not sigma/W and sigma/H.
    yy, xx = torch.meshgrid(torch.arange(height, device=centers.device),
                            torch.arange(width, device=centers.device), indexing='ij')
    center_px = (centers.float()+1)/2 * centers.new_tensor([width-1, height-1])
    d2 = ((xx-center_px[..., 0, None, None])**2
          +(yy-center_px[..., 1, None, None])**2)
    return (-d2/(2*sigma_px**2)).flatten(2).softmax(-1).reshape(-1, 4, height, width)


def loss_fn(output, batch, cfg):
    pos = batch['present'] > .5
    # Empty-positive batches still have a differentiable zero and train presence.
    corner = output['coords'].sum()*0
    js = output['heatmaps'].sum()*0
    if pos.any():
        corner = torch.linalg.vector_norm(output['coords'][pos]-batch['corners'][pos],
                                          dim=-1).mean()
        p = output['heatmaps'][pos].float()
        q = gaussian_targets(batch['corners'][pos], *p.shape[-2:], cfg.sigma_px)
        m = (p+q)/2
        kl = lambda a: (a*(a.clamp_min(1e-8).log()-m.clamp_min(1e-8).log())).sum((-2, -1))
        js = (.5*kl(p)+.5*kl(q)).mean()
    presence = F.binary_cross_entropy_with_logits(output['presence_logit'], batch['present'])
    total = corner + cfg.js_weight*js + cfg.presence_weight*presence
    return total, {'corner': float(corner.detach()), 'js': float(js.detach()),
                   'presence': float(presence.detach())}


def sampling_weights(frame, synthetic_share=.25, synthetic_sources=TRAIN_ONLY_SOURCES):
    """Per-row sampling weights: classes balanced, then groups balanced in class.

    Train-only synthetic rows share at most `synthetic_share` of each class, so
    thousands of generated images cannot drown the real photos. With no
    synthetic rows this is exactly the previous class/group balancing.
    """
    syn = frame.source.isin(synthetic_sources).to_numpy()
    present = frame.present.to_numpy()
    group = frame.group.to_numpy()
    weights = np.zeros(len(frame))
    for cls in (0, 1):
        in_class = present == cls
        for is_syn in (False, True):
            rows = in_class & (syn == is_syn)
            if not rows.any():
                continue
            other = (in_class & (syn != is_syn)).any()
            share = 1. if not other else (synthetic_share if is_syn else 1.-synthetic_share)
            _, inverse, counts = np.unique(group[rows], return_inverse=True, return_counts=True)
            weights[rows] = share/(len(counts)*counts[inverse])
    return weights


def make_loader(frame, cfg, train=False):
    sampler = None
    if train:
        # Long MIDV clips must not drown out local documents or negatives.
        # Balance classes, then physical-document/session groups within class.
        weights = sampling_weights(frame, cfg.synthetic_share)
        sampler = WeightedRandomSampler(weights, num_samples=len(frame), replacement=True)
    return DataLoader(CardDataset(frame, cfg, augment=train), batch_size=cfg.batch_size,
                      shuffle=False, sampler=sampler, num_workers=cfg.workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False)


@torch.inference_mode()
def predict_frame(model, frame, cfg, device):
    model.eval()
    values = {k: [] for k in ['coords', 'truth', 'present', 'size', 'prob', 'peak']}
    for batch in make_loader(frame, cfg):
        out = model(batch['image'].to(device))
        for key, value in [('coords', out['coords']), ('truth', batch['corners']),
                           ('present', batch['present']), ('size', batch['size']),
                           ('prob', out['presence_logit'].sigmoid()),
                           ('peak', out['heatmaps'].flatten(2).amax(-1))]:
            values[key].append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in values.items()}


def corner_errors(pred):
    scale = (pred['size']-1)/2
    dist = np.linalg.norm((pred['coords']-pred['truth'])*scale[:, None], axis=-1)
    return dist/np.linalg.norm(pred['size'], axis=-1)[:, None]


def geometry_valid(q, w, h):
    # Mirror active Gatebil services/id_card/ekyc.py geometry gates. Keep in
    # sync if application policy changes. Plausible geometry is not evidence.
    try:
        q = order_quad(q)
    except ValueError:
        return False
    if (q < [-.05*w, -.05*h]).any() or (q > [1.05*w, 1.05*h]).any():
        return False
    area = abs(cv2.contourArea(q))/(w*h)
    edges = np.linalg.norm(np.roll(q, -1, axis=0)-q, axis=1)
    if min(edges) < 1 or not .08 <= area <= .98:
        return False
    for i in range(4):
        a, b = q[i-1]-q[i], q[(i+1)%4]-q[i]
        angle = np.degrees(np.arccos(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)), -1, 1)))
        if not 35 <= angle <= 145:
            return False
    if any(max(edges[i], edges[i+2])/min(edges[i], edges[i+2]) > 2.5 for i in (0,1)):
        return False
    aspect = max(edges[0]+edges[2], edges[1]+edges[3])/min(edges[0]+edges[2], edges[1]+edges[3])
    return 1.15 <= aspect <= 2.20


def gate_mask(pred, presence_threshold, peak_threshold=.15, validator=None):
    validator = validator or geometry_valid
    geom = []
    for xy, size in zip(pred['coords'], pred['size']):
        q = (xy+1)/2*(size-1)
        geom.append(bool(validator(q, int(size[0]), int(size[1]))))
    return ((pred['prob'] >= presence_threshold)
            & (pred['peak'].min(1) >= peak_threshold) & np.array(geom))


def metrics(pred, threshold=None, peak_threshold=.15, validator=None, accepted_mask=None):
    pos = pred['present'] > .5
    err = corner_errors(pred)[pos]
    result = dict(n=len(pos), positives=int(pos.sum()), negatives=int((~pos).sum()),
                  mean_corner_error=float(err.mean()),
                  median_corner_error=float(np.median(err)),
                  all_corners_3pct=float((err.max(1) <= .03).mean()),
                  all_corners_6pct=float((err.max(1) <= .06).mean()))
    def corr(a, b):
        if len(a) < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return None
        return float(np.corrcoef(a, b)[0, 1])
    def areas(q):
        return .5*np.abs((q[...,0]*np.roll(q[...,1],-1,axis=1)
                          -q[...,1]*np.roll(q[...,0],-1,axis=1)).sum(1))
    pc, tc = pred['coords'][pos].mean(1), pred['truth'][pos].mean(1)
    pa, ta = areas(pred['coords'][pos]), areas(pred['truth'][pos])
    result.update(center_x_correlation=corr(pc[:,0],tc[:,0]),
                  center_y_correlation=corr(pc[:,1],tc[:,1]),
                  area_correlation=corr(pa,ta), scale_correlation=corr(np.sqrt(pa),np.sqrt(ta)))
    if threshold is not None:
        accepted = gate_mask(pred, threshold, peak_threshold, validator) if accepted_mask is None else accepted_mask
        good = corner_errors(pred).max(1) <= .06
        result.update(positive_acceptance=float(accepted[pos].mean()),
                      negative_false_accept_rate=float(accepted[~pos].mean()) if (~pos).any() else None,
                      accepted_positive_within_6pct=float(good[pos & accepted].mean())
                          if (pos & accepted).any() else None,
                      rejected_positive_count=int((pos & ~accepted).sum()))
    return result


def calibrate_presence(pred, peak_threshold=.15, max_false_accept=.01,
                       min_positive_accept=.5, min_accepted_accuracy=.95, validator=None):
    """Validation only; fail closed when no useful operating point exists."""
    rows = []
    base_gate = gate_mask(pred, 0., peak_threshold, validator)
    for threshold in np.linspace(0, 1, 201):
        accepted = base_gate & (pred['prob'] >= threshold)
        report = metrics(pred, float(threshold), peak_threshold, validator, accepted_mask=accepted)
        rows.append(dict(threshold=float(threshold), **report))
    table = pd.DataFrame(rows)
    eligible = table[(table.negative_false_accept_rate <= max_false_accept)
                     & (table.positive_acceptance >= min_positive_accept)
                     & (table.accepted_positive_within_6pct >= min_accepted_accuracy)]
    if eligible.empty:
        return None, table
    selected = eligible.sort_values(['positive_acceptance', 'threshold'],
                                     ascending=[False, False]).iloc[0]
    return float(selected.threshold), table


def constant_baseline(train, frame, cfg, device='cpu'):
    positives = train[train.present.eq(1)]
    coords = positives[XY].to_numpy(np.float32).reshape(-1,4,2)
    sizes = positives[['width','height']].to_numpy(np.float32)
    targets = 2*coords/(sizes[:,None]-1)-1
    # Fit once on training positives only; no validation/test target fitting.
    quad = np.median(targets, axis=0)
    sizes = frame[['width','height']].to_numpy(np.float32)
    coords = frame[XY].fillna(0).to_numpy(np.float32).reshape(-1,4,2)
    truth = 2*coords/(sizes[:,None]-1)-1
    truth[frame.present.eq(0)] = 0
    return dict(coords=np.repeat(quad[None], len(frame), axis=0),
                truth=truth, present=frame.present.to_numpy(np.float32), size=sizes)


def save_checkpoint(path, model, cfg, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(version='2.0', architecture=ARCH, config=asdict(cfg),
                    input_size=[cfg.width, cfg.height], keypoint_names=KEYPOINT_NAMES,
                    coordinate_convention='align_corners_width_minus_one',
                    normalization={'mean': MEAN.tolist(), 'std': STD.tolist(), 'color': 'RGB'},
                    model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    **metadata), path)


def load_checkpoint(path, device='cpu'):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt.get('architecture') != ARCH or ckpt.get('version') != '2.0':
        raise ValueError('Not a v2 checkpoint; do not silently load old architecture')
    cfg = Config(**ckpt['config'])
    model = CardNet(pretrained=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    return model.to(device).eval(), cfg, ckpt


def train_model(train, val, cfg, output, device=None, pretrained_backbone=True):
    seed_all(cfg.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = CardNet(pretrained=pretrained_backbone).to(device)  # NEVER use failed detector head
    optimizer = torch.optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': cfg.lr*.2},
        {'params': [p for n,p in model.named_parameters() if not n.startswith('backbone.')], 'lr': cfg.lr}
    ], weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
    loader = make_loader(train, cfg, train=True)
    history, best, stale = [], float('inf'), 0
    manifest_hash = hashlib.sha256(pd.concat([train, val]).to_csv(index=False).encode()).hexdigest()
    for epoch in range(cfg.epochs):
        model.train()
        total, count = 0., 0
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(batch['image'])
            loss, _ = loss_fn(out, batch, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; inspect data and labels')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach())*len(batch['present'])
            count += len(batch['present'])
        scheduler.step()
        report = metrics(predict_frame(model, val, cfg, device))
        row = dict(epoch=epoch+1, train_loss=total/count, **report)
        history.append(row)
        pd.DataFrame(history).to_csv(output/'history.csv', index=False)
        print(f"Epoch {epoch+1}: loss={total/count:.4f}, val MCE={report['mean_corner_error']:.4f}, "
              f"all@3%={report['all_corners_3pct']:.3f}, all@6%={report['all_corners_6pct']:.3f}")
        # Localization selects the checkpoint; presence operating point is a
        # separate validation decision. No peak confidence in model selection.
        if report['mean_corner_error'] < best:
            best, stale = report['mean_corner_error'], 0
            save_checkpoint(output/'best.pt', model, cfg, epoch=epoch+1,
                            val_metrics=report, train_val_manifest_sha256=manifest_hash,
                            deployment_approved=False)
        else:
            stale += 1
        if stale >= cfg.patience:
            break
    return load_checkpoint(output/'best.pt', device)[0], pd.DataFrame(history)


class V2Detector:
    """Gatebil compatible .detect() interface; retains .15 AND presence gates.

    Factory creates Gatebil's actual KeypointResult when available. Optional
    explicit policy is useful for evaluating candidates, not automatic rollout.
    """
    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None, confidence_threshold=.15):
        return cls(checkpoint_path, device, confidence_threshold)

    def __init__(self, checkpoint_path, device=None, confidence_threshold=.15):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model, self.cfg, ckpt = load_checkpoint(checkpoint_path, self.device)
        policy = ckpt.get('policy', {})
        if not policy.get('ready_for_integration', False):
            raise ValueError('No validated deployment policy; evaluate and export in notebook first')
        if confidence_threshold < .15:
            raise ValueError('Do not lower the existing .15 peak gate')
        self.confidence_threshold = max(confidence_threshold, policy['peak_threshold'])
        self.presence_threshold = policy['presence_threshold']
        self.input_size = (self.cfg.width, self.cfg.height)
        self.keypoint_names = KEYPOINT_NAMES

    @torch.inference_mode()
    def detect(self, image):
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('Expected RGB uint8 HxWx3; convert BGR at call site')
        h, w = image.shape[:2]
        out = self.model(preprocess(image, self.cfg)[None].to(self.device))
        xy = (out['coords'][0].cpu().numpy()+1)/2*np.array([w-1, h-1], np.float32)
        peak = out['heatmaps'][0].flatten(1).amax(-1).cpu().numpy()
        presence_probability = float(out['presence_logit'].sigmoid()[0])
        present = presence_probability >= self.presence_threshold
        valid = (peak >= self.confidence_threshold) & present
        args = dict(coords=xy, confidence=peak, heatmaps=out['heatmaps'][0].cpu().numpy(),
                    keypoint_names=KEYPOINT_NAMES, valid=valid, original_size=(w, h))
        try:
            from model.id_detector import KeypointResult
            result = KeypointResult(**args)
        except ImportError:
            result = StandaloneResult(**args)
        # Existing fields remain compatible; expose the new output for logging.
        result.presence_probability = presence_probability
        result.card_present = present
        return result

    def warmup(self):
        self.detect(np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8))

    def close(self):
        self.model.to('cpu')


class StandaloneResult(SimpleNamespace):
    @property
    def all_valid(self):
        return bool(self.valid.all())

    @property
    def n_keypoints(self):
        return 4

    def corner_points(self):
        return self.coords.astype(np.float32) if self.all_valid else None
