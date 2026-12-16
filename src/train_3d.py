"""Main model (Option A): 3D CNN on the whole volume with an auxiliary localizer heatmap, 5-fold CV.

Owner: Can

Needs the cached volumes from src/data.py and a GPU (Kaggle, see kaggle/train_3d_notebook.py, or a local GPU):
    python -m src.train_3d --volumes <folder with the volumes> --train-csv <train.csv> --out /kaggle/working
    python -m src.train_3d ... --aux-weight 0 --name 3d_noaux     # ablation: no localizer loss
    python -m src.train_3d ... --folds 0                          # quick experiment on fold 0 only

Input: every cached 160 x 192 x 192 volume (1 mm) is shrunk by --pool (default 2) to 80 x 96 x 96 (2 mm)
with two channels: the mean of each 2 x 2 x 2 block, and its maximum. The maximum keeps thin bright
vessels that the mean would blur away. All volumes are kept in memory (4,348 x 1.5 MB = 6.4 GB).

Auxiliary task: besides the 14 labels, Net3D predicts a heatmap with one channel per location. Its
target is a Gaussian around every localizer point (data/processed/localizers_vox.csv, from src/data.py)
and zero everywhere for negative series. This tells the model where the aneurysm is during training;
the hope is that it then looks at the vessels instead of at scanner and protocol details.
The classifier also gets the peak of every heatmap channel (Net3D, heat_peaks), so where the
heatmap finds something feeds the decision directly. With --aux-weight 0 (ablation) the model is
the same, only the heatmap is not trained on the localizer points.

Output in --out (<name> is --name, default 3d):
    oof_<name>.csv          out-of-fold predictions, same format as results/oof_b2.csv
    <name>_log.csv          losses, validation score and localization after every epoch, per fold
    <name>_args.json        the settings of the run
    models/<name>_fold<k>.pt  weights of the model of every fold (for the Kaggle submission)

As in B2, every fold is trained for a fixed number of epochs and the last model predicts the
validation fold (no best-epoch picking on the validation fold).
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.data import VOLUME_SHAPE, VOXEL_MM, load_volume, volume_paths
from src.models import Net3D
from src.train_b2 import LR_SWAP
from src.utils import (ID_COL, LABEL_COLS, LABEL_WEIGHTS, LOCATION_COLS, competition_score, cv_report,
                       load_folds, run_cv, save_oof)

MAX_POINTS = 5  # most localizer points of one series in train_localizers.csv
HEATMAP_STRIDE = 4  # input voxels per heatmap cell along every axis (Net3D)
HIT_MM = 15  # a heatmap peak this close to a localizer point counts as found
LOC_SWAP = torch.tensor(LR_SWAP[:len(LOCATION_COLS)])  # location channel after a left-right flip


def _pool_volume(path, pool):
    return pool_volume(load_volume(path), pool)


def pool_volume(volume, pool=2):
    """A volume of src.data (VOLUME_SHAPE, uint8) shrunk by `pool` along every axis: the model input,
    (2, D/pool, H/pool, W/pool) uint8, mean and max of the blocks. For the submission:
    Net3D()(torch.from_numpy(pool_volume(preprocess_series(folder)[0]))[None])."""
    d, h, w = (s // pool for s in volume.shape)
    blocks = volume.reshape(d, pool, h, pool, w, pool)
    mean = np.round(blocks.mean(axis=(1, 3, 5), dtype=np.float32)).astype(np.uint8)
    return np.stack([mean, blocks.max(axis=(1, 3, 5))])


def load_volumes(train, paths, pool=2, workers=None):
    """Pooled volumes of every series in train, in the same row order. paths: {SeriesInstanceUID: .npz path}.
    Series without a cached volume get zeros and ok = False."""
    assert all(s % pool == 0 for s in VOLUME_SHAPE), f"pool {pool} does not divide {VOLUME_SHAPE}"
    n = len(train)
    volumes = np.zeros((n, 2, *(s // pool for s in VOLUME_SHAPE)), np.uint8)
    ok = train[ID_COL].isin(paths).to_numpy()
    rows = np.nonzero(ok)[0]
    start = time.time()
    # Threads, not processes: np.load (zlib) and numpy release the GIL, and nothing has to be pickled
    with ThreadPoolExecutor(max_workers=workers or os.cpu_count()) as pool_:
        jobs = pool_.map(lambda uid: _pool_volume(paths[uid], pool), train[ID_COL].to_numpy()[rows])
        for i, (row, volume) in enumerate(zip(rows, jobs), 1):
            volumes[row] = volume
            if i % 500 == 0 or i == len(rows):
                print(f"Volumes: {i}/{len(rows)}, {time.time() - start:.0f} s")
    print(f"{(~ok).sum()} series have no cached volume, they get the training mean as prediction")
    return volumes, ok


def load_points(train, localizers_csv, pool=2):
    """Localizer points of every series in train, in input voxels of the pooled volume.

    Returns points (n, MAX_POINTS, 3) float32 (z, y, x), channel (n, MAX_POINTS) int64 (index in
    LOCATION_COLS) and valid (n, MAX_POINTS) bool. Unused slots have valid = False.
    """
    loc = pd.read_csv(localizers_csv)
    loc = loc[loc["inside"]].drop_duplicates([ID_COL, "location", "z", "y", "x"])  # 3 duplicated rows
    n = len(train)
    points = np.zeros((n, MAX_POINTS, 3), np.float32)
    channel = np.zeros((n, MAX_POINTS), np.int64)
    valid = np.zeros((n, MAX_POINTS), bool)
    row_of = pd.Series(np.arange(n), index=train[ID_COL])
    for uid, group in loc[loc[ID_COL].isin(row_of.index)].groupby(ID_COL):
        group = group.head(MAX_POINTS)
        row, k = row_of[uid], len(group)
        # Same mapping as the pooling: voxel centres
        points[row, :k] = (group[["z", "y", "x"]].to_numpy() + 0.5) / pool - 0.5
        channel[row, :k] = group["location"].map(LOCATION_COLS.index).to_numpy()
        valid[row, :k] = True
    print(f"Localizer points: {valid.sum()} in {valid.any(1).sum()} series")
    return points, channel, valid


class VolumeDataset(Dataset):
    """Rows `rows` of the in-memory arrays. Augmentation runs later on the GPU, for a whole batch."""

    def __init__(self, volumes, rows, labels=None, points=None):
        self.volumes, self.rows, self.labels = volumes, rows, labels
        self.points = points  # (points, channel, valid) or None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        x = torch.from_numpy(self.volumes[row])
        y = torch.zeros(len(LABEL_COLS)) if self.labels is None else torch.from_numpy(self.labels[i])
        if self.points is None:
            return x, y
        points, channel, valid = (torch.from_numpy(a[row]) for a in self.points)
        return x, y, points, channel, valid


def _plane_rotation(angle, i, j):
    """Rotation matrices (batch, 3, 3) that turn the plane of axes i and j by angle (radians)."""
    r = torch.eye(3, device=angle.device).repeat(len(angle), 1, 1)
    c, s = torch.cos(angle), torch.sin(angle)
    r[:, i, i], r[:, i, j], r[:, j, i], r[:, j, j] = c, -s, s, c
    return r


def augment(x, y, points, channel, valid, max_rotation=10, max_scale=0.1, max_shift=8, max_intensity=0.1):
    """Random augmentation of a batch on the GPU. x: float (B, C, D, H, W) with values 0-255.

    1. left-right flip for half of the batch: labels and location channels swap, x of the points mirrors
    2. rotation up to max_rotation degrees around every axis, scaling by up to max_scale, shift by up to
       max_shift voxels: one trilinear resampling. The points get the same transform.
    3. brightness and contrast change by up to max_intensity
    Returns x, y, points, channel, valid. A point that leaves the volume gets valid = False.
    """
    batch, device = len(x), x.device
    size = torch.tensor(x.shape[2:], dtype=torch.float32, device=device)  # (D, H, W) = (z, y, x)

    flip = torch.rand(batch, device=device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1, 1), x.flip(-1), x)
    y = torch.where(flip.view(-1, 1), y[:, LR_SWAP], y)
    channel = torch.where(flip.view(-1, 1), LOC_SWAP.to(device)[channel], channel)
    points = points.clone()
    points[..., 2] = torch.where(flip.view(-1, 1), size[2] - 1 - points[..., 2], points[..., 2])

    # Coordinates centred on the volume, in voxels (all voxels are cubes, so rotations stay rigid):
    # q = index + 0.5 - size / 2. A voxel of the output is read at q_in = M q_out + t of the input.
    angles = (torch.rand(batch, 3, device=device) * 2 - 1) * math.radians(max_rotation)
    m = _plane_rotation(angles[:, 0], 1, 2) @ _plane_rotation(angles[:, 1], 0, 2) @ _plane_rotation(angles[:, 2], 0, 1)
    m = m * (1 + (torch.rand(batch, 1, 1, device=device) * 2 - 1) * max_scale)
    t = (torch.rand(batch, 3, device=device) * 2 - 1) * max_shift

    # grid_sample works in coordinates from -1 to 1 (u = q / (size / 2)) and in (x, y, z) order
    half = size / 2
    theta = m * half.view(1, 1, 3) / half.view(1, 3, 1)
    rev = [2, 1, 0]
    theta = torch.cat([theta[:, rev][:, :, rev], (t / half)[:, rev, None]], dim=2)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    q_in = points + 0.5 - half
    q_out = torch.linalg.solve(m, (q_in - t[:, None]).transpose(1, 2)).transpose(1, 2)
    points = q_out - 0.5 + half
    valid = valid & ((points >= 0) & (points <= size - 1)).all(-1)

    contrast = 1 + (torch.rand(batch, 1, 1, 1, 1, device=device) * 2 - 1) * max_intensity
    brightness = (torch.rand(batch, 1, 1, 1, 1, device=device) * 2 - 1) * max_intensity * 255
    x = (x * contrast + brightness).clamp(0, 255)
    return x, y, points, channel, valid


def heatmap_targets(points, channel, valid, shape, sigma):
    """Target heatmaps (B, 13, *shape): a Gaussian (sigma in heatmap cells) with peak 1 at the cell of
    every valid point, in the channel of its location; 0 elsewhere."""
    centre = ((points + 0.5) / HEATMAP_STRIDE - 0.5).round()
    centre = torch.minimum(centre.clamp(min=0), torch.tensor(shape, device=points.device) - 1)
    grid = torch.meshgrid(*(torch.arange(s, device=points.device, dtype=torch.float32) for s in shape), indexing="ij")
    d2 = sum((g - centre[..., a, None, None, None]) ** 2 for a, g in enumerate(grid))  # (B, K, *shape)
    gauss = torch.exp(-d2 / (2 * sigma ** 2)) * valid[..., None, None, None]
    one_hot = F.one_hot(channel, len(LOCATION_COLS)).float()  # (B, K, 13)
    return (gauss[:, :, None] * one_hot[..., None, None, None]).amax(dim=1)


def heatmap_loss(logits, target, mask, alpha=2, beta=4):
    """Focal loss of CenterNet: almost all cells are empty, so easy empty cells count very little, and
    cells near a point (target between 0 and 1) are punished less for being high.
    mask (B,) leaves out series whose points are not all known. Normalized by the number of points."""
    logits = logits.float()
    p = torch.sigmoid(logits)
    pos = target == 1
    pos_term = (1 - p) ** alpha * F.logsigmoid(logits) * pos
    neg_term = (1 - target) ** beta * p ** alpha * F.logsigmoid(-logits) * ~pos
    per_series = -(pos_term + neg_term).sum(dim=(1, 2, 3, 4)) * mask
    n_points = (pos.sum(dim=(1, 2, 3, 4)) * mask).sum().clamp(min=1)
    return per_series.sum() / n_points


def heatmap_peaks(heatmap):
    """Position (B, 3) in input voxels of the highest cell over all channels of every heatmap."""
    shape = heatmap.shape[2:]
    index = heatmap.amax(dim=1).flatten(1).argmax(dim=1)
    cells = torch.stack(torch.unravel_index(index, shape), dim=1).float()
    return (cells + 0.5) * HEATMAP_STRIDE - 0.5


@torch.no_grad()
def predict(model, loader, device):
    """Probabilities averaged over the original and the left-right flipped volume (labels flipped back),
    and the heatmap peak of the original volume."""
    model.eval()
    probs, peaks = [], []
    for x, *_ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits, heatmap = model(x)
            logits_flip, _ = model(x.flip(-1))
        p = torch.sigmoid(logits.float())
        p_flip = torch.sigmoid(logits_flip.float())[:, LR_SWAP]
        probs.append(((p + p_flip) / 2).cpu().numpy())
        peaks.append(heatmap_peaks(heatmap.float()).cpu().numpy())
    return np.concatenate(probs), np.concatenate(peaks)


def localization(peaks, points, valid, pool):
    """Distance (mm) from the heatmap peak to the closest localizer point, for series with points.
    Returns (median distance, share of series with distance <= HIT_MM)."""
    has = valid.any(1)
    if not has.any():
        return np.nan, np.nan
    d = np.linalg.norm(points[has] - peaks[has, None], axis=2) * pool * VOXEL_MM
    d = np.where(valid[has], d, np.inf).min(axis=1)
    return float(np.median(d)), float((d <= HIT_MM).mean())


def make_fit_predict(volumes, ok, points, row_of, args, log):
    """fit_predict(train_part, valid_part) for src.utils.run_cv: trains one Net3D per fold.
    Folds that are not in args.folds return NaN (left out of the results)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_weights = torch.tensor(LABEL_WEIGHTS[LABEL_COLS].to_numpy() / LABEL_WEIGHTS.mean(), dtype=torch.float32, device=device)
    sigma = args.sigma_mm / (args.pool * VOXEL_MM * HEATMAP_STRIDE)  # in heatmap cells
    models_dir = Path(args.out) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    def fit_predict(train_part, valid_part):
        fold = int(valid_part["fold"].iloc[0])
        if args.folds is not None and fold not in args.folds:
            return np.full((len(valid_part), len(LABEL_COLS)), np.nan)
        torch.manual_seed(args.seed + fold)
        train_part = train_part[ok[train_part[ID_COL].map(row_of).to_numpy()]]
        valid_rows = valid_part[ID_COL].map(row_of).to_numpy()
        valid_ok = ok[valid_rows]

        loader_args = dict(batch_size=args.batch_size, num_workers=0, pin_memory=device.type == "cuda")
        train_loader = DataLoader(
            VolumeDataset(volumes, train_part[ID_COL].map(row_of).to_numpy(),
                          train_part[LABEL_COLS].to_numpy(np.float32), points),
            shuffle=True, drop_last=True, **loader_args)
        valid_loader = DataLoader(VolumeDataset(volumes, valid_rows[valid_ok]), **loader_args)

        model = Net3D(heat_peaks=not args.no_heat_peaks).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        # Learning rate: grows linearly over the first 10% of the steps (warmup), then cosine decay to 0
        total = args.epochs * len(train_loader)
        warmup = max(1, total // 10)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (
            (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))))
        scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

        # Series without a volume: training mean, like B0
        pred = np.tile(train_part[LABEL_COLS].mean().to_numpy(), (len(valid_part), 1))
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            model.train()
            cls_losses, aux_losses = [], []
            for batch in train_loader:
                x, y, pts, channel, valid = (b.to(device, non_blocking=True) for b in batch)
                x, y, pts, channel, valid = augment(x.float(), y, pts, channel, valid)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits, heatmap = model(x)
                # Same weights as the metric: Aneurysm Present counts as much as all 13 locations
                cls_loss = F.binary_cross_entropy_with_logits(logits.float(), y, weight=loss_weights)
                loss = cls_loss
                if args.aux_weight > 0:
                    target = heatmap_targets(pts, channel, valid, heatmap.shape[2:], sigma)
                    # A positive series with no point left inside the volume has no usable target
                    mask = ((y[:, -1] == 0) | valid.any(1)).float()
                    aux_loss = heatmap_loss(heatmap, target, mask)
                    loss = loss + args.aux_weight * aux_loss
                    aux_losses.append(aux_loss.item())
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                cls_losses.append(cls_loss.item())

            # Validation score after every epoch is only for the learning curve, not for choosing an epoch
            loc_median, loc_hit = np.nan, np.nan
            if valid_ok.any():
                pred[valid_ok], peaks = predict(model, valid_loader, device)
                loc_median, loc_hit = localization(peaks, points[0][valid_rows[valid_ok]],
                                                   points[2][valid_rows[valid_ok]], args.pool)
            score = competition_score(valid_part, pd.DataFrame(pred, columns=LABEL_COLS))
            row = {"fold": fold, "epoch": epoch, "cls_loss": np.mean(cls_losses),
                   "aux_loss": np.mean(aux_losses) if aux_losses else np.nan, "valid_score": score,
                   "loc_median_mm": loc_median, "loc_hit": loc_hit, "seconds": time.time() - start}
            log.append(row)
            print(f"fold {fold} epoch {epoch:2d}: cls loss {row['cls_loss']:.4f}, aux loss {row['aux_loss']:.3f}, "
                  f"valid score {score:.4f}, peak-point distance {loc_median:.0f} mm, "
                  f"hit <= {HIT_MM} mm {loc_hit:.2f}, {row['seconds']:.0f} s")
        torch.save(model.state_dict(), models_dir / f"{args.name}_fold{fold}.pt")
        return pred

    return fit_predict


def find_localizers(volumes_dir):
    """localizers_vox.csv next to the volumes (src/data.py and pack_volumes() put it there)."""
    hits = sorted(Path(volumes_dir).rglob("localizers_vox.csv"))
    if not hits:
        raise FileNotFoundError(f"no localizers_vox.csv under {volumes_dir}, use --localizers")
    return hits[0]


def main():
    parser = argparse.ArgumentParser(description="Train the main model (3D CNN + localizer heatmap) with 5-fold CV.")
    parser.add_argument("--volumes", required=True, help="folder with the cached volumes (or their zip archives)")
    parser.add_argument("--extract-to", help="where to unzip packed volumes (default: next to them)")
    parser.add_argument("--localizers", help="localizers_vox.csv (default: the one in --volumes)")
    parser.add_argument("--train-csv", default="data/raw/train.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--name", default="3d", help="name of the run in the output files")
    parser.add_argument("--folds", type=lambda s: [int(f) for f in s.split(",")], help="e.g. 0 or 0,1 (default: all)")
    parser.add_argument("--epochs", type=int, default=30, help="fold 0 with 20 epochs was still improving at the end")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--aux-weight", type=float, default=0.2, help="weight of the heatmap loss, 0 = no auxiliary task")
    parser.add_argument("--no-heat-peaks", action="store_true",
                        help="classifier without the heatmap peaks (the first version, fold 0: 0.652)")
    parser.add_argument("--sigma-mm", type=float, default=8.0, help="size of the Gaussian around a localizer point")
    parser.add_argument("--pool", type=int, default=2, help="shrink factor of the cached volumes (2: 2 mm voxels)")
    parser.add_argument("--workers", type=int, default=None, help="threads for loading the volumes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="only the first N series (for a test run)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}_args.json").write_text(json.dumps(vars(args), indent=2))

    train = pd.read_csv(args.train_csv)
    folds = load_folds()
    if args.limit:
        train = train.head(args.limit)
    folds = folds[folds[ID_COL].isin(train[ID_COL])]
    volumes, ok = load_volumes(train, volume_paths(args.volumes, args.extract_to), args.pool, args.workers)
    points = load_points(train, args.localizers or find_localizers(args.volumes), args.pool)
    row_of = pd.Series(np.arange(len(train)), index=train[ID_COL])

    log = []
    start = time.time()
    oof = run_cv(train, make_fit_predict(volumes, ok, points, row_of, args, log), folds=folds)
    oof = oof.dropna(subset=LABEL_COLS)  # folds left out with --folds
    print(f"Training done in {(time.time() - start) / 60:.1f} min")

    path = save_oof(oof, args.name, results_dir=out)
    pd.DataFrame(log).round(5).to_csv(out / f"{args.name}_log.csv", index=False)
    print(f"Saved {path}, {out / f'{args.name}_log.csv'} and the weights in {out / 'models'}")

    report = cv_report(train[train[ID_COL].isin(oof[ID_COL])], oof)
    for name, table in report.items():
        print(f"\n{name}\n{table.round(4).to_string()}")


if __name__ == "__main__":
    main()
