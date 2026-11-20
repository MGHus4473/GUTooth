"""Load prepared scans and keep image augmentation aligned with vertex supervision."""

import hashlib
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F

ORDER = [8, 7, 6, 5, 4, 3, 2, 1, 9, 10, 11, 12, 13, 14, 15, 16]
BG = [20, 23, 30]


def curriculum(epoch):
    """Return augmentation strength and probabilities for full, wide and local views."""
    if epoch <= 5:
        return 0.0, np.array([0.8, 0.2, 0.0])
    if epoch <= 20:
        t = (epoch - 5) / 15
    elif epoch <= 90:
        t = 1.0
    elif epoch <= 110:
        t = 1 - 0.6 * (epoch - 90) / 20
    else:
        t = 0.4
    return t, np.array([0.8 - 0.6 * t, 0.2 + 0.25 * t, 0.35 * t])


def choose_crop(uv, y, eligible, rng, wide, weights):
    labels = [k for k in ORDER if np.any((y == k) & eligible)]
    low, high = (8, 12) if wide else (4, 8)
    if len(labels) < low:
        return None
    for _ in range(16):
        n = int(rng.integers(low, min(high, len(labels)) + 1))
        windows = [labels[i : i + n] for i in range(len(labels) - n + 1)]
        prob = np.array([np.mean([weights[k - 1] for k in w]) for w in windows])
        selected = windows[int(rng.choice(len(windows), p=prob / prob.sum()))]
        points = uv[eligible & np.isin(y, selected)]
        lo = points.min(0)
        hi = points.max(0)
        pad = (hi - lo) * rng.uniform(0.15, 0.25)
        rect = np.r_[np.maximum(0, lo - pad), np.minimum(1024, hi + pad)]
        inside = (
            eligible
            & (uv[:, 0] >= rect[0])
            & (uv[:, 1] >= rect[1])
            & (uv[:, 0] < rect[2])
            & (uv[:, 1] < rect[3])
        )
        if all(
            np.sum(inside & (y == k)) / max(np.sum(eligible & (y == k)), 1) >= 0.98
            for k in selected
        ):
            return rect, inside, selected
    return None


def field_bounds(field):
    # Bicubic displacement in destination pixels, checked densely before use.
    dense = (
        F.interpolate(
            torch.from_numpy(field)[None],
            (1024, 1024),
            mode="bicubic",
            align_corners=False,
        )[0]
        .permute(1, 2, 0)
        .numpy()
    )
    dy, dx = np.gradient(dense, axis=(0, 1))
    a = 1 + dx[..., 0]
    b = dy[..., 0]
    c = dx[..., 1]
    d = 1 + dy[..., 1]
    tr = a * a + b * b + c * c + d * d
    det = a * d - b * c
    disc = np.maximum(0, tr * tr - 4 * det * det) ** 0.5
    return (
        float(np.sqrt(np.maximum(0, (tr - disc) / 2)).min()),
        float(np.sqrt((tr + disc) / 2).max()),
        float(det.min()),
    )


class Samples(torch.utils.data.Dataset):
    """Read cached scans and produce four views per scan with 8,192 supervised vertices each."""
    def __init__(
        self, cache, cases, epoch, weights, seed=44, training=True, force=None
    ):
        self.cache = Path(cache)
        self.cases = cases
        self.epoch = epoch
        self.training = training
        self.force = force
        self.seed = seed
        self.weights = np.asarray(weights)

    def __len__(self):
        return 4 * len(self.cases)

    def __getitem__(self, index):
        case = self.cases[index // 4]
        view = index % 4
        with np.load(self.cache / (case + ".npz")) as data:
            uv = data["raw_uv"]
            y = data["labels"]
            eligible = ~data["removed_raw"]
            valid = data["valid"].astype(np.float32)
            image = data["image"].transpose(2, 0, 1).copy()
        eligible = (
            eligible
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < 1024)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < 1024)
        )
        rng = np.random.default_rng(
            int(
                hashlib.sha256(
                    f"{self.seed}:{self.epoch}:{case}:{view}".encode()
                ).hexdigest()[:16],
                16,
            )
        )
        strength, prob = curriculum(self.epoch)
        kind = int(rng.choice(3, p=prob)) if view % 2 and self.training else 0
        if self.force in ["wide", "crop"]:
            kind = 1 if self.force == "wide" else 2
        rect = np.array([0.0, 0.0, 1024.0, 1024.0])
        inside = eligible.copy()
        cropped = False
        selected = []
        if kind:
            crop = choose_crop(uv, y, eligible, rng, kind == 1, self.weights)
            if crop is not None:
                rect, inside, selected = crop
                cropped = True
        counts = np.array([np.sum(eligible & (y == k)) for k in range(1, 17)])
        visible = np.array([np.sum(inside & (y == k)) for k in range(1, 17)])
        fractions = visible / np.maximum(counts, 1)
        present = visible > 0
        classification_valid = present & (fractions >= 0.75)
        angle = 0.0
        scale = 1.0
        shear = 0.0
        m = np.eye(3)
        warp = False
        field = np.zeros((2, 5, 5), np.float32)
        bounds = (1.0, 1.0, 1.0)
        transform = self.training and (
            self.force is not None or rng.random() < 0.9 or cropped
        )
        if transform:
            angle = float(rng.uniform(-10 - 30 * strength, 10 + 30 * strength))
            if strength > 0 and self.epoch <= 90 and rng.random() < 0.25 * strength:
                angle = float(rng.uniform(-180, 180))
            if self.force == "large":
                angle = 90.0
            shear = float(rng.uniform(-8, 8)) * strength
            scale = float(
                rng.uniform(1 - 0.2 * max(strength, 0.3), 1 + 0.2 * max(strength, 0.3))
            )
            a = np.deg2rad(angle)
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            mat = rot @ np.array([[1, np.tan(np.deg2rad(shear))], [0, 1.0]])
            center = (rect[:2] + rect[2:]) / 2
            corners = (
                np.array(
                    [
                        [rect[0], rect[1]],
                        [rect[2], rect[1]],
                        [rect[0], rect[3]],
                        [rect[2], rect[3]],
                    ]
                )
                - center
            )
            extent = np.abs(corners @ mat.T).max(0)
            scale = min(scale * 1024 / max(rect[2:] - rect[:2]), 472 / max(extent))
            room = np.maximum(0, 472 - extent * scale)
            offset = rng.uniform(-1, 1, 2) * np.minimum(room, 81.92)
            m[:2, :2] = mat * scale
            m[:2, 2] = 512 + offset - m[:2, :2] @ center
            warp = (
                abs(angle) <= 30
                and strength > 0
                and (rng.random() < 0.25 * strength or self.force == "warp")
            )
        if warp:
            widths = [
                min(np.ptp(uv[inside & (y == k)], axis=0)) * scale
                for k in range(1, 17)
                if visible[k - 1] >= 2
            ]
            cap = 0.18 * float(np.median(widths)) if widths else 0
            amplitude = min(float(rng.uniform(6, 18)) * strength, cap)
            field = rng.uniform(-1, 1, (2, 5, 5)).astype(np.float32) * amplitude
            field[:, [0, -1], :] = 0
            field[:, :, [0, -1]] = 0
            for _ in range(8):
                bounds = field_bounds(field)
                if bounds[0] >= 0.75 and bounds[1] <= 1.25 and bounds[2] > 0:
                    break
                field *= 0.7
            else:
                field *= 0
                warp = False
                bounds = (1.0, 1.0, 1.0)
        ids = np.flatnonzero(inside)
        assert len(ids) > 0
        required = (
            np.concatenate(
                [
                    rng.choice(
                        np.flatnonzero(inside & (y == k)),
                        min(64, visible[k - 1]),
                        replace=False,
                    )
                    for k in range(1, 17)
                    if present[k - 1]
                ]
            )
            if present.any()
            else np.empty(0, dtype=int)
        )
        remaining = np.setdiff1d(ids, required, assume_unique=False)
        budget = 8192 - len(required)
        if len(ids) >= 8192:
            rest = rng.choice(remaining, budget, replace=False)
        else:
            rest = np.r_[remaining, rng.choice(ids, 8192 - len(ids), replace=True)]
        ids = np.r_[required, rest]
        rng.shuffle(ids)
        assert len(ids) == 8192
        assert set(y[ids][y[ids] > 0]) == set(np.flatnonzero(present) + 1)
        quality = 0
        if self.training and rng.random() < strength:
            quality = int(rng.choice(4, p=[0.55, 0.20, 0.20, 0.05]))
        axis = rng.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-8)
        meta = dict(
            case=case,
            view="ABCD"[view],
            cropped=cropped,
            crop_kind=["full", "wide", "local"][kind] if cropped else "full",
            selected_teeth=selected,
            angle=angle,
            scale=scale,
            shear=shear,
            elastic=warp,
            elastic_bounds=bounds,
            quality=quality,
            teeth=(np.flatnonzero(present) + 1).tolist(),
            numbering_teeth=(np.flatnonzero(classification_valid) + 1).tolist(),
            retained_fraction=fractions.tolist(),
        )
        return dict(
            image=torch.from_numpy(image),
            valid=torch.from_numpy(valid),
            uv=torch.from_numpy(uv[ids].copy()).float(),
            labels=torch.from_numpy(y[ids].copy()).long(),
            matrix=torch.tensor(m, dtype=torch.float32),
            field=torch.from_numpy(field),
            rect=torch.tensor(rect, dtype=torch.float32),
            present=torch.tensor(present),
            classification_valid=torch.tensor(classification_valid),
            quality=torch.tensor(quality),
            quality_axis=torch.tensor(axis, dtype=torch.float32),
            quality_angle=torch.tensor(float(rng.uniform(1, 3)) * np.pi / 180),
            resolution=torch.tensor(int(rng.integers(640, 1025))),
            blur=torch.tensor(float(rng.uniform(0.3, 0.7))),
            meta=meta,
        )


def collate(rows):
    """Stack sample tensors into a batch while retaining per-sample metadata."""
    return {
        k: [r[k] for r in rows] if k == "meta" else torch.stack([r[k] for r in rows])
        for k in rows[0]
    }


def deform(batch, device):
    """Apply aligned image/UV transforms; return images, valid masks, UVs, labels and metadata."""
    b = {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }
    bs = len(b["image"])
    yy, xx = torch.meshgrid(
        torch.arange(1024, device=device) + 0.5,
        torch.arange(1024, device=device) + 0.5,
        indexing="ij",
    )
    canvas = torch.stack([xx, yy], -1)[None].expand(bs, -1, -1, -1)
    field = F.interpolate(b["field"], (1024, 1024), mode="bicubic", align_corners=False)

    def disp(coords):
        return F.grid_sample(
            field, coords * (2 / 1024) - 1, align_corners=False, padding_mode="border"
        ).permute(0, 2, 3, 1)

    aff = canvas
    for _ in range(6):
        aff = canvas - disp(aff)
    inv = torch.linalg.inv(b["matrix"])
    source = (
        torch.einsum("bhwj,bkj->bhwk", aff, inv[:, :2, :2])
        + inv[:, :2, 2][:, None, None]
    )
    grid = source * (2 / 1024) - 1
    inside = (
        (source[..., 0] >= b["rect"][:, None, None, 0])
        & (source[..., 1] >= b["rect"][:, None, None, 1])
        & (source[..., 0] < b["rect"][:, None, None, 2])
        & (source[..., 1] < b["rect"][:, None, None, 3])
    )
    valid = (
        F.grid_sample(b["valid"][:, None], grid, mode="nearest", align_corners=False)[
            :, 0
        ]
        * inside
    )
    image = F.grid_sample(b["image"].float() / 255, grid, align_corners=False)
    bg = image.new_tensor(BG)[None, :, None, None] / 255
    image = torch.where(valid[:, None] > 0, image, bg)
    for i in range(bs):
        kind = int(b["quality"][i])
        v = valid[i : i + 1, None]
        rgb = image[i : i + 1]
        if kind == 1:
            normal = F.normalize(rgb * 2 - 1, dim=1)
            axis = b["quality_axis"][i][None, :, None, None].expand_as(normal)
            a = b["quality_angle"][i]
            normal = (
                normal * a.cos()
                + torch.cross(axis, normal, dim=1) * a.sin()
                + axis * (axis * normal).sum(1, keepdim=True) * (1 - a.cos())
            )
            new = (F.normalize(normal, dim=1) + 1) / 2
        elif kind in [2, 3]:
            normals = (rgb * 2 - 1) * v
            if kind == 2:
                size = int(b["resolution"][i])
                nv = F.interpolate(
                    F.interpolate(
                        v, (size, size), mode="bilinear", align_corners=False
                    ),
                    (1024, 1024),
                    mode="bilinear",
                    align_corners=False,
                )
                new = F.interpolate(
                    F.interpolate(
                        normals, (size, size), mode="bilinear", align_corners=False
                    ),
                    (1024, 1024),
                    mode="bilinear",
                    align_corners=False,
                ) / nv.clamp_min(1e-6)
            else:
                x = torch.arange(-2, 3, device=device)
                kernel = torch.exp(-x * x / (2 * b["blur"][i] ** 2))
                kernel /= kernel.sum()
                k = (kernel[:, None] * kernel[None, :])[None, None]
                new = F.conv2d(
                    normals, k.expand(3, 1, 5, 5), padding=2, groups=3
                ) / F.conv2d(v, k, padding=2).clamp_min(1e-6)
            new = (F.normalize(new, dim=1) + 1) / 2
        else:
            continue
        image[i : i + 1] = torch.where(v > 0, new, bg)
    points = (
        torch.einsum("bnj,bkj->bnk", b["uv"], b["matrix"][:, :2, :2])
        + b["matrix"][:, :2, 2][:, None]
    )
    points = points + disp(points[:, None])[:, 0]
    assert (
        torch.isfinite(image).all()
        and torch.isfinite(points).all()
        and points.min() >= 0
        and points.max() <= 1024
    )
    return image, valid, points, b["labels"], b["meta"]


def global_order(cases, epoch, seed=44):
    """Return reproducible view indices, grouping four different patients before GPU sharding."""
    rng = np.random.default_rng(seed + epoch)
    a = rng.permutation(len(cases))
    patients = np.array([c.rsplit("_", 1)[0] for c in cases])
    for i in range(0, len(a), 2):
        if patients[a[i]] == patients[a[i + 1]]:
            candidates = [
                j
                for j in range(len(a))
                if j not in [i, i + 1]
                and patients[a[j]] != patients[a[i]]
                and (patients[a[j ^ 1]] != patients[a[i + 1]])
            ]
            j = int(rng.choice(candidates))
            a[i + 1], a[j] = (a[j], a[i + 1])
    for offset in rng.permutation(np.arange(2, len(a), 2)):
        b = np.roll(a, int(offset))
        batch = np.stack([a[::2], a[1::2], b[::2], b[1::2]], 1)
        if all((len(set(patients[row])) == 4 for row in batch)):
            break
    else:
        b = rng.permutation(a)
        batch = np.stack([a[::2], a[1::2], b[::2], b[1::2]], 1)
        for _ in range(10000):
            bad = [i for i, row in enumerate(batch) if len(set(patients[row])) < 4]
            if not bad:
                break
            i = bad[0]
            j = int(rng.integers(len(batch)))
            ci = int(rng.integers(2, 4))
            cj = int(rng.integers(2, 4))
            trial = batch[[i, j]].copy()
            trial[0, ci], trial[1, cj] = (trial[1, cj], trial[0, ci])
            if i != j and all((len(set(patients[row])) == 4 for row in trial)):
                batch[i], batch[j] = trial
        assert all((len(set(patients[row])) == 4 for row in batch))
    order = batch * 2 + np.array([0, 0, 1, 1])
    assert sorted(order.flatten().tolist()) == list(range(2 * len(cases)))
    first = order // 2 * 4 + order % 2
    expanded = np.concatenate([first, first[rng.permutation(len(first))] + 2])
    expanded = expanded[rng.permutation(len(expanded))]
    assert sorted(expanded.flatten().tolist()) == list(range(4 * len(cases)))
    return expanded
