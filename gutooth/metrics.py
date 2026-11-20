"""Direct tooth-label and original-vertex boundary metrics."""

import numpy as np
from sklearn.neighbors import NearestNeighbors


def metric(pred, gt, near):
    """Score aligned vertex labels using neighbour indices; return direct-label metrics."""
    teeth = np.unique(gt[gt > 0])
    per = {}
    for c in teeth:
        a = pred == c
        b = gt == c
        tp = np.count_nonzero(a & b)
        per[int(c)] = (
            tp / max(np.count_nonzero(a | b), 1),
            2 * tp / max(a.sum() + b.sum(), 1),
        )
    pb = np.any(pred[near] != pred[:, None], 1)
    gb = np.any(gt[near] != gt[:, None], 1)
    return dict(
        OA=float(np.mean(pred == gt)),
        Tall=float(np.mean([x[0] for x in per.values()])) if per else 0.0,
        Ball=float(np.count_nonzero(pb & gb) / max(np.count_nonzero(pb | gb), 1)),
        Dice=float(np.mean([x[1] for x in per.values()])) if per else 0.0,
        per_tooth={str(c): dict(iou=v[0], dice=v[1]) for c, v in per.items()},
        **{
            f"T{i}/{i + 8}": (
                float(np.mean([v[0] for c, v in per.items() if (c - 1) % 8 == i - 1]))
                if any(((c - 1) % 8 == i - 1 for c in per))
                else None
            )
            for i in range(1, 9)
        },
    )


def neighbors(vertices, k=10):
    """Return (N, k) nearest-neighbour vertex indices, excluding each vertex itself."""
    if len(vertices) <= k:
        raise ValueError("At least eleven vertices are required for k=10")
    points = np.asarray(vertices, np.float32)
    candidates = (
        NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree", n_jobs=1)
        .fit(points)
        .kneighbors(points, return_distance=False)
    )
    return np.asarray([row[row != i][:k] for i, row in enumerate(candidates)], np.int32)


def summarize(rows):
    """Average scan-level scores, omitting missing tooth-type groups."""
    names = ["OA", "Tall", "Ball", "Dice"] + [f"T{i}/{i+8}" for i in range(1, 9)]
    result = {}
    for name in names:
        values = [
            row["metrics"][name] for row in rows if row["metrics"].get(name) is not None
        ]
        result[name] = float(np.mean(values)) if values else None
    return result
