"""Evaluate predictions on the original mesh vertices."""

import argparse
from pathlib import Path
import numpy as np
from gutooth.metrics import metric, summarize
from gutooth.utils import read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--dataset", choices=["teeth3ds", "3d-iosseg"], default="teeth3ds")
    args = parser.parse_args()
    manifest = read(args.cache / "manifest.json")
    rows = []
    for case in manifest["split"]["test"]:
        with np.load(args.cache / (case + ".npz")) as z:
            gt = z["labels"]
            near = z["neighbors"]
        with np.load(args.predictions / (case + ".npz")) as z:
            pred = z["labels"]
        if (
            pred.shape != gt.shape
            or near.shape != (len(gt), 10)
            or np.any(near == np.arange(len(gt))[:, None])
        ):
            raise ValueError(f"Invalid vertex alignment or k10 neighbors: {case}")
        rows.append(dict(case=case, metrics=metric(pred, gt, near)))
    result = dict(
        metrics=summarize(rows),
        cases=rows,
        boundary_k=10,
        boundary_excludes_self=True,
        label_matching=False,
    )
    if args.dataset == "3d-iosseg":
        names = {"OA": "OA", "Tall": "T-mIoU", "Dice": "Dice", "Ball": "B-IoU"}
        result["metrics"] = {label: result["metrics"][key] for key, label in names.items()}
        for row in rows:
            row["metrics"] = {label: row["metrics"][key] for key, label in names.items()}
    write(args.predictions / "metrics.json", result)
    for k, v in result["metrics"].items():
        print(k, "n/a" if v is None else f"{100*v:.2f}")


if __name__ == "__main__":
    main()
