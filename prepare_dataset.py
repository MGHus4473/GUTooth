"""Prepare normal images, UV mappings and vertex labels from raw meshes."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import igl
from gutooth.preprocessing import preprocess
from gutooth.metrics import neighbors
from gutooth.utils import read, write, sha, preprocessing_id


def labels_for(path, n, label_dir=None):
    """Read a mesh's annotation and return N vertex labels in 0..16, or None if absent."""
    annotation = (
        label_dir / (path.stem + ".npy") if label_dir else path.with_suffix(".json")
    )
    if label_dir or not annotation.exists():
        if not label_dir:
            annotation = path.with_suffix(".npy")
        if not annotation.exists():
            return None
        labels = np.load(annotation)
        if labels.shape != (n,) or not np.isin(labels, np.arange(17)).all():
            raise ValueError(f"Expected vertex labels 0..16: {annotation}")
        return labels.astype(np.int16)
    obj = read(annotation)
    raw = np.asarray(obj["labels"])
    if raw.shape != (n,):
        raise ValueError(f"Label length mismatch: {annotation}")
    jaw = str(obj.get("jaw", path.stem.rsplit("_", 1)[-1])).lower()
    if jaw not in ["upper", "lower"]:
        raise ValueError("JSON FDI labels need upper/lower jaw identification")
    base = 10 if jaw == "upper" else 30
    allowed = {0, *range(base + 1, base + 9), *range(base + 11, base + 19)}
    if not set(np.unique(raw)) <= allowed:
        raise ValueError(f"Unexpected FDI labels: {annotation}")
    y = np.zeros(n, np.int16)
    for side in [0, 1]:
        for tooth in range(1, 9):
            y[raw == base + 10 * side + tooth] = tooth + 8 * side
    return y


def prepare_mesh(path, backend, threads, reference=None):
    """Prepare OBJ or 3D-IOSSeg PLY geometry while retaining its vertex order."""
    if path.suffix.lower() != ".ply":
        raw, _ = igl.read_triangle_mesh(str(path))
        arrays, report = preprocess(path, backend, threads, reference)
        return arrays, report, raw
    # Read the ASCII coordinates directly, preserving their decimal precision.
    with path.open() as stream:
        header = []
        for line in stream:
            header.append(line.strip())
            if line.strip() == "end_header":
                break
        if not header or header[0] != "ply" or "format ascii 1.0" not in header:
            raise ValueError("Expected an ASCII 3D-IOSSeg PLY mesh")
        counts = {
            s.split()[1]: int(s.split()[2])
            for s in header
            if s.startswith("element ")
        }
        raw = np.loadtxt(stream, max_rows=counts["vertex"], usecols=(0, 1, 2), ndmin=2)
        cells = np.loadtxt(
            stream, max_rows=counts["face"], usecols=(0, 1, 2, 3),
            dtype=np.int64, ndmin=2,
        )
    if not np.all(cells[:, 0] == 3):
        raise ValueError("Expected triangular PLY faces")
    faces = cells[:, 1:4]
    with TemporaryDirectory(prefix="gutooth-mesh-") as temporary:
        mesh = Path(temporary) / "mesh.obj"
        with mesh.open("w") as stream:
            np.savetxt(stream, raw, fmt="v %.17g %.17g %.17g")
            np.savetxt(stream, faces + 1, fmt="f %d %d %d")
        arrays, report = preprocess(mesh, backend, threads, reference)
    return arrays, report, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--labels", type=Path,
        help="Directory of preconverted same-stem vertex-label NPY files",
    )
    parser.add_argument(
        "--split", type=Path, default=Path(__file__).with_name("splits.json")
    )
    parser.add_argument(
        "--qem-backend", choices=["cpp", "python", "pyfqmr"], default="cpp"
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    split = read(args.split)
    if set(split["train"]) & set(split["test"]):
        raise ValueError("Training and testing cases overlap")
    paths = {}
    for p in args.source.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in [".obj", ".ply"]:
            continue
        if p.stem in paths:
            raise ValueError(f"Duplicate case name: {p.stem}")
        paths[p.stem] = p
    cases = split["train"] + split["test"]
    missing = set(cases) - set(paths)
    if missing:
        raise FileNotFoundError("Missing meshes: " + str(sorted(missing)[:10]))
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = preprocessing_id(args.qem_backend)
    if (args.output / "manifest.json").exists() and read(args.output / "manifest.json")[
        "preprocessing"
    ] != protocol:
        raise ValueError("Cache protocol differs; select a new output directory")
    write(
        args.output / "manifest.json",
        dict(preprocessing=protocol, split=split, source=str(args.source.resolve())),
    )
    for i, case in enumerate(cases):
        path = paths[case]
        dest = args.output / (case + ".npz")
        meta = args.output / (case + ".json")
        annotation = (
            args.labels / (case + ".npy") if args.labels else (
                path.with_suffix(".json")
                if path.with_suffix(".json").exists()
                else path.with_suffix(".npy")
            )
        )
        fingerprints = dict(
            mesh=sha(path), labels=sha(annotation) if annotation.exists() else None
        )
        spec = split.get("meshes", {}).get(case, {})
        for key, expected in [
            ("mesh", spec.get("mesh_sha256")),
            ("labels", spec.get("labels_sha256")),
        ]:
            if expected is not None and fingerprints[key] != expected:
                raise ValueError(f"{key} checksum mismatch: {case}")
        reference = spec.get("reference")
        if reference is not None:
            fingerprints["reference"] = reference
        if (
            dest.exists()
            and meta.exists()
            and read(meta).get("input_sha256") == fingerprints
        ):
            continue
        # Mesh -> normal image, valid pixels and original-vertex UV correspondence.
        arrays, report, raw = prepare_mesh(path, args.qem_backend, args.threads, reference)
        if "vertices" in spec and len(raw) != spec["vertices"]:
            raise ValueError(f"Vertex count mismatch: {case}")
        labels = labels_for(path, len(raw), args.labels)
        if labels is None:
            raise FileNotFoundError(f"Training/evaluation labels are missing: {path}")
        arrays.update(labels=labels, neighbors=neighbors(raw))
        temp = dest.with_name(dest.name + f".{os.getpid()}.tmp")
        with temp.open("wb") as stream:
            np.savez(stream, **arrays)
        temp.replace(dest)
        write(meta, dict(report, input_sha256=fingerprints))
        print(f"{i+1}/{len(cases)} {case}", flush=True)


if __name__ == "__main__":
    main()
