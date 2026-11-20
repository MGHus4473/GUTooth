"""Configuration, checkpoint and reproducibility utilities."""

import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
import yaml


def read(path):
    path = Path(path)
    return (
        yaml.safe_load(path.read_text())
        if path.suffix in [".yaml", ".yml"]
        else json.loads(path.read_text())
    )


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state():
    state = dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
    )
    if torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def preprocessing_id(backend):
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in [
        "geometry.py",
        "preprocessing.py",
        "qem.py",
        "native.py",
        "build_native.py",
    ]:
        digest.update((root / name).read_bytes())
    for name in ["cpp/kernels.cpp", "cpp/qem_compact.cpp", "splits.json"]:
        digest.update((root.parent / name).read_bytes())
    return dict(
        backend=backend,
        version="1",
        target_faces=16000,
        progressive_halving=True,
        source_sha256=digest.hexdigest(),
        pyfqmr_version="0.5.0",
    )
