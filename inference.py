"""Segment a raw mesh or a prepared dataset using a GUTooth checkpoint."""

import argparse
import time
from pathlib import Path
import numpy as np
import torch
from gutooth.model import load_model
from gutooth.preprocessing import preprocess
from gutooth.utils import read, write, seed


@torch.inference_mode()
def predict_intermediate(model, arrays, device):
    """Return image-space predictions before original-vertex mapping."""
    image = (
        torch.from_numpy(arrays["image"].copy())
        .permute(2, 0, 1)[None]
        .to(device)
        .float()
        / 255
    )
    valid = torch.from_numpy(arrays["valid"].copy()).to(device).float()[None]
    outputs, _ = model(image, valid)
    out = outputs[0]
    return {
        name: out[name].float().cpu().numpy()
        for name in ["masks", "classes", "existence"]
    }


@torch.inference_mode()
def predict_arrays(model, arrays, device):
    """Map prepared image predictions back to labels and instance IDs in raw vertex order."""
    image = (
        torch.from_numpy(arrays["image"].copy())
        .permute(2, 0, 1)[None]
        .to(device)
        .float()
        / 255
    )
    valid = torch.from_numpy(arrays["valid"].copy()).to(device).float()[None]
    uv = torch.from_numpy(arrays["raw_uv"].copy()).to(device).float()
    outputs, features = model(image, valid)
    out = outputs[0]
    logits = model.b0.point_logits(out, features, {}, uv).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite prediction logits")
    # Each vertex selects its highest-logit query, with a zero-logit background slot.
    instances = (
        torch.cat([logits.new_zeros(1, len(uv)), logits], 0)
        .topk(2, dim=0)
        .indices[0]
        .cpu()
        .numpy()
    )
    instances[arrays["removed_raw"]] = 0
    labels = np.r_[0, out["classes"].float().argmax(-1).cpu().numpy() + 1][instances]
    return dict(labels=labels.astype(np.uint8), instances=instances.astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path)
    group.add_argument("--cache", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
        required=True,
        help="Official SAM2.1 Hiera-B+ initialization checkpoint",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--qem-backend", choices=["cpp", "python", "pyfqmr"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--intermediate-only",
        action="store_true",
        help="Save image-space logits before UV mapping",
    )
    args = parser.parse_args()
    seed(44)
    device = torch.device(args.device)
    model, config = load_model(args.checkpoint, device, args.sam_checkpoint)
    backend = args.qem_backend or config.get("qem_backend", "cpp")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    if args.cache:
        manifest = read(args.cache / "manifest.json")
        actual = manifest["preprocessing"]["backend"]
        if actual != backend:
            raise ValueError(
                f"Cache uses {actual}; choose a matching cache or explicitly --qem-backend {actual}"
            )
        cases = manifest["split"]["test"]
    else:
        cases = [args.input.stem]
    for case in cases:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        if args.cache:
            with np.load(args.cache / (case + ".npz")) as z:
                keys = (
                    ["image", "valid"]
                    if args.intermediate_only
                    else ["image", "valid", "raw_uv", "removed_raw"]
                )
                arrays = {k: z[k] for k in keys}
            preparation = None
        else:
            arrays, preparation = preprocess(args.input, backend, args.threads)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
        predict = predict_intermediate if args.intermediate_only else predict_arrays
        prediction = predict(model, arrays, device)
        np.savez(args.output / (case + ".npz"), **prediction)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        records.append(
            dict(
                case=case,
                inference_seconds=time.perf_counter() - start,
                preprocessing=preparation,
            )
        )
        print(case, flush=True)
    write(
        args.output / "run.json",
        dict(
            qem_backend=backend,
            prediction_domain=(
                "image" if args.intermediate_only else "original_vertices"
            ),
            timing=(
                "prepared_input_loading_to_prediction_save"
                if args.cache
                else "prepared_arrays_to_prediction_save"
            ),
            cases=records,
        ),
    )


if __name__ == "__main__":
    main()
