"""Measure training throughput and prepared-input inference on one GPU."""

import argparse
import platform
import time
from pathlib import Path
import numpy as np
import torch
from gutooth.data import Samples, collate, deform, global_order
from gutooth.model import load_model
from gutooth.utils import read, write, seed
from inference import predict_intermediate


def train_epoch(args, model, device, config, split):
    batch = args.batch_size
    micro = args.micro_batch_size or batch
    if batch not in (4, 8) or batch % micro:
        raise ValueError("Use batch size 4 or 8, divisible by micro_batch_size")
    frequency = np.zeros(16)
    for case in split["train"]:
        with np.load(args.cache / (case + ".npz")) as data:
            labels = data["labels"]
            frequency += np.array([np.any(labels == k) for k in range(1, 17)])
    weights = np.minimum(2, np.sqrt(frequency.max() / np.maximum(frequency, 1)))
    dataset = Samples(
        args.cache, split["train"], args.augmentation_epoch, weights, config["seed"]
    )
    order = global_order(
        split["train"], args.augmentation_epoch, config["seed"]
    ).reshape(-1, batch)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, order.ravel().tolist()),
        batch_size=micro,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    optimizer = torch.optim.AdamW(
        [
            dict(
                params=[
                    p
                    for n, p in model.named_parameters()
                    if p.requires_grad and not n.startswith("b0.sam.")
                ],
                lr=config["new_lr"],
            ),
            dict(
                params=[
                    p
                    for n, p in model.named_parameters()
                    if p.requires_grad and n.startswith("b0.sam.")
                ],
                lr=config["decoder_lr"],
            ),
        ],
        weight_decay=config["weight_decay"],
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    accumulation = batch // micro
    model.train()

    def update(iterator):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(accumulation):
            rows = next(iterator)
            image, valid, uv, labels, _ = deform(rows, device)
            loss, _ = model(
                image,
                valid,
                uv,
                labels,
                rows["present"].to(device),
                rows["classification_valid"].to(device),
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(
            trainable, config["gradient_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        return float(np.mean(losses))

    iterator = iter(loader)
    for _ in range(min(args.warmup, len(order))):
        update(iterator)
    del iterator
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    steps = min(args.steps, len(order)) if args.steps else len(order)
    losses = []
    start = time.perf_counter()
    iterator = iter(loader)
    for step in range(steps):
        losses.append(update(iterator))
        if (step + 1) % 50 == 0:
            print(f"Training step {step + 1}/{steps}", flush=True)
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    full_epoch = seconds * len(order) / steps
    return dict(
        mode="train",
        measured_steps=steps,
        epoch_steps=len(order),
        full_epoch_measured=steps == len(order),
        training_scans=len(split["train"]),
        augmented_views_per_epoch=4 * len(split["train"]),
        batch_size=batch,
        micro_batch_size=micro,
        workers=args.workers,
        augmentation_epoch=args.augmentation_epoch,
        warmup_steps=min(args.warmup, len(order)),
        measured_seconds=seconds,
        views_per_second=steps * batch / seconds,
        epoch_seconds=full_epoch,
        total_epochs=config["epochs"],
        estimated_total_training_seconds=full_epoch * config["epochs"],
        training_peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        mean_training_loss=float(np.mean(losses)),
        scope="input_loading_augmentation_forward_backward_optimizer; excludes preprocessing, evaluation, checkpoint saves and warmup",
        initialization="provided_checkpoint; updated only in memory",
    )


def inference(args, model, device, split):
    cases = split["test"][: args.steps] if args.steps else split["test"]
    if not cases:
        raise ValueError("The test split is empty")
    output = args.output.parent / (args.output.stem + "_predictions")
    output.mkdir(parents=True, exist_ok=True)
    model.eval()

    def predict(case, destination):
        with np.load(args.cache / (case + ".npz")) as data:
            arrays = {k: data[k] for k in ["image", "valid"]}
        prediction = predict_intermediate(model, arrays, device)
        np.savez(destination, **prediction)

    for i in range(args.warmup):
        predict(cases[i % len(cases)], output / "warmup.npz")
    (output / "warmup.npz").unlink(missing_ok=True)
    torch.cuda.synchronize(device)
    records = []
    for i, case in enumerate(cases):
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        predict(case, output / (case + ".npz"))
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        records.append(
            dict(
                case=case,
                seconds=seconds,
                peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
            )
        )
        if (i + 1) % 50 == 0:
            print(f"Inference {i + 1}/{len(cases)}", flush=True)
    durations = [r["seconds"] for r in records]
    return dict(
        mode="inference",
        batch_size=1,
        scans=len(cases),
        warmup_scans=args.warmup,
        mean_seconds=float(np.mean(durations)),
        median_seconds=float(np.median(durations)),
        p95_seconds=float(np.percentile(durations, 95)),
        total_seconds=float(sum(durations)),
        peak_allocated_gib=max(r["peak_allocated_gib"] for r in records),
        peak_reserved_gib=max(r["peak_reserved_gib"] for r in records),
        scope="loading prepared image and valid mask through saving float32 image-space predictions; includes image encoder; excludes model loading, geometry preprocessing, UV mapping and metrics",
        memory_definition="maximum PyTorch allocated bytes during batch-one inference, including model parameters",
        cases=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "inference"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
        required=True,
        help="Official SAM2.1 Hiera-B+ initialization checkpoint",
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--augmentation-epoch", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Limit optimizer steps or test scans; zero uses the full split",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("GPU efficiency measurements require CUDA")
    torch.cuda.set_device(device)
    config = read(args.config)
    seed(config["seed"])
    model, _ = load_model(args.checkpoint, device, args.sam_checkpoint)
    split = read(args.cache / "manifest.json")["split"]
    environment = dict(
        gpu=torch.cuda.get_device_name(device),
        python=platform.python_version(),
        pytorch=torch.__version__,
        cuda=torch.version.cuda,
        cpu_threads=torch.get_num_threads(),
    )
    try:
        result = (
            train_epoch(args, model, device, config, split)
            if args.mode == "train"
            else inference(args, model, device, split)
        )
    except torch.OutOfMemoryError:
        write(
            args.output,
            dict(
                status="out_of_memory",
                environment=environment,
                batch_size=args.batch_size,
                micro_batch_size=args.micro_batch_size or args.batch_size,
            ),
        )
        raise
    write(args.output, dict(status="completed", environment=environment, **result))
    print({k: v for k, v in result.items() if k != "cases"}, flush=True)


if __name__ == "__main__":
    main()
