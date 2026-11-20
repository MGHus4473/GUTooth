"""Train GUTooth on one GPU or with torchrun."""

import argparse
import math
import os
import signal
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from gutooth.model import GUTooth
from gutooth.data import Samples, collate, deform, global_order
from gutooth.metrics import metric, summarize
from gutooth.utils import read, write, seed, rng_state, restore_rng, save_checkpoint
from inference import predict_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/gutooth"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = read(args.config)
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world > 1
    if distributed:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        device = torch.device("cuda", local)
    else:
        device = torch.device(args.device)
    batch = int(config["batch_size"])
    micro = int(config["micro_batch_size"])
    if batch not in (4, 8) or batch % world:
        raise ValueError("Use global batch 4 or 8 divisible by the GPU count")
    local_batch = batch // world
    micro = min(micro, local_batch)
    if local_batch % micro:
        raise ValueError("micro_batch_size must divide the per-rank batch")
    accumulation = local_batch // micro
    manifest = read(args.cache / "manifest.json")
    split = manifest["split"]
    cases = split["train"]
    tests = split["test"]
    if len(cases) % 2 or len({c.rsplit("_", 1)[0] for c in cases}) < 4:
        raise ValueError("Training needs an even case count and at least four patients")
    if set(cases) & set(tests):
        raise ValueError("Train/test overlap")
    if manifest["preprocessing"]["backend"] != config["qem_backend"]:
        raise ValueError("Configured QEM backend does not match cache")
    config = dict(config, preprocessing=manifest["preprocessing"], split=split)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.output / "last.pt").exists():
        raise FileExistsError("Select a fresh output directory or use --resume")
    seed(config["seed"])
    model = GUTooth(args.sam_checkpoint, config["num_queries"]).to(device)
    groups = [
        dict(
            params=[
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith("b0.sam.")
            ],
            name="new",
            lr=config["new_lr"],
        ),
        dict(
            params=[
                p
                for n, p in model.named_parameters()
                if p.requires_grad and n.startswith("b0.sam.")
            ],
            name="decoder",
            lr=config["decoder_lr"],
        ),
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    seed(config["seed"] + rank)
    epoch = 1
    cursor = 0
    history = []
    loss_sum = 0.0
    seen = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["config"] != config or saved["world_size"] != world:
            raise ValueError("Resume configuration/world size differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch = saved["epoch"]
        cursor = saved["cursor"]
        history = saved["history"]
        loss_sum = saved["loss_sum"]
        seen = saved["seen"]
        restore_rng(saved["rng"][rank])
    runner = (
        DistributedDataParallel(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
        if distributed
        else model
    )
    frequency = np.zeros(16)
    for case in cases:
        with np.load(args.cache / (case + ".npz")) as z:
            y = z["labels"]
        frequency += np.asarray([np.any(y == k) for k in range(1, 17)])
    weights = np.minimum(2, np.sqrt(frequency.max() / np.maximum(frequency, 1)))
    stopped = [False]
    signal.signal(signal.SIGTERM, lambda *_: stopped.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stopped.__setitem__(0, True))
    if rank == 0:
        write(args.output / "config.json", config)

    def save():
        """Save model, optimizer, data cursor and per-rank RNG states for training recovery."""
        states = [None] * world
        if distributed:
            dist.all_gather_object(states, rng_state())
        else:
            states[0] = rng_state()
        if rank == 0:
            data = dict(
                model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                optimizer=optimizer.state_dict(),
                config=config,
                epoch=epoch,
                cursor=cursor,
                history=history,
                loss_sum=loss_sum,
                seen=seen,
                rng=states,
                world_size=world,
            )
            save_checkpoint(args.output / "resume_next.pt", data)
            if (args.output / "last.pt").exists():
                (args.output / "last.pt").replace(args.output / "previous.pt")
            (args.output / "resume_next.pt").replace(args.output / "last.pt")
        if distributed:
            dist.barrier()

    while epoch <= config["epochs"]:
        runner.train()
        # Build the same global view order on every rank, then assign each rank its slice.
        order = global_order(cases, epoch, config["seed"]).reshape(-1, batch)
        steps = len(order)
        ids = (
            order[cursor:, rank * local_batch : (rank + 1) * local_batch]
            .reshape(-1)
            .tolist()
        )
        dataset = Samples(args.cache, cases, epoch, weights, config["seed"])
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, ids),
            batch_size=micro,
            num_workers=config["workers"],
            pin_memory=device.type == "cuda",
            collate_fn=collate,
            generator=torch.Generator().manual_seed(config["seed"] + epoch + rank),
        )
        optimizer.zero_grad(set_to_none=True)
        values = []
        for index, rows in enumerate(loader):
            # Linear warmup followed by cosine decay, updated at each optimizer step.
            fraction = epoch - 1 + cursor / steps
            warm = config["warmup_epochs"]
            factor = (
                0.1 + 0.9 * fraction / warm
                if fraction < warm
                else config["min_lr_factor"]
                + (1 - config["min_lr_factor"])
                * (
                    1
                    + math.cos(math.pi * (fraction - warm) / (config["epochs"] - warm))
                )
                / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = (
                    config["decoder_lr" if group["name"] == "decoder" else "new_lr"]
                    * factor
                )
            complete = (index + 1) % accumulation == 0
            context = (
                runner.no_sync() if distributed and not complete else nullcontext()
            )
            with context:
                image, valid, uv, y, _ = deform(rows, device)
                loss, _ = runner(
                    image,
                    valid,
                    uv,
                    y,
                    rows["present"].to(device),
                    rows["classification_valid"].to(device),
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                (loss / accumulation).backward()
            values.append(float(loss.detach()))
            if not complete:
                continue
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                config["gradient_clip"],
                error_if_nonfinite=True,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            cursor += 1
            value = torch.tensor(np.mean(values), device=device, dtype=torch.float64)
            values = []
            if distributed:
                dist.all_reduce(value)
                value /= world
            loss_sum += float(value) * batch
            seen += batch
            if rank == 0 and cursor % 10 == 0:
                print(
                    f'Epoch {epoch}/{config["epochs"]} step {cursor}/{steps} loss {loss_sum/seen:.5f}',
                    flush=True,
                )
            stop = torch.tensor(int(stopped[0]), device=device)
            if distributed:
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if cursor % config["save_interval"] == 0 or stop.item():
                save()
            if stop.item():
                if distributed:
                    dist.destroy_process_group()
                return
        save()
        model.eval()
        before = rng_state()
        results = []
        try:
            for case in tests[rank::world]:
                with np.load(args.cache / (case + ".npz")) as z:
                    arrays = {
                        k: z[k]
                        for k in [
                            "image",
                            "valid",
                            "raw_uv",
                            "removed_raw",
                            "labels",
                            "neighbors",
                        ]
                    }
                prediction = predict_arrays(model, arrays, device)
                results.append(
                    dict(
                        case=case,
                        metrics=metric(
                            prediction["labels"], arrays["labels"], arrays["neighbors"]
                        ),
                    )
                )
            if distributed:
                gathered = [None] * world
                dist.all_gather_object(gathered, results)
                results = [r for part in gathered for r in part]
            results.sort(key=lambda row: row["case"])
            summary = summarize(results)
            entry = dict(
                epoch=epoch,
                metrics=summary,
                train_loss=loss_sum / max(seen, 1),
            )
            history.append(entry)
            if rank == 0:
                write(args.output / "history.json", history)
                write(
                    args.output / f"epoch_{epoch:03d}.json", dict(entry, cases=results)
                )
        finally:
            restore_rng(before)
        epoch += 1
        cursor = 0
        loss_sum = 0.0
        seen = 0
        save()
    if rank == 0:
        # Export only the final epoch's trainable parameters for inference.
        save_checkpoint(
            args.output / "final.pt",
            dict(
                model={
                    k: v.detach().cpu()
                    for k, v in model.named_parameters()
                    if v.requires_grad
                },
                config=config,
                epoch=config["epochs"],
                metrics=history[-1]["metrics"] if history else {},
            ),
        )
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
