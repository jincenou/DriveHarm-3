"""Eight-rank fine-tuning with NVIDIA's Harmonizer and the paper objective."""

import argparse
import json
import os
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from harmonizer_training.backend import DEFAULT_UPSTREAM, build_harmonizer, load_exported_weights, load_initial_weights
from harmonizer_training.data import SMOKE_STEPS, file_digest, image_keys, json_lines, verify_image
from harmonizer_training.paper_loss import HarmonizerPaperLoss, estimate_gt_flow, load_raft
from harmonizer_training.recipe import DEFAULT_RECIPE, load_recipe


class ScheduledFrames(Dataset):
    def __init__(self, rows, images, recipe, first_step=1, ready_file=None):
        self.rows = rows
        self.images = images
        self.image_wh = recipe.image_wh
        self.history_frames = recipe.history_frames
        self.first_step = first_step
        self.ready_file = ready_file

    def __len__(self):
        return len(self.rows)

    def image(self, key):
        with Image.open(self.images / key) as raw:
            if raw.size != self.image_wh:
                raise ValueError(f"Unexpected staged size {raw.size} for {key}")
            image = np.asarray(raw.convert("RGB"), dtype=np.uint8).copy()
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(127.5).sub_(1.0)

    def window(self, keys, history):
        if len(keys) != (1 if history < self.history_frames else 1 + self.history_frames):
            raise ValueError("Invalid packed history length for this anchor")
        return torch.stack([self.image(key) for key in keys], dim=1)

    def __getitem__(self, index):
        if self.ready_file is not None:
            required_step = self.first_step + index
            while int(self.ready_file.read_text()) < required_step:
                time.sleep(1)
        row = self.rows[index]
        result = {
            "inputs": self.window(row["inputs"], row["history"]),
            "gt": self.image(row["gt"]),
            "previous_inputs": None,
            "previous_gt": None,
        }
        if row["previous_inputs"] and row["previous_gt"]:
            if row["history"] < self.history_frames:
                raise ValueError("A single-frame example contains a temporal loss input")
            result["previous_inputs"] = self.window(row["previous_inputs"], row["previous_history"])
            result["previous_gt"] = self.image(row["previous_gt"])
        return result


class FramePredictions(nn.Module):
    def __init__(self, harmonizer, recompute_previous):
        super().__init__()
        self.harmonizer = harmonizer
        self.recompute_previous = recompute_previous

    def forward(self, current, previous=None):
        previous_prediction = None
        if previous is not None:
            if self.recompute_previous:
                previous_prediction = checkpoint(self.harmonizer, previous, use_reentrant=False)
            else:
                previous_prediction = self.harmonizer(previous)
            previous_prediction = self.current_slot(previous_prediction, previous)
        current_prediction = self.current_slot(self.harmonizer(current), current)
        return current_prediction, previous_prediction

    @staticmethod
    def current_slot(output, inputs):
        if output.shape != inputs.shape:
            raise ValueError(f"Unexpected Harmonizer output shape {output.shape}, expected {inputs.shape}")
        return output[:, :, 0]


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        state = type(value)((key, cpu_state(item)) for key, item in value.items())
        if hasattr(value, "_metadata"):
            state._metadata = value._metadata
        return state
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(item) for item in value)
    return value


def write_status(path, status):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(path)


def save_atomic(path, value):
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("xb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    if not zipfile.is_zipfile(temporary):
        raise ValueError(f"Invalid temporary checkpoint {temporary}")
    temporary.replace(path)
    return file_digest(path)


def rng_state(device):
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def checkpoint_step(output, step, bare, optimizer, scheduler, contract, accelerator, group):
    rng = [None] * contract["world_size"]
    dist.all_gather_object(rng, rng_state(accelerator.device), group=group)
    if accelerator.is_main_process:
        model_file = output / f"model_{step}.pkl"
        state_file = output / f"training_state_{step}.pt"
        model_hash = save_atomic(
            model_file,
            {
                "state_dict_unet": cpu_state(bare.harmonizer.unet.state_dict()),
                "state_dict_vae": cpu_state(bare.harmonizer.trainable_vae.state_dict()),
            },
        )
        state_hash = save_atomic(
            state_file,
            {
                "step": step,
                "sampling_cursor": step * contract["world_size"],
                "contract": contract,
                "model_file": model_file.name,
                "model_sha256": model_hash,
                "optimizer": cpu_state(optimizer.state_dict()),
                "scheduler": scheduler.state_dict(),
                "rng_by_rank": rng,
            },
        )
        write_status(
            output / f"checkpoint_{step}.json",
            {
                "step": step,
                "weight_sha256": model_hash,
                "state_sha256": state_hash,
                "weights": model_file.name,
                "training_state": state_file.name,
            },
        )
        accelerator.print(f"Saved global step {step} to {model_file}", flush=True)
    dist.barrier(group=group)


def build_model(args, device, recipe, recompute_previous):
    harmonizer = build_harmonizer(args.cosmos, recipe.timestep, device, args.upstream_src)
    load_initial_weights(harmonizer, args.initial)
    harmonizer.trainable_vae = harmonizer._inner_vae()
    harmonizer.set_train()
    harmonizer.to(device=device, dtype=torch.bfloat16)
    return FramePredictions(harmonizer, recompute_previous)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-src", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--config", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--cosmos", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "train"), required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recompute-previous", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ready-file", type=Path)
    return parser.parse_args()


def inspect_schedule(args, steps, recipe):
    receipt_name = "SMOKE_DATA.json" if args.phase == "smoke" else "DATA.json"
    receipt = json.loads((args.data / receipt_name).read_text())
    schedule = args.data / f"{args.phase}.jsonl"
    fingerprint = file_digest(schedule)
    if fingerprint != receipt[f"{args.phase}_schedule_sha256"]:
        raise ValueError("Sample schedule digest mismatch")
    rows = list(json_lines(schedule))
    if len(rows) != steps * recipe.world_size:
        raise ValueError("Schedule does not cover the requested training updates")
    if args.phase == "train" and (
        tuple(receipt["size_wh"]) != recipe.image_wh
        or receipt["seed"] != recipe.seed
        or receipt["world_size"] != recipe.world_size
        or receipt["storm_gap_us"] != recipe.storm_gap_us
    ):
        raise ValueError("Prepared data settings differ from the training recipe")
    return rows, fingerprint, receipt["image_sha256"]


def verify_training_inputs(args, recipe, rows, hashes):
    if file_digest(args.initial) != recipe.initial_sha256:
        raise ValueError("Initial checkpoint digest differs from the recipe")
    if args.ready_file is not None:
        ready = int(args.ready_file.read_text())
        if not 0 < ready * recipe.world_size <= len(rows):
            raise ValueError("Invalid number of ready training steps")
        rows = rows[: ready * recipe.world_size]
    keys = sorted(image_keys(rows))
    with ThreadPoolExecutor(max_workers=12) as pool:
        for _ in pool.map(lambda key: verify_image(args.data / "images", key, hashes[key]), keys):
            pass
    print(f"Verified {len(keys)} staged RGB images", flush=True)


def parameter_probes(module):
    live = [p for p in module.parameters() if p.requires_grad and p.grad is not None]
    if not live:
        raise RuntimeError("A required component received no gradients")
    probes = []
    for parameter in live[:: max(1, len(live) // 32)][:32]:
        sampled = parameter.detach().flatten()[:: max(1, parameter.numel() // 2048)][:2048]
        probes.append((sampled, sampled.clone()))
    return probes


def main():
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, set_seed

    args = parse_args()
    recipe = load_recipe(args.config)
    recompute_previous = recipe.recompute_previous if args.recompute_previous is None else args.recompute_previous
    steps, interval = (
        (SMOKE_STEPS, SMOKE_STEPS // 2)
        if args.phase == "smoke"
        else (
            recipe.steps,
            recipe.checkpoint_interval,
        )
    )
    end = args.stop_after or steps
    if end < 1 or end > steps or end % interval:
        raise ValueError("Stop only at one of the scheduled checkpoints")

    accelerator = Accelerator(
        mixed_precision=recipe.precision,
        kwargs_handlers=[
            DistributedDataParallelKwargs(
                find_unused_parameters=True,
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            ),
            InitProcessGroupKwargs(timeout=timedelta(minutes=25)),
        ],
    )
    if accelerator.num_processes != recipe.world_size or accelerator.device.type != "cuda":
        raise RuntimeError(f"Run with {recipe.world_size} CUDA processes")
    group = dist.new_group(backend="gloo", timeout=timedelta(minutes=25))
    rank = accelerator.process_index
    set_seed(recipe.seed, device_specific=True)
    rows, fingerprint, hashes = inspect_schedule(args, steps, recipe)
    contract = {
        "schedule": fingerprint,
        "phase": args.phase,
        "steps": steps,
        "world_size": recipe.world_size,
        "image_wh": list(recipe.image_wh),
        "history": recipe.history_frames,
        "learning_rate": recipe.learning_rate,
        "seed": recipe.seed,
        "timestep": recipe.timestep,
        "initial": str(args.initial),
        "recompute_previous": recompute_previous,
    }
    if accelerator.is_main_process:
        verify_training_inputs(args, recipe, rows, hashes)
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "STATUS.json").exists() and args.resume is None:
            raise FileExistsError(f"An earlier run exists at {args.output}")
        write_status(args.output / "STATUS.json", {"state": "initializing", "config": contract, "uid": os.getuid()})
    dist.barrier(group=group)

    network = build_model(args, accelerator.device, recipe, recompute_previous)
    params = [parameter for parameter in network.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=recipe.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    criterion = HarmonizerPaperLoss.from_torchvision(accelerator.device)
    raft = load_raft(accelerator.device)
    start = 0
    resume_rng = None
    if args.resume is not None:
        resumed = torch.load(args.resume, map_location="cpu", mmap=True, weights_only=False)
        start = resumed["step"]
        if (
            resumed["contract"] != contract
            or resumed["sampling_cursor"] != start * recipe.world_size
            or not 0 < start < end
        ):
            raise ValueError("Resume state does not match the requested phase and sample order")
        model_path = args.resume.parent / resumed["model_file"]
        if accelerator.is_main_process and file_digest(model_path) != resumed["model_sha256"]:
            raise ValueError("Saved model digest mismatch")
        load_exported_weights(network.harmonizer, model_path)
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        resume_rng = resumed["rng_by_rank"][rank]
        del resumed
    network, optimizer = accelerator.prepare(network, optimizer)
    bare = accelerator.unwrap_model(network)
    if resume_rng is not None:
        restore_rng(resume_rng, accelerator.device)
    local_rows = rows[start * recipe.world_size + rank : end * recipe.world_size : recipe.world_size]
    data = ScheduledFrames(local_rows, args.data / "images", recipe, start + 1, args.ready_file)
    loader = DataLoader(
        data,
        batch_size=None,
        num_workers=args.workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(recipe.seed + rank),
    )
    optimizer.zero_grad(set_to_none=True)
    run_start = time.monotonic()

    def on_device(tensor):
        return tensor[None].to(accelerator.device, non_blocking=True)

    with (args.output / f"rank{rank}.jsonl").open("a", buffering=1) as log:
        for step, row, batch in zip(range(start + 1, end + 1), local_rows, loader, strict=True):
            current, gt = on_device(batch["inputs"]), on_device(batch["gt"])
            previous = on_device(batch["previous_inputs"]) if batch["previous_inputs"] is not None else None
            flow = estimate_gt_flow(raft, gt, on_device(batch["previous_gt"])) if previous is not None else None
            prediction, previous_prediction = network(current, previous)
            loss, terms = criterion(prediction, gt, previous_prediction=previous_prediction, flow=flow)
            finite = accelerator.reduce(loss.detach().isfinite().to(torch.int32), reduction="sum")
            if int(finite) != recipe.world_size:
                raise FloatingPointError(f"Nonfinite loss at global step {step}")
            accelerator.backward(loss)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            probes = {}
            if step == start + 1:
                probes = {
                    "DiT": parameter_probes(bare.harmonizer.unet),
                    "VAE": parameter_probes(bare.harmonizer.trainable_vae),
                }
            optimizer.step()
            if accelerator.optimizer_step_was_skipped:
                raise FloatingPointError(f"Optimizer unexpectedly skipped global step {step}")
            changed = {
                name: sum(not torch.equal(after, before) for after, before in tensors)
                for name, tensors in probes.items()
            }
            if changed and min(changed.values()) == 0:
                raise RuntimeError(f"Missing first-update parameter change: {changed}")
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            entry = {
                "step": step,
                "rank": rank,
                "uid": os.getuid(),
                "domain": row["domain"],
                "id": row["id"],
                "history": row["history"],
                "V": current.shape[2],
                "previous_id": row["previous_id"],
                "previous_V": previous.shape[2] if previous is not None else None,
                "visible": flow.visible.float().mean().item() if flow is not None else None,
                "loss": loss.item(),
                "grad_norm": norm.item(),
                **{k: v.item() for k, v in terms.items()},
                "peak_memory_bytes": torch.cuda.max_memory_allocated(accelerator.device),
                "elapsed_seconds": time.monotonic() - run_start,
            }
            if changed:
                entry["updated_probe_tensors"] = changed
            log.write(json.dumps(entry) + "\n")
            if accelerator.is_main_process:
                if step <= start + 5 or step % 20 == 0:
                    accelerator.print(json.dumps(entry), flush=True)
                    write_status(args.output / "STATUS.json", {"state": "running", **entry})
            if step % interval == 0:
                checkpoint_step(args.output, step, bare, optimizer, scheduler, contract, accelerator, group)
    if accelerator.is_main_process:
        write_status(
            args.output / "STATUS.json",
            {
                "state": "complete" if end == steps else "checkpointed",
                "step": end,
                "config": contract,
                "world_size": recipe.world_size,
                "elapsed_seconds": time.monotonic() - run_start,
            },
        )
    dist.barrier(group=group)
    accelerator.end_training()


if __name__ == "__main__":
    main()
