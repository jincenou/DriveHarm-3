"""Enhance one continuous, ordered camera clip with raw render history."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from harmonizer_training.backend import build_harmonizer, load_exported_weights
from harmonizer_training.recipe import DEFAULT_RECIPE, load_recipe

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def load_render(path, recipe, device):
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize(recipe.image_wh, Image.Resampling.LANCZOS)
        pixels = np.array(rgb)
    return (
        torch.from_numpy(pixels)
        .permute(2, 0, 1)
        .float()
        .div_(127.5)
        .sub_(1.0)
        .to(
            device=device,
            dtype=torch.bfloat16,
        )
    )


@torch.inference_mode()
def enhance_clip(model, frames, output_dir, recipe, device):
    history = deque(maxlen=recipe.history_frames)
    for path in frames:
        current = load_render(path, recipe, device)
        references = list(reversed(history)) if len(history) == recipe.history_frames else []
        inputs = torch.stack([current, *references], dim=1).unsqueeze(0)
        output = model(inputs)
        if output.shape != inputs.shape:
            raise RuntimeError(f"Expected model output {inputs.shape}, got {output.shape}")
        rgb = output[0, :, 0].float().mul(0.5).add(0.5).clamp(0, 1)
        pixels = rgb.mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        with (output_dir / f"{path.stem}.png").open("xb") as file:
            Image.fromarray(pixels).save(file, format="PNG")
        history.append(current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cosmos", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    frames = sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not frames:
        raise ValueError("The input clip contains no supported images")
    if args.input_dir.resolve() == args.output_dir.resolve() or len({p.stem for p in frames}) != len(frames):
        raise ValueError("Use a separate output directory and distinct frame basenames")
    if any((args.output_dir / f"{p.stem}.png").exists() for p in frames):
        raise FileExistsError("The output directory already contains frames from this clip")

    recipe = load_recipe(args.config)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This model runtime requires a CUDA device")
    with torch.cuda.device(device):
        model = build_harmonizer(args.cosmos, recipe.timestep, device)
        load_exported_weights(model, args.weights)
        model.to(device=device, dtype=torch.bfloat16).eval().set_eval()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        enhance_clip(model, frames, args.output_dir, recipe, device)


if __name__ == "__main__":
    main()
