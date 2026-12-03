"""Verify a contiguous, locally available prefix of the training schedule."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harmonizer_training.data import file_digest, image_keys, json_lines, verify_image
from harmonizer_training.recipe import DEFAULT_RECIPE, load_recipe

CHUNK_STEPS = 40


def plan(data, staging, hashes, receipt, recipe):
    schedule = data / "train.jsonl"
    if file_digest(schedule) != receipt["train_schedule_sha256"]:
        raise ValueError("Original draw order and data receipt disagree")
    rows = list(json_lines(schedule))
    if len(rows) != recipe.steps * recipe.world_size:
        raise ValueError("Incorrect number of draws")
    staging.mkdir(exist_ok=True)
    previous = set()
    for start in range(0, recipe.steps, CHUNK_STEPS):
        stop = min(start + CHUNK_STEPS, recipe.steps)
        required = image_keys(rows[start * recipe.world_size : stop * recipe.world_size])
        if not required <= hashes.keys():
            raise ValueError("A drawn image is missing from the original receipt")
        target = staging / f"{stop:04d}.txt"
        target.write_text("".join(f"images/{key}\n" for key in sorted(required - previous)))
        previous.update(required)
    print(f"Indexed {len(previous)} images by first-use optimizer step", flush=True)


def accept(data, staging, hashes, stop, steps):
    watermark = data / "ready.txt"
    last = int(watermark.read_text()) if watermark.is_file() else 0
    if last >= steps or stop != min(last + CHUNK_STEPS, steps):
        raise ValueError(f"Cannot advance available step {last} to {stop}")

    def verify(path):
        if not path.startswith("images/"):
            raise ValueError(f"Invalid staging path: {path}")
        key = path[len("images/") :]
        verify_image(data / "images", key, hashes[key])

    files = (staging / f"{stop:04d}.txt").read_text().splitlines()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for _ in pool.map(verify, files):
            pass
    temporary = watermark.with_suffix(".tmp")
    temporary.write_text(f"{stop}\n")
    temporary.replace(watermark)
    print(f"Verified {len(files)} new images; ready through global step {stop}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--accept", type=int)
    args = parser.parse_args()
    recipe = load_recipe(args.config)
    receipt = json.loads((args.data / "DATA.json").read_text())
    staging = args.data / "order"
    hashes = receipt["image_sha256"]
    if args.accept is None:
        plan(args.data, staging, hashes, receipt, recipe)
    else:
        accept(args.data, staging, hashes, args.accept, recipe.steps)


if __name__ == "__main__":
    main()
