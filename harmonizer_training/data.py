"""Make a reproducible camera-frame schedule from the audited releases."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from harmonizer_training.recipe import DEFAULT_RECIPE, load_recipe

DOMAINS = ("STORM", "SplatAD")
SMOKE_STEPS = 24


def json_lines(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


@dataclass
class Frame:
    id: str
    scene: str
    camera: str
    time: int
    render: Path
    gt: Path
    past: list = field(default_factory=list)


def assign_history(track, max_gap_us, history_frames):
    past = []
    for frame in track:
        if past and not 0 < frame.time - past[-1].time <= max_gap_us:
            past.clear()
        # Carry five historical records so an anchor can also run t-1 with its
        # own complete input window after the first temporal frame.
        frame.past = past[-(history_frames + 1) :]
        past.append(frame)


def read_storm(manifest, max_gap_us, history_frames):
    tracks, scenes = defaultdict(list), defaultdict(set)
    groups = Counter()
    for sequence in json_lines(manifest):
        split, scene = sequence["split"], sequence["scene"]
        scenes[split].add(scene)
        groups[split] += len(sequence["frames"])
        if split != "train":
            continue
        for frame in sequence["frames"]:
            identity = tuple(map(tuple, frame["asset_identity"]))
            for view in frame["views"]:
                camera = view["camera"]
                key = (scene, frame["context_id"], identity, camera)
                tracks[key].append(
                    Frame(
                        frame["group_id"] + ":" + camera,
                        scene,
                        camera,
                        view["timestamp_us"],
                        manifest.parent / view["source"],
                        manifest.parent / view["target"],
                    )
                )

    frames = []
    for track in tracks.values():
        track.sort(key=lambda frame: (frame.time, frame.id))
        assign_history(track, max_gap_us, history_frames)
        frames.extend(track)
    return frames, scenes, groups


def read_splatad(root, history_frames):
    metadata = root / "metadata"
    frames, scenes, groups = {}, defaultdict(set), Counter()
    for group in json_lines(metadata / "groups.jsonl"):
        split, scene = group["split"], group["scene"]
        scenes[split].add(scene)
        groups[split] += 1
        if split != "train":
            continue
        for view in group["views"]:
            camera, key = view["camera"], view["exposure_id"]
            if (view["split"], view["scene"]) != (split, scene):
                raise ValueError("SplatAD view and group split/scene differ")
            paths = [root / view["files"][role]["path"] for role in ("input", "gt")]
            frame = Frame(key, scene, camera, view["timestamp_us"], *paths)
            if key in frames and frames[key] != frame:
                raise ValueError(f"Inconsistent SplatAD exposure {key}")
            frames[key] = frame

    published = json.loads((metadata / "temporal_sequences.json").read_text())
    tracks = set()
    for sequence in published["sequences"]:
        track = []
        for key in sequence["exposure_ids"]:
            if key in frames:
                frame = frames[key]
                if key in tracks:
                    raise ValueError(f"Exposure belongs to two SplatAD temporal segments: {key}")
                tracks.add(key)
                if track and (frame.scene, frame.camera) != (track[0].scene, track[0].camera):
                    raise ValueError("SplatAD temporal segment crosses scene or camera")
                track.append(frame)
            else:
                assign_history(track, published["max_gap_us"], history_frames)
                track = []
        assign_history(track, published["max_gap_us"], history_frames)
    return list(frames.values()), scenes, groups


def assert_split(scenes, groups, audit, official):
    if any(set(item) != {"train", "val"} for item in [*scenes, *groups]):
        raise ValueError("Expected only train and val in both releases")
    for domain, manifest_scenes, counts in zip(DOMAINS, scenes, groups, strict=True):
        for split in ("train", "val"):
            actual = manifest_scenes[split]
            if audit is not None:
                expected = audit["stats"][domain.lower()][split]
                if actual != set(expected["by_scene"]) or counts[split] != expected["groups"]:
                    raise ValueError(f"{domain} {split} differs from the audited release")
            if actual - set(official[split]):
                raise ValueError(f"{domain} {split} differs from official nuScenes scene assignment")
    if set.union(*(item["train"] for item in scenes)) & set.union(*(item["val"] for item in scenes)):
        raise ValueError("The joint training pool overlaps the validation scenes")


def example(frame, domain, files, history_frames):
    def register(path):
        key = f"{domain}/{sha256(str(path).encode()).hexdigest()[:24]}.png"
        if files.setdefault(key, str(path)) != str(path):
            raise ValueError(f"Duplicate staged image key {key}")
        return key

    def window(anchor):
        past = anchor.past[-history_frames:] if len(anchor.past) >= history_frames else []
        return [register(anchor.render), *(register(p.render) for p in reversed(past))]

    prev = frame.past[-1] if len(frame.past) >= history_frames else None
    return {
        "domain": domain,
        "id": frame.id,
        "scene": frame.scene,
        "camera": frame.camera,
        "history": len(frame.past),
        "inputs": window(frame),
        "gt": register(frame.gt),
        "previous_id": prev.id if prev else None,
        "previous_history": len(prev.past) if prev else None,
        "previous_inputs": window(prev) if prev else None,
        "previous_gt": register(prev.gt) if prev else None,
    }


def save_schedule(dest, draws, files, history_frames):
    counts = Counter()
    with dest.open("x") as stream:
        for domain, frame in draws:
            row = example(frame, domain, files, history_frames)
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            counts[f"{domain}/V{len(row['inputs'])}"] += 1
    return dict(counts)


def image_keys(rows):
    keys = set()
    for row in rows:
        keys.update(row["inputs"])
        keys.add(row["gt"])
        if row["previous_inputs"]:
            keys.update(row["previous_inputs"])
            keys.add(row["previous_gt"])
    return keys


def verify_image(root, key, sha256_digest):
    relative = Path(key)
    if relative.is_absolute() or ".." in relative.parts or file_digest(root / relative) != sha256_digest:
        raise ValueError(f"Invalid staged image: {key}")


def materialize(data_dir, files, workers, image_wh):
    def write(item):
        key, path = item
        dest = data_dir / key
        with Image.open(path) as image:
            image = image.convert("RGB").resize(image_wh, Image.Resampling.LANCZOS)
        temporary = dest.with_suffix(".tmp")
        image.save(temporary, format="PNG", compress_level=2)
        temporary.replace(dest)
        return key, file_digest(dest)

    for domain in DOMAINS:
        (data_dir / domain).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(write, files.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storm-manifest", type=Path, required=True)
    parser.add_argument("--splatad", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--official-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    recipe = load_recipe(args.config)
    storm = read_storm(args.storm_manifest, recipe.storm_gap_us, recipe.history_frames)
    splatad = read_splatad(args.splatad, recipe.history_frames)
    audit = json.loads(args.audit.read_text()) if args.audit is not None else None
    official = json.loads(args.official_split.read_text())
    assert_split([storm[1], splatad[1]], [storm[2], splatad[2]], audit, official)
    pools = [storm[0], splatad[0]]
    rng = np.random.default_rng(recipe.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    print("Audited train frame pools:", {d: len(p) for d, p in zip(DOMAINS, pools, strict=True)}, flush=True)
    print(
        "Frame history counts:",
        {d: dict(Counter(len(f.past) for f in p)) for d, p in zip(DOMAINS, pools, strict=True)},
        flush=True,
    )
    indices = rng.integers(2, size=recipe.steps * recipe.world_size)
    draws = ((DOMAINS[i], pools[i][rng.integers(len(pools[i]))]) for i in indices)
    counts = save_schedule(args.output / "train.jsonl", draws, files, recipe.history_frames)
    smoke_cases = defaultdict(list)
    for domain, pool in zip(DOMAINS, pools, strict=True):
        for frame in pool:
            smoke_cases[len(frame.past)].append((domain, frame))
    # The short run exercises the cold start, both sides of the switch, and
    # a temporal loss whose two forward passes both have five input frames.
    smoke_draws = (
        smoke_cases[h][rng.integers(len(smoke_cases[h]))]
        for _ in range(SMOKE_STEPS * recipe.world_size // 4)
        for h in (0, 3, 4, 5)
    )
    smoke_files = {}
    smoke_counts = save_schedule(args.output / "smoke.jsonl", smoke_draws, smoke_files, recipe.history_frames)
    print("Materializing", len(smoke_files), "smoke RGB images", flush=True)
    digests = materialize(args.output / "images", smoke_files, args.workers, recipe.image_wh)
    (args.output / "SMOKE_DATA.json").write_text(
        json.dumps(
            {
                "image_sha256": digests,
                "smoke": smoke_counts,
                "smoke_schedule_sha256": file_digest(args.output / "smoke.jsonl"),
            },
            indent=2,
        )
        + "\n"
    )
    remaining = {key: path for key, path in files.items() if key not in smoke_files}
    print("Materializing", len(remaining), "remaining training RGB images", flush=True)
    digests.update(materialize(args.output / "images", remaining, args.workers, recipe.image_wh))
    receipt = {
        "sources": {
            "STORM": file_digest(args.storm_manifest),
            "SplatAD_groups": file_digest(args.splatad / "metadata/groups.jsonl"),
            "SplatAD_temporal": file_digest(args.splatad / "metadata/temporal_sequences.json"),
        },
        "seed": recipe.seed,
        "world_size": recipe.world_size,
        "size_wh": recipe.image_wh,
        "storm_gap_us": recipe.storm_gap_us,
        "train": counts,
        "smoke": smoke_counts,
        "scene_overlap": 0,
        "image_sha256": digests,
        "train_schedule_sha256": file_digest(args.output / "train.jsonl"),
        "smoke_schedule_sha256": file_digest(args.output / "smoke.jsonl"),
    }
    (args.output / "DATA.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Prepared", len(digests), "verified RGB images", flush=True)


if __name__ == "__main__":
    main()
