"""Configuration shared by dataset preparation, training and inference."""

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECIPE = ROOT / "configs/storm_splatad_512x288_3k.yaml"


@dataclass(frozen=True)
class Recipe:
    image_wh: tuple[int, int]
    history_frames: int
    storm_gap_us: int
    seed: int
    world_size: int
    steps: int
    checkpoint_interval: int
    precision: str
    learning_rate: float
    timestep: int
    recompute_previous: bool
    initial_sha256: str


def load_recipe(path: Path = DEFAULT_RECIPE) -> Recipe:
    values = yaml.safe_load(path.read_text())
    values["image_wh"] = tuple(values["image_wh"])
    recipe = Recipe(**values)
    if len(recipe.image_wh) != 2 or any(size < 128 or size % 16 for size in recipe.image_wh):
        raise ValueError("Image width and height must be multiples of 16 and at least 128")
    if recipe.history_frames != 4 or recipe.precision != "bf16":
        raise ValueError("This recipe uses four history frames and BF16")
    if not 0 < recipe.checkpoint_interval <= recipe.steps or recipe.steps % recipe.checkpoint_interval:
        raise ValueError("The final step must be a checkpoint step")
    if recipe.world_size < 2 or recipe.storm_gap_us < 1 or not 0 < recipe.timestep <= 1000:
        raise ValueError("Invalid distributed, temporal, or diffusion settings")
    return recipe
