"""Load the official initialization and the exported DriveHarm-3 weights."""

import sys
from pathlib import Path

import torch

from harmonizer_training.recipe import ROOT
from harmonizer_training.vae_memory import vae_call

DEFAULT_UPSTREAM = ROOT / "src"


def load_initial_weights(model, path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = {}
    for key, value in checkpoint["state_dict_unet"].items():
        if key.startswith("net."):
            key = "dit." + key[len("net.") :]
        elif key.startswith("net_ema."):
            key = "dit_ema." + key[len("net_ema.") :]
        state[key] = value
    live = {
        f"dit.{name}": parameter
        for name, parameter in model.unet.dit.state_dict(keep_vars=True).items()
        if isinstance(parameter, torch.nn.Parameter)
    }
    if not live or set(map(id, live.values())) != set(map(id, model.unet.dit.parameters())):
        raise ValueError("Unable to identify all live DiT parameters")
    missing = [key for key, param in live.items() if key not in state or state[key].shape != param.shape]
    if missing:
        raise ValueError(f"The initial weights are missing live DiT parameters: {missing[:5]}")
    model.unet.load_state_dict(state, strict=False)
    if checkpoint.get("state_dict_vae") is not None:
        model._inner_vae().load_state_dict(checkpoint["state_dict_vae"], strict=True)


def load_exported_weights(model, path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.unet.load_state_dict(checkpoint["state_dict_unet"], strict=True)
    model._inner_vae().load_state_dict(checkpoint["state_dict_vae"], strict=True)


def build_harmonizer(cosmos, timestep, device, upstream_src=DEFAULT_UPSTREAM):
    sys.path.insert(0, str(upstream_src.resolve()))
    from pix2pix_turbo_harmonizer import Pix2Pix_Turbo

    class RecipeHarmonizer(Pix2Pix_Turbo):
        def vae_encode(self, state):
            return vae_call(self.vae.encode, self._inner_vae(), state) * self.sigma_data

        def vae_decode(self, latent):
            return vae_call(self.vae.decode, self._inner_vae(), latent / self.sigma_data)

    return RecipeHarmonizer(
        timestep=timestep,
        use_sched=True,
        train_full_unet=True,
        freeze_vae=False,
        freeze_vae_encoder=False,
        vae_skip_connection=False,
        cosmos_checkpoint_dir=cosmos,
        device=device,
        dtype=torch.bfloat16,
    )
