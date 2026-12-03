# DriveHarm-3 STORM and SplatAD fine-tuning

Built on NVIDIA Cosmos. This experimental release fine-tunes NVIDIA DiffusionHarmonizer on paired nuScenes renders from STORM and SplatAD.

## Checkpoints

Download `model_1000.pkl`, `model_2000.pkl`, `model_3000.pkl`, and `SHA256SUMS` from the [pre-release](https://github.com/jincenou/DriveHarm-3/releases/tag/storm-splatad-512x288-v0.1.0). Run `sha256sum -c SHA256SUMS` in the download directory. The three archives contain the full fine-tuned DiT and VAE weights. Optimizer, scheduler and RNG state are needed separately to resume training. Step 3000 is the final update. Held-out asset-region FID for these snapshots is pending.

## Environment and inference

Use the repository's [Cosmos Docker setup](../README.md#setup). Use [download_checkpoints.sh](../download_checkpoints.sh) to get the original Harmonizer initialization and the Cosmos-Predict2 0.6B model and tokenizer.

The recorded run used `cosmos-predict2==1.0.9`, PyTorch `2.7.0a0+7c8ec84dab.nv25.3`, TorchVision `0.22.0a0`, `accelerate==1.14.0`, `PyYAML==6.0.2`, `Pillow==11.1.0` and `numpy==1.26.4`. Install `accelerate` and `PyYAML` in the container before using the new entry points.

Run the following from the repository root with CUDA available. The input directory represents one uninterrupted camera clip. Use zero-padded filenames in chronological order. Start a new invocation for another clip, camera, or timestamp discontinuity.

```bash
python -m harmonizer_training.infer \
  --input-dir /path/to/ordered-render-clip \
  --output-dir /path/to/enhanced-clip \
  --weights /path/to/model_3000.pkl \
  --cosmos src/checkpoints/nvidia/Cosmos-Predict2-0.6B-Text2Image
```

The first four frames use the current render alone. Starting at the fifth frame, the tensor slots are the current render followed by the four preceding renders, most recent first. Output files are RGB PNGs at 512 × 288.

## Training recipe

The [run configuration](../configs/storm_splatad_512x288_3k.yaml) is read by the data builder, trainer, and inference entry point. The recorded run used one node with eight RTX 4090 GPUs, BF16, a per-device batch of one, and one optimizer update per global batch of eight. AdamW uses a constant learning rate of 2e-5, betas of (0.9, 0.999), epsilon of 1e-8, weight decay of 0.01, and gradient clipping at 1.0. The seed is 42 and the diffusion timestep is 250. The DiT and VAE are fine-tuned over 3,000 updates with checkpoints at 1,000, 2,000, and 3,000.

The loss follows [DiffusionHarmonizer equations 4–6](https://arxiv.org/html/2602.24096v2#S3.SS3). Each example uses full-image RGB MSE and a VGG16 feature loss. A square crop of side 128–288 pixels is sampled per example at this resolution, with equal weights across the five VGG16 blocks. With four valid history frames, adjacent reference photographs supply RAFT flow and a visibility mask. The temporal loss compares the current enhancement to the previous enhancement warped into it. The network receives raw renders in the history slots.

### Prepare the training inputs

Obtain the paired STORM and SplatAD nuScenes releases through your data provider under the [nuScenes data terms](https://www.nuscenes.org/terms-of-use). The builder reads the following metadata from those releases.

- STORM `sequences.jsonl` has one sequence per row with `split`, `scene`, and `frames`. A frame has `group_id`, `context_id`, `asset_identity`, and views with `camera`, `timestamp_us`, `source` (render), and `target` (camera reference). Relative paths are resolved from the manifest directory. Consecutive frames must share the scene, context, asset identity, and camera, with a timestamp gap of at most 450 ms.
- SplatAD `metadata/groups.jsonl` has `split`, `scene`, and views identified by `exposure_id`. Each view has matching scene and split, camera, timestamp, and `files.input.path` and `files.gt.path`. Its `metadata/temporal_sequences.json` supplies ordered exposure IDs and `max_gap_us`.
- The official nuScenes scene list is a JSON object with `train` and `val` arrays. The builder checks both domains against it and rejects any train/validation scene overlap across domains. A source audit can also be passed with `--audit` if available for the release.

Create the official scene list with `python -c 'import json; from nuscenes.utils.splits import train, val; print(json.dumps(dict(train=train, val=val)))' > official_nuscenes_split.json` in a Python environment with `nuscenes-devkit` installed.

```bash
python -m harmonizer_training.data \
  --storm-manifest /path/to/STORM/sequences.jsonl \
  --splatad /path/to/SplatAD \
  --official-split official_nuscenes_split.json \
  --output /path/to/prepared-data
```

The recorded schedule sampled the two domains with equal probability for 24,000 total draws. STORM contributed 12,047 single-frame draws. SplatAD contributed 2,323 single-frame and 9,630 five-frame draws. Both domains use the official scene split. The training and validation pools covered 607/105 STORM scenes and 151/34 SplatAD scenes, with zero cross-split overlap. The original prepared schedule SHA-256 was `861b854f7ccc16a7b28d26a688a37647a2a66926719f02114ddc97841420d601`. Its staged image IDs are derived from source paths, so relocating source paths changes that JSONL digest.

### Launch training

```bash
export NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

accelerate launch --multi_gpu --num_machines 1 --num_processes 8 \
  --mixed_precision bf16 --module harmonizer_training.train \
  --config configs/storm_splatad_512x288_3k.yaml --phase train \
  --initial models/diffusion_harmonizer.pkl \
  --cosmos src/checkpoints/nvidia/Cosmos-Predict2-0.6B-Text2Image \
  --data /path/to/prepared-data --output /path/to/run
```

The trainer verifies the initialization, ordered schedule, and staged images against their checksums. Use `--phase smoke` with a fresh output directory to run the 24-update smoke schedule. To resume, pass `--resume` with the companion `training_state_<step>.pt` and use the same initialization path, settings, output directory, sample order and preceding weights. `harmonizer_training.stage_order` supports verified 40-step staging when prepared images are transferred incrementally.

## Attribution and terms

The source code is under the repository's [Apache-2.0 license](../LICENSE). The initial checkpoint is from [NVIDIA Harmonizer](https://huggingface.co/nvidia/Harmonizer), built on [Cosmos-Predict2-0.6B](https://huggingface.co/nvidia/Cosmos-Predict2-0.6B-Text2Image). The original training backend was adapted from NVIDIA Harmonizer commit `32f3eca8c0a144d9067430f9be07de7723ef172b`. See the [model notice](../NOTICE.txt) and the NVIDIA Open Model License agreement attached to the release. The experiment is shared for non-commercial research using nuScenes-derived pairs.

The recorded Cosmos `model.pt` SHA-256 was `566cf8b4eb8409a645cffc1f550974608170cc7ba2f5ba7a05a85adeb379029d`. For `tokenizer/tokenizer.pth` it was `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981`. The initial fine-tuning checkpoint digest is recorded in the YAML recipe.
