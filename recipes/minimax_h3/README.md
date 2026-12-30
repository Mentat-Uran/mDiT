# MiniMax H3 (`minimax_h3/t2v`)

Download and CLI generation scripts for **MiniMax H3 Text-to-Video + Stereo Audio** (`Qwen3-VL-32B NVFP4-AWQ` streaming text encoder + 50-layer official `MiniMaxH3DiT` W8A8 INT8 ConvRot256 with hybrid partial residency & pure-DMA ping-pong streaming + official 8-step Turbo LoRA + 3D Latent Upscaler & Pass-2 `SplitSigmas` high-res refine + 24-layer `Sol-H3-VAE` INT8 ConvRot256 Video VAE + `BigVGAN` 32 kHz Stereo Audio VAE), running cleanly on a single **16 GB VRAM** GPU across SM120 (Blackwell), SM89 (Ada Lovelace), and SM86 (Ampere).

## Model Manifest

All checkpoints are hosted in the official public [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) repository (no gated approval required):

| Role | Local Path (under `models/`) | Hugging Face Source | Size |
| :--- | :--- | :--- | ---: |
| Text Encoder | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `Comfy-Org/MiniMax-H3` | `14.61 GB` |
| Diffusion DiT | `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `Comfy-Org/MiniMax-H3` | `20.97 GB` |
| Video VAE | `vae/minimax_h3_sol_vae_int8_convrot.safetensors` | `Comfy-Org/MiniMax-H3` | `1.99 GB` |
| Audio VAE | `vae/minimax_h3_audio_vae_fp32.safetensors` | `Comfy-Org/MiniMax-H3` | `577 MB` |
| Turbo LoRA (8-Step) | `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `Comfy-Org/MiniMax-H3` | `1.82 GB` |
| 3D Latent Upscaler | `latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors` | `Comfy-Org/MiniMax-H3` | `691 MB` |

## Hardware & VRAM Architecture (16 GB Ready)

In `stage_partitioned` residency (default), each stage loads and releases its VRAM cleanly:

1. **Stage 1 — Qwen3-VL-32B NVFP4-AWQ Streaming (`~1.2 GB` peak VRAM)**: CPU-mmap INT8 embedding lookup + 2-slot ping-pong async H2D streaming over 50 decoder layers. Repeated prompts hit the host `PromptCache` (`0 ms`).
2. **Stage 2 — MiniMax H3 50L W8A8 INT8 ConvRot256 DiT (`~13–14 GB` peak VRAM)**: Ephemeral 2-layer `token_refiner` is freed right after conditioning. Keeps ~30–34 blocks resident on GPU and streams tail blocks via pre-allocated 2-slot pure-DMA ping-pong async H2D overlapped with compute (full ConvRot256 LoRA merging for both resident and streamed blocks). Uses official 2nd-order `res_multistep` exponential integrator.
3. **Stage 2.5 / 2.6 (Optional) — 3D Latent Upscaler (`~1.1 GB` peak VRAM) + Pass-2 `SplitSigmas` High-Res Refine**: When `upscale_factor > 1.0`, upscales Pass-1 video latents spatially (`1.0–2.0×`, snapped to multiples of 32) and optionally runs tail-sigma (`steps / 2`) high-res DiT denoising.
4. **Stage 3 — Sol-H3-VAE INT8 ConvRot256 (`~3.7 GB` peak VRAM)**: 24-layer `NonCausalViT3DDecoder` with full-clip windowed local attention (no spatial tiling or temporal overlap recompute — 4–5× faster than stock 36-layer tiled ViT3D; stock `video_vae_fp16` / `video_vae_int8_convrot` remain auto-detected and supported).
5. **Stage 4 — BigVGAN Audio VAE (`~0.7 GB` peak VRAM)**: FP32 32 kHz stereo waveform decoder (`800` samples per latent frame), muxed with H.264 video via `ffmpeg` (`-movflags +faststart`).

## Quick Start

### 1. Download Weights

```bash
./recipes/minimax_h3/download.sh

# Optional: verify presence only, preview commands, or use a mirror
./recipes/minimax_h3/download.sh --check
./recipes/minimax_h3/download.sh --dry-run
HF_ENDPOINT=https://hf-mirror.com ./recipes/minimax_h3/download.sh
```

> **Prerequisite**: `ffmpeg` on `PATH` (or set `MDIT_FFMPEG_BIN`) is required to mux H.264 + AAC `.mp4` outputs.

### 2. Web UI / HTTP Server

```bash
./target/release/mdit serve --open

# Or preload minimax_h3/t2v directly
./target/release/mdit serve --preload-request recipes/minimax_h3/request_t2v.json --open
```

### 3. One-Shot CLI Generation

```bash
# Default 832x480 -> 1.5x upscale (1248x736), 39 frames (~1.6s), 8-step Turbo LoRA + res_multistep
./recipes/minimax_h3/generate_t2v.sh

# 5.2-second clip (124 frames @ 24 fps)
FRAMES=124 STEPS=8 PROMPT="A red sports car drifting along a rain-slicked neon Tokyo street at night, roaring engine sound" \
  OUTPUT=output/tokyo_drift.mp4 ./recipes/minimax_h3/generate_t2v.sh

# Preview resolved command without running
./recipes/minimax_h3/generate_t2v.sh --dry-run
```

## Configuration Overrides (`generate_t2v.sh`)

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request_t2v.json` | Base Request JSON |
| `DEVICE` / `MODELS_DIR` / `RESIDENCY` | `0` / `./models` / `stage_partitioned` | `stage_partitioned` (16 GB) or `dit_resident` (24 GB+) |
| `OUTPUT` | `./output/minimax_h3_t2v.mp4` | Output `.mp4` path |
| `PROMPT` | from `request_t2v.json` | Text prompt (`--set prompt=...`) |
| `WIDTH` / `HEIGHT` | `832` / `480` | Base resolution (multiples of `32`) |
| `FRAMES` | `39` | Snapped up to `17k + 5` (`22`, `39`, `56`, `73`, `124`, ..., `362`) @ 24 fps |
| `STEPS` / `SEED` | `8` / `42` | `8` with Turbo LoRA; `20` without LoRA |
| `SHIFT_VIDEO` / `SHIFT_AUDIO` | `12.0` / `3.0` | Dual-stream flow-matching sigma shifts |
