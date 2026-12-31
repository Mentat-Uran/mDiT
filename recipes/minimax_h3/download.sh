#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../_common.sh
source "${SCRIPT_DIR}/../_common.sh"

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_ENDPOINT
DOWNLOAD_TOOL="${DOWNLOAD_TOOL:-auto}"

# Variant defaults tuned for official Comfy-Org/MiniMax-H3 high-precision workflow:
#   - DiT:      fl2va_pruned_int8_convrot (~20.97 GB, official Comfy-Org top-quality ConvRot256 INT8; hybrid streaming on 16 GB)
#   - TE:       qwen3vl_32b_minimax_h3_nvfp4_awq (~14.61 GB, official Comfy-Org)
#   - VAE:      minimax_h3_sol_vae_int8_convrot (~1.99 GB, 24L fast Sol-H3-VAE INT8) + minimax_h3_audio_vae_fp32 (~577 MB)
#   - LoRA:     minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16 (~1.82 GB, official 8-step turbo)
#   - Upscaler: minimax_h3_latent_upscaler_3d_v1_bf16 (~691 MB, official 3D latent upscaler)
DIT_VARIANT="${DIT_VARIANT:-fl2va_pruned_int8_convrot}"
TE_VARIANT="${TE_VARIANT:-nvfp4_awq}"
VAE_VARIANT="${VAE_VARIANT:-sol_int8_convrot}"
WITH_AUDIO_VAE="${WITH_AUDIO_VAE:-1}"
WITH_UPSCALER="${WITH_UPSCALER:-1}"
WITH_TURBO_8STEP="${WITH_TURBO_8STEP:-1}"
WITH_TURBO_4STEP="${WITH_TURBO_4STEP:-0}"
WITH_REF2V_TURBO_4STEP="${WITH_REF2V_TURBO_4STEP:-0}"
WITH_CHARACTER_SWAP_LORA="${WITH_CHARACTER_SWAP_LORA:-0}"

DRY_RUN=0
CHECK_ONLY=0
FORCE_DOWNLOAD=0
MISSING_COUNT=0

usage() {
  cat <<'EOF'
Usage: ./recipes/minimax_h3/download.sh [OPTIONS] [MODELS_DIR]

Download official weights for MiniMax H3 (T2V / FL2VA / Ref2VA) from
Comfy-Org/MiniMax-H3:

Default files (~40.6 GB total, all official Comfy-Org/MiniMax-H3 checkpoints):
  - diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors     (~20.97 GB, ConvRot256 INT8)
  - text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors            (~14.61 GB, NVFP4-AWQ)
  - vae/minimax_h3_sol_vae_int8_convrot.safetensors                       (~1.99 GB, 24L Sol-H3-VAE INT8)
  - vae/minimax_h3_audio_vae_fp32.safetensors                             (~577 MB, FP32)
  - loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors       (~1.82 GB, 8-step Turbo LoRA)
  - latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors (~691 MB, 3D Latent Upscaler)

Options:
  --models-dir DIR           Target models root directory (default: ./models)
  --dit VARIANT              fl2va_pruned_int8_convrot (default) | fl2va_pruned_fp8_scaled |
                             fl2va_pruned_bf16 | ref2va_pruned_int8_convrot |
                             ref2va_pruned_fp8_scaled | ref2va_pruned_bf16
  --text-encoder, --te VAR   nvfp4_awq (default) | int8_convrot | bf16
  --video-vae, --vae VAR     sol_int8_convrot (default) | sol_fp16 | fp16 | int8_convrot
  --no-audio-vae             Skip downloading minimax_h3_audio_vae_fp32.safetensors
  --no-upscaler              Skip downloading minimax_h3_latent_upscaler_3d_v1_bf16.safetensors
  --no-turbo-8step           Skip downloading minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
  --with-upscaler            Include 3D latent upscaler (default: on)
  --with-turbo-8step         Include FL2V 8-step turbo LoRA (default: on)
  --with-turbo-4step         Also download loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors (~1.82 GB)
  --with-ref2v-turbo-4step   Also download loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors (~1.82 GB)
  --with-character-swap-lora Also download loras/h3_character_swap_v1.5.safetensors (~650 MB)
  --check                    Verify whether selected weights exist without downloading
  --dry-run                  Print download commands without executing
  --force                    Re-download files even if they already exist
  -h, --help                 Show this help message

Environment overrides:
  MODELS_DIR                 Target models root directory
  DIT_VARIANT                Same as --dit
  TE_VARIANT                 Same as --text-encoder
  VAE_VARIANT                Same as --video-vae
  WITH_AUDIO_VAE             0 to skip audio VAE (default: 1)
  WITH_UPSCALER              0 to skip 3D latent upscaler (default: 1)
  WITH_TURBO_8STEP           0 to skip FL2V 8-step turbo LoRA (default: 1)
  WITH_TURBO_4STEP           1 to include FL2V 4-step 768p turbo LoRA
  WITH_REF2V_TURBO_4STEP     1 to include Ref2V 4-step turbo LoRA
  WITH_CHARACTER_SWAP_LORA   1 to include Character Swap v1.5 LoRA
  HF_ENDPOINT                Hugging Face endpoint (default: https://huggingface.co)
  HF_TOKEN                   Optional Hugging Face access token
  DOWNLOAD_TOOL              auto (default: hf CLI, fallback curl) | hf | curl
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)
      MODELS_DIR="$2"
      shift 2
      ;;
    --dit)
      DIT_VARIANT="$2"
      shift 2
      ;;
    --text-encoder|--te)
      TE_VARIANT="$2"
      shift 2
      ;;
    --video-vae|--vae)
      VAE_VARIANT="$2"
      shift 2
      ;;
    --no-audio-vae)
      WITH_AUDIO_VAE=0
      shift
      ;;
    --no-upscaler)
      WITH_UPSCALER=0
      shift
      ;;
    --no-turbo-8step)
      WITH_TURBO_8STEP=0
      shift
      ;;
    --with-upscaler)
      WITH_UPSCALER=1
      shift
      ;;
    --with-turbo-8step)
      WITH_TURBO_8STEP=1
      shift
      ;;
    --with-turbo-4step)
      WITH_TURBO_4STEP=1
      shift
      ;;
    --with-ref2v-turbo-4step)
      WITH_REF2V_TURBO_4STEP=1
      shift
      ;;
    --with-character-swap-lora)
      WITH_CHARACTER_SWAP_LORA=1
      shift
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --force)
      FORCE_DOWNLOAD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
    *)
      MODELS_DIR="$1"
      shift
      ;;
  esac
done

COMFY_REPO="Comfy-Org/MiniMax-H3"

case "${DIT_VARIANT}" in
  fl2va_pruned_int8_convrot)
    DIT_REPO="${COMFY_REPO}"
    DIT_REMOTE="diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    DIT_LOCAL="${DIT_REMOTE}"
    ;;
  fl2va_pruned_fp8_scaled)
    DIT_REPO="${COMFY_REPO}"
    DIT_REMOTE="diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
    DIT_LOCAL="${DIT_REMOTE}"
    ;;
  fl2va_pruned_bf16)
    DIT_REPO="${COMFY_REPO}"
    DIT_REMOTE="diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"
    DIT_LOCAL="${DIT_REMOTE}"
    ;;
  ref2va_pruned_int8_convrot)
    DIT_REPO="${COMFY_REPO}"
    DIT_REMOTE="diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    DIT_LOCAL="${DIT_REMOTE}"
    ;;
  ref2va_pruned_fp8_scaled)
    DIT_REPO="${COMFY_REPO}"
    DIT_REMOTE="diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
    DIT_LOCAL="${DIT_REMOTE}"
    ;;
  ref2va_pruned_bf16)
    DIT_REPO="${COMFY_REPO}"
    DIT_REMOTE="diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"
    DIT_LOCAL="${DIT_REMOTE}"
    ;;
  *)
    echo "error: unsupported --dit '${DIT_VARIANT}'" >&2
    exit 2
    ;;
esac

case "${TE_VARIANT}" in
  nvfp4_awq)
    TE_FILE="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    ;;
  int8_convrot)
    TE_FILE="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    ;;
  bf16)
    TE_FILE="text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"
    ;;
  *)
    echo "error: unsupported --text-encoder '${TE_VARIANT}' (expected nvfp4_awq|int8_convrot|bf16)" >&2
    exit 2
    ;;
esac

case "${VAE_VARIANT}" in
  sol_int8_convrot)
    VIDEO_VAE_FILE="vae/minimax_h3_sol_vae_int8_convrot.safetensors"
    ;;
  sol_fp16)
    VIDEO_VAE_FILE="vae/minimax_h3_sol_vae_fp16.safetensors"
    ;;
  fp16)
    VIDEO_VAE_FILE="vae/minimax_h3_video_vae_fp16.safetensors"
    ;;
  int8_convrot)
    VIDEO_VAE_FILE="vae/minimax_h3_video_vae_int8_convrot.safetensors"
    ;;
  *)
    echo "error: unsupported --video-vae '${VAE_VARIANT}' (expected sol_int8_convrot|sol_fp16|fp16|int8_convrot)" >&2
    exit 2
    ;;
esac

echo "[minimax_h3] models_dir=${MODELS_DIR} dit=${DIT_VARIANT} te=${TE_VARIANT} video_vae=${VAE_VARIANT} audio_vae=${WITH_AUDIO_VAE} upscaler=${WITH_UPSCALER} turbo_8step=${WITH_TURBO_8STEP}"

mdit_fetch_hf_file "${COMFY_REPO}" "${TE_FILE}" "${TE_FILE}" 0
mdit_fetch_hf_file "${DIT_REPO}" "${DIT_REMOTE}" "${DIT_LOCAL}" 0
mdit_fetch_hf_file "${COMFY_REPO}" "${VIDEO_VAE_FILE}" "${VIDEO_VAE_FILE}" 0

if [[ "${WITH_AUDIO_VAE}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${COMFY_REPO}" \
    "vae/minimax_h3_audio_vae_fp32.safetensors" \
    "vae/minimax_h3_audio_vae_fp32.safetensors" \
    0
fi

if [[ "${WITH_UPSCALER}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${COMFY_REPO}" \
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors" \
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors" \
    0
fi

if [[ "${WITH_TURBO_8STEP}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${COMFY_REPO}" \
    "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" \
    "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" \
    0
fi

if [[ "${WITH_TURBO_4STEP}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${COMFY_REPO}" \
    "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors" \
    "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors" \
    0
fi

if [[ "${WITH_REF2V_TURBO_4STEP}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${COMFY_REPO}" \
    "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors" \
    "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors" \
    0
fi

if [[ "${WITH_CHARACTER_SWAP_LORA}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${COMFY_REPO}" \
    "loras/h3_character_swap_v1.5.safetensors" \
    "loras/h3_character_swap_v1.5.safetensors" \
    0
fi

if [[ "${CHECK_ONLY}" == "1" ]]; then
  if [[ "${MISSING_COUNT}" -gt 0 ]]; then
    echo "[minimax_h3] ${MISSING_COUNT} required weight file(s) missing. Run ./recipes/minimax_h3/download.sh" >&2
    exit 1
  fi
  echo "[minimax_h3] all selected weights present."
  exit 0
fi

if [[ "${DRY_RUN}" == "0" ]]; then
  echo "[minimax_h3] weights ready in ${MODELS_DIR}"
fi
