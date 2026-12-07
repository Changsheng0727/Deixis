#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 MODEL_REPO REVISION OUTPUT_DIR" >&2
  exit 2
fi

readonly MODEL_REPO="$1"
readonly REVISION="$2"
readonly OUTPUT_DIR="$3"
readonly MLX_VLM_VERSION="0.8.3"
readonly MLX_VERSION="0.32.4"
readonly TRANSFORMERS_VERSION="5.26.0"
readonly HUGGINGFACE_HUB_VERSION="2.6.0"
readonly MODEL_NAME="${MODEL_REPO##*/}"
readonly SAFE_MODEL_NAME="${MODEL_NAME//[^A-Za-z0-9._-]/-}"
readonly FOUR_BIT_DIR="${OUTPUT_DIR}/${SAFE_MODEL_NAME}-4bit"
readonly EIGHT_BIT_DIR="${OUTPUT_DIR}/${SAFE_MODEL_NAME}-8bit"

for path in "$FOUR_BIT_DIR" "$EIGHT_BIT_DIR"; do
  if [[ -e "$path" ]]; then
    echo "Refusing to overwrite: $path" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_DIR"
WORK_DIR="$(mktemp -d)"
readonly WORK_DIR
trap 'rm -rf -- "$WORK_DIR"' EXIT
readonly VENV_DIR="${WORK_DIR}/venv"

python3 -m venv "$VENV_DIR"
"${VENV_DIR}/bin/python" -m pip install --disable-pip-version-check \
  "mlx-vlm[cpu]==${MLX_VLM_VERSION}" \
  "mlx==${MLX_VERSION}" \
  "mlx-cpu==${MLX_VERSION}; platform_system == 'Linux'" \
  "transformers==${TRANSFORMERS_VERSION}" \
  "huggingface_hub==${HUGGINGFACE_HUB_VERSION}"

for bits in 4 8; do
  if [[ $bits -eq 4 ]]; then
    target_dir="$FOUR_BIT_DIR"
  else
    target_dir="$EIGHT_BIT_DIR"
  fi
  "${VENV_DIR}/bin/python" -m mlx_vlm.convert \
    --hf-path "$MODEL_REPO" \
    --revision "$REVISION" \
    --mlx-path "$target_dir" \
    --quantize \
    --q-bits "$bits" \
    --q-group-size 64
done

echo "MLX artifacts:"
du -sh "$FOUR_BIT_DIR" "$EIGHT_BIT_DIR"
