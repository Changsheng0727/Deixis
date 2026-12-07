#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 MODEL_REPO REVISION OUTPUT_DIR" >&2
  exit 2
fi

readonly MODEL_REPO="$1"
readonly REVISION="$2"
readonly OUTPUT_DIR="$3"
readonly LLAMA_CPP_COMMIT="8b8de44c287ae2390adbb7a6d7e251f514602c43"
readonly HUGGINGFACE_HUB_VERSION="2.6.0"
readonly MODEL_NAME="${MODEL_REPO##*/}"
readonly SAFE_MODEL_NAME="${MODEL_NAME//[^A-Za-z0-9._-]/-}"
readonly Q4_PATH="${OUTPUT_DIR}/${SAFE_MODEL_NAME}-Q4_K_M.gguf"
readonly Q8_PATH="${OUTPUT_DIR}/${SAFE_MODEL_NAME}-Q8_0.gguf"
readonly MMPROJ_PATH="${OUTPUT_DIR}/mmproj-${SAFE_MODEL_NAME}-Q8_0.gguf"

for path in "$Q4_PATH" "$Q8_PATH" "$MMPROJ_PATH"; do
  if [[ -e "$path" ]]; then
    echo "Refusing to overwrite: $path" >&2
    exit 1
  fi
done

missing_build_tool=0
for tool in git cmake c++; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    missing_build_tool=1
  fi
done
if [[ $missing_build_tool -eq 1 ]]; then
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "git, cmake, and a C++ compiler are required" >&2
    exit 1
  fi
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git
  rm -rf /var/lib/apt/lists/*
fi

mkdir -p "$OUTPUT_DIR"
WORK_DIR="$(mktemp -d)"
readonly WORK_DIR
trap 'rm -rf -- "$WORK_DIR"' EXIT
readonly VENV_DIR="${WORK_DIR}/venv"
readonly SOURCE_DIR="${WORK_DIR}/source"
readonly LLAMA_CPP_DIR="${WORK_DIR}/llama.cpp"
readonly BF16_PATH="${WORK_DIR}/${SAFE_MODEL_NAME}-BF16.gguf"

python3 -m venv "$VENV_DIR" || { rm -rf -- "$VENV_DIR"; uv venv --seed --python python3 "$VENV_DIR"; }
"${VENV_DIR}/bin/python" -m pip install --disable-pip-version-check \
  "huggingface_hub==${HUGGINGFACE_HUB_VERSION}"

"${VENV_DIR}/bin/hf" download "$MODEL_REPO" \
  --revision "$REVISION" \
  --local-dir "$SOURCE_DIR"

git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
git -C "$LLAMA_CPP_DIR" checkout --detach "$LLAMA_CPP_COMMIT"
"${VENV_DIR}/bin/python" -m pip install --disable-pip-version-check \
  -r "${LLAMA_CPP_DIR}/requirements/requirements-convert_hf_to_gguf.txt"

cmake -S "$LLAMA_CPP_DIR" -B "${LLAMA_CPP_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build "${LLAMA_CPP_DIR}/build" --target llama-quantize -j2

"${VENV_DIR}/bin/python" "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
  "$SOURCE_DIR" \
  --outfile "$BF16_PATH" \
  --outtype bf16 \
  --no-mtp
"${LLAMA_CPP_DIR}/build/bin/llama-quantize" "$BF16_PATH" "$Q4_PATH" Q4_K_M
"${LLAMA_CPP_DIR}/build/bin/llama-quantize" "$BF16_PATH" "$Q8_PATH" Q8_0

"${VENV_DIR}/bin/python" "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
  "$SOURCE_DIR" \
  --outfile "$MMPROJ_PATH" \
  --outtype q8_0 \
  --mmproj

echo "GGUF artifacts:"
du -h "$Q4_PATH" "$Q8_PATH" "$MMPROJ_PATH"
