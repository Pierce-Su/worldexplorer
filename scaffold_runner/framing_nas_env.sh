#!/usr/bin/env bash
# Source only: all writable runtime/cache locations remain in authorized NAS.
set -e
WE_ROOT=/mnt/NAS/E3DQA_project/E3DQA_generation_methods
mountpoint -q /mnt/NAS
export WE_CACHE="$WE_ROOT/.cache/worldexplorer-5090"
export TMPDIR="$WE_CACHE/tmp" XDG_CACHE_HOME="$WE_CACHE/xdg"
export UV_CACHE_DIR="$WE_CACHE/uv" UV_PYTHON_INSTALL_DIR="$WE_ROOT/.environments/worldexplorer-5090-python"
export UV_PYTHON_BIN_DIR="$WE_ROOT/.environments/worldexplorer-5090-bin"
export PIP_CACHE_DIR="$WE_CACHE/pip" TORCH_HOME="$WE_CACHE/torch"
export TORCH_EXTENSIONS_DIR="$WE_CACHE/torch-extensions" TRITON_CACHE_DIR="$WE_CACHE/triton"
export CUDA_CACHE_PATH="$WE_CACHE/cuda" HF_HOME="$WE_CACHE/huggingface"
export HF_HUB_CACHE="$WE_ROOT/.models/huggingface/hub" HF_ASSETS_CACHE="$WE_CACHE/hf-assets"
export HF_DATASETS_CACHE="$WE_CACHE/hf-datasets" MPLCONFIGDIR="$WE_CACHE/matplotlib"
# Standard client's token lookup only; token is never read/printed by this shell.
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONPYCACHEPREFIX="$WE_CACHE/pycache" UV_LINK_MODE=copy
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$UV_CACHE_DIR" "$HF_HOME" "$HF_HUB_CACHE" "$PIP_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
export WE_ENV="$WE_ROOT/.environments/worldexplorer-5090"
