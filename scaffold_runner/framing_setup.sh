#!/usr/bin/env bash
set -euo pipefail
cd /mnt/NAS/E3DQA_project/E3DQA_generation_methods/WorldExplorer
source scaffold_runner/framing_nas_env.sh
LOGROOT="$WE_CACHE/t_bc3ecc21"
mkdir -p "$LOGROOT"
trap 'rc=$?; printf "%s\n" "$rc" > "$LOGROOT/setup.exit"' EXIT
printf 'setup pid=%s start=%s\n' "$$" "$(date -Is)"
UV=/snap/astral-uv/current/bin/uv
"$UV" --version
"$UV" python install 3.10
"$UV" venv --python 3.10 "$WE_ENV"
"$UV" pip install --python "$WE_ENV/bin/python" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
"$UV" pip install --python "$WE_ENV/bin/python" diffusers==0.35.1 transformers==4.56.2 accelerate==1.10.1 numpy==1.26.4 Pillow==11.3.0 safetensors==0.6.2 huggingface-hub==0.35.3 sentencepiece protobuf
"$UV" pip check --python "$WE_ENV/bin/python"
"$WE_ENV/bin/python" scaffold_runner/framing_model.py --pilot scaffold_runner/fixtures/framing0340.json --report "$LOGROOT/model.json"
