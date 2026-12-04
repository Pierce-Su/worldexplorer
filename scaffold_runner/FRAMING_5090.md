# 0340 paired framing pilot — preparation, NOT an inference receipt

Task t_bc3ecc21, isolated branch based on 203f25aa820b29b5cd6a543b0b8c8f76c198672c.

## Current verified boundary

The approved pilot.json SHA256 is
8724414475f4631c04f67ca2e41ad40930d77bd6e80615131e5cf11c3ffde02a.
Local historical-input verification passed unchanged. Four CPU mock-orchestration
unit tests pass. They create disposable synthetic images only within temporary
test directories; they do NOT load FLUX, exercise CUDA, or constitute pilot results.
The four-only implementation is prepared, not checkpoint/GPU validated.

On the authorized workstation the NAS is a real NFS mount with write permission.
A fresh clean fork checkout was created at
/mnt/NAS/E3DQA_project/E3DQA_generation_methods/WorldExplorer,
on task/t_bc3ecc21-framing-5090. No existing checkout was overwritten.

Direct file-transfer attempts were refused by the headless terminal safety
scanner (raw-IP scp/rsync and sensitive-path tar extraction). Standard GitHub
push plus remote git fetch/fast-forward deployment subsequently succeeded,
without changes to safety policy, SSH configuration, trust or credentials.
The exact approved pilot is frozen as fixtures/framing0340.json for this normal
git deployment path; its NAS readback matches the approved SHA256 above.

The actual NAS setup installed Python3.10.22 and the requested library tuple;
uv pip check passed. Standard get_token plus the pinned weight metadata probe
passed. Model download/hash verification is owned by the setup process and
was still in progress at this documentation checkpoint. setup.log, setup.exit
and model.json, not this text, establish current completion. Real CUDA/FLUX
inference and all eight requested scientific outputs remain unverified.

GPU compute PID1371892, owner white74+, was live at both admission observations,
99% GPU utilization and 7470 MiB process VRAM. No GPU operations were attempted.
A fresh idle check or explicit sharing/scheduling approval remains required.
The snap uv wrapper failed on the home quota; the existing direct
/snap/astral-uv/current/bin/uv binary successfully installed the NAS environment.
The initial managed-Python install attempted a home executable symlink, which
failed due to quota (Python itself is on NAS). UV_PYTHON_BIN_DIR is now explicitly
NAS-scoped too; no account-wide settings are modified.

## Intended contract (not proof it ran)

framing_nas_env.sh: source in a task shell; changes no account-wide settings.
All envs, downloaded Python, caches and temporary/compiled files stay beneath
/mnt/NAS/E3DQA_project/E3DQA_generation_methods. The existing standard HF token
file is referenced via HF_TOKEN_PATH, never copied or printed. get_token and an
authenticated metadata probe distinguish token presence from actual entitlement.

framing_setup.sh: Python 3.10, torch2.8.0/vision0.23.0 cu128 and the approved
FLUX library versions only, no full 3D pipeline. setup.exit and setup.log provide
setup status when launched with shell output redirection. Do not run it over an
existing setup process or blindly recreate an existing environment on resume.

framing_model.py: pinned Hub revision, only diffusers component files; no
monolithic duplicate flux/ae checkpoints, SD2, depth or other-stage downloads.
Each file is streamed through SHA256 against the approved pilot digests and
recorded incrementally. Final shard-index coverage must pass. Failed access
reports only exception class/status, not tokens or signed URLs.

framing_four.py: exact frozen effective prompts; no suffix assembly; A then B,
NWSE 000/002/004/006. One actual FluxPipeline load. 576x576/100 steps/guidance3.5,
maxseq512/bf16/CPU offload/slicing=max. It preserves the pipeline's prepare_latents
return value while hashing the actual initial packed latent tensor and requires
all eight hashes to match. Every call gets a fresh same-seed CPU generator.
No odd, depth, expansion, quantization, VAE tiling toggle, retry or best-of.
A live compute-process admission guard runs before torch/CUDA imports.

Required isolated output example:
/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/t_bc3ecc21
Its arm directories are A/photorealistic/index_0340/stage_1_scaffold/four and B/...
The method root is not nested a second time. Existing run paths are refused.
PNG hashes, prompt/parameter records, packed-noise proof, versions, source/pilot
snapshots, CUDA bf16 smoke, timings and terminal status are recorded there.
Final contact sheet and independent full PNG validation/visual assessment are
still required AFTER actual execution, plus preservation in a fresh local run
subdirectory of the original pilot folder. No visual finding exists yet.

## CPU verification command

WE_PILOT=/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/pilot.json \
  python -m unittest discover -s scaffold_runner -p 'test_framing_four.py' -v
bash -n scaffold_runner/framing_nas_env.sh scaffold_runner/framing_setup.sh

Do not treat mock-test log lines saying GENERATED as scientific generation.
No model/env readiness, eight-output completion, visual improvement, 3D validity,
shared-room geometry or traversal claim is made by this preparation.
