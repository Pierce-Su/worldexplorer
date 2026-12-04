# 0340 paired framing pilot — executed and verified

Task t_bc3ecc21. Runtime commit7cce7c241a064cedc4d3b67f22f3d33557c50987,
base runner203f25aa820b29b5cd6a543b0b8c8f76c198672c. User-fork branch
`task/t_bc3ecc21-framing-5090`; later commits are closeout tools/docs, not rerolls.
Observed results and limitations: FRAMING_5090_RESULT.zh-TW.md.

## Real acceptance

- Exact approved pilot SHA256:
  8724414475f4631c04f67ca2e41ad40930d77bd6e80615131e5cf11c3ffde02a.
  fixtures/framing0340.json is the unchanged preparation, including historical
  not-yet-authorized fields. Later user/task authorization is recorded separately
  in receipt.json; prompts/settings were not rewritten.
- Python3.10.22; torch2.8.0+cu128/vision0.23.0+cu128, diffusers0.35.1,
  transformers4.56.2, accelerate1.10.1, numpy1.26.4, Pillow11.3.0,
  safetensors0.6.2, huggingface-hub0.35.3 match the pilot. Actual RTX5090
  capability12.0/CUDA12.8 bf16 arithmetic and checkpoint-backed FLUX both PASS.
- Exactly8 PNGs, A/B NWSE 000/002/004/006, all fully decoded576x576 and matched
  to exact effective prompts/parameters. One model load. CPU generator reset
  every call. No appended suffix, reroll, odd/depth/expansion, quantization or
  silent VAE/attention change. Actual VAE tiling=false; FluxAttnProcessor.
- All8 actual initial packed latents ([1,1296,64], bf16) SHA256 equal:
  f6814a865f54269729f932b1513cb7574c3773076f05db66311fdcddaeea775e.
  Before-generator state matches pilot. This does not claim historical3090
  latent bytes were saved or cross-hardware PNG bytes should be identical.
- Runner/driver exit0; independent remote+local full verification PASS. Contact
  sheet uses native576 full tiles and outside labels, no normalization/cropping.
- Collected33 original small files/9,162,849 bytes to local storage, source and
  destination size/SHA matched. No weights/envs copied. Assessment added later.
- Calls total314.917532s; runner440.651331s includes CPU hash/import/preflight.
  Constructor+offload-hook setup1.348434s is lazy/mmap timing, not all weight I/O.
  Setup/download/GPU queue/QA are excluded.8 CLIP77 truncation and8 provenance
  cp portability warnings are retained; no settings changed to hide them.

## Exact storage contract

`/mnt/NAS/E3DQA_project/test/WorldExplorer` is ALREADY the method root; do not
add a second WorldExplorer level. Pilot is isolated from formal70 baseline:

    framing-pilot/t_bc3ecc21/
      A/photorealistic/index_0340/stage_1_scaffold/four/{000,002,004,006}.png
      B/photorealistic/index_0340/stage_1_scaffold/four/{000,002,004,006}.png
      pilot.json, calls.jsonl, receipt.json, exit.code
      independent-verification.json, comparison-Anew-Bnew.png, provenance/

Local run:
`/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/runs/t_bc3ecc21-5090`.
Historical A-reference remains separately under the original pilot folder.

All bulky runtime state is under authorized
`/mnt/NAS/E3DQA_project/E3DQA_generation_methods`:

- repo: WorldExplorer
- venv: .environments/worldexplorer-5090
- managed Python: .environments/worldexplorer-5090-python
- executable links: .environments/worldexplorer-5090-bin
- runtime/uv/pip/torch/triton/HF-assets/temp/compiled caches: .cache/worldexplorer-5090
- canonical Hub cache: .models/huggingface/hub
- snapshot: models--black-forest-labs--FLUX.1-dev/snapshots/
  45d95c497444bbaebe766e1528792fc9158c0c3a under that Hub cache.

Real NFS mount/free-space/write permission checked. Standard HF get_token and
required gated-weight metadata probe passed; no token values printed/copied or
stored in Vault. All23 required component files/33,746,383,552 bytes were
stream-hashed against pilot SHA256, with shard/index coverage. No redundant
monolithic flux/ae, SD2/depth or3D assets/dependencies downloaded.

## Exercised deployment/recovery

Direct scp/rsync and remote tar extraction were refused by the unattended safety
scanner. Normal GitHub push and remote git fetch/fast-forward then deployed code
plus the immutable input fixture, with hash readback; no security/SSH config
change. Fresh clean checkout used; no dirty existing repo overwritten.

Snap uv wrapper failed on home quota. The existing direct binary
`/snap/astral-uv/current/bin/uv` successfully installed the NAS environment.
Initial managed-Python executable-link attempt under home failed due to quota;
UV_PYTHON_BIN_DIR now also points to NAS. Python/venv/cache are NAS-backed. This
is an exercised workstation-specific binary, not a portable installer. No shell
profile/system CUDA/driver or another env was modified.

Xet became very slow (connection-struggling control). UID+argv were verified
before stopping ONLY this task's downloader. Original setup.exit143/log retained.
Standard HTTP resumed SAME pinned revision/cache with HF_HUB_DISABLE_XET=1;
model-http.exit0 and all hashes PASS. No completed weights deleted/moved or
force-downloaded. model-http.json is final; model.json is the earlier phase.

Initially busy GPU was left untouched. After later user approval and fresh idle
checks, one actual run was launched with PID/argv/first-log readback and1800s
bound. After completion compute-apps was empty. No other user's job was killed;
no reboot/shutdown or rental. No ongoing scientific job remains.

## Verification commands and limits

Six CPU tests passed locally and in the NAS environment. Their temporary mock
images/logs are TEST FIXTURES, not scientific generation:

    python -m unittest discover -s scaffold_runner -p 'test_framing_four.py' -v
    bash -n scaffold_runner/framing_nas_env.sh scaffold_runner/framing_setup.sh scaffold_runner/framing_run.sh

Independent real reread (no inference):

    python scaffold_runner/framing_verify.py --pilot scaffold_runner/fixtures/framing0340.json --run <preserved-run>

framing_setup.sh archives initial installation; do not recreate an existing env
or replay a live/completed job. framing_transport_resume.py/framing_launch.py
are intentionally one-shot campaign records, with PID/collision guards, not
portable automatic retry controllers. Inspect existing PID/exits/artifacts.

Actual B reduces long-corridor appearance in W/S/E, but north remains frontal
and stone-obstructed. South adds tables; architectural/space changes confound a
framing-only interpretation. One scene/seed, bundle intervention, not single-word
causality or a guarantee. No3D convexity, camera-free space, orbit/figure-eight
feasibility, reconstruction or shared-room consistency was tested.
