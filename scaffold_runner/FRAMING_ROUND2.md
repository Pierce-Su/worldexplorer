Round2 / task t_e4315600

Approved contract: fixtures/framing-round2.json SHA256
844cc711d08e0f88667557d5c122fe84d750e0263ec3afaa62cabe19bc40e7f2.
PM approval lives on t_e4315600 and upstream approved t_038ac89e, not in the immutable historical prepared JSON's execution_authorized field.

Only source indices 3,436,215; original per-scene seed; A/B x NWSE = 24.
No appended prompt suffix, no other pipeline stages, no retries or rerolls.
framing_four.py minimally generalizes the approved 0340 runner: one model load,
scene-specific path/seed/RNG, eight equal measured noise hashes within each
scene. Across-scene hashes need not match. Original 0340 fixture remains valid.
The constructor/offload/attention calls and inference parameters are unchanged.

NAS cwd /mnt/NAS/E3DQA_project/E3DQA_generation_methods/WorldExplorer
Environment/cache paths are set by source scaffold_runner/framing_nas_env.sh.
Model report is existing $WE_CACHE/t_bc3ecc21/model-http.json; required component
bytes are freshly SHA256-checked before CUDA, with offline local-only model load.
No weight download, SD2, 3D/depth/expansion dependencies.

CPU readiness command (no CUDA):
  source scaffold_runner/framing_nas_env.sh
  "$WE_ENV/bin/python" scaffold_runner/framing_round2_launch.py --check
One-shot approved launch command:
  "$WE_ENV/bin/python" scaffold_runner/framing_round2_launch.py
Do not re-execute a claimed job. Inspect launch record, PID, logs and exit first.
Launcher fails closed on compute occupancy or existing output/claim/launch file.
Driver holds shared $WE_CACHE/framing-generation.lock using flock, and a permanent
OUT.claim directory. The shared lock coordinates team launches, not other users.
Runner rechecks GPU after CPU hashing/import, before initializing CUDA.
Busy + ready: PM assigns Assistant the exact launch contract; never kill jobs.

Output /mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round2/t_e4315600
Siblings .launch.json, .driver.log, .driver.exit bind PID/commit/stderr/exit.
2400s timeout, nonzero exit remains failure; no automatic resume.
Each image has exact prompt/seed/params/RNG/actual packed-noise hash, synchronized
wall-call timing, PNG SHA in calls.jsonl. receipt binds model/code/package versions.
framing_verify.py independently decodes every image and checks exact plan,
within-scene noise pairs, count/path inventory, hashes and uncropped native panel.

After exit0: framing_round2_collect.py copies only small results/provenance to
/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round2/runs/t_e4315600-5090,
comparing every source/destination size/SHA. framing_round2_localqa.py re-verifies,
builds per-scene native panels and four native A/B pairs each, and results.json.
These programs are not visual quality classifiers: a human/agent must inspect
all twelve native pairs and assess caption fidelity, room/foreground consistency,
window/furniture/scale drift and meaningful corridor-vs-side partition roles.
No universal success rate, single-word causality, shared-3D/free-space/orbit claim.
