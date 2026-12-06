# Round4 D-only: exercised 5090 record

Task t_9765d50e, approved input SHA256
09c8a28f10a21c6598281905983c1d8e1c3a52b8b6f71a435a93ae5566ca42f8
via completed PM-reviewed t_4d2e9081. Frozen preparation flags are historical;
receipt records execution authorization separately.

Runtime ba1258cb58ed05dde15e59f91df29101d3588019, branch
`task/t_9765d50e-round4` in Pierce-Su/worldexplorer; main unchanged.
Reused the exact NAS environment/checkpoint/cache paths in FRAMING_5090.md
and framing_nas_env.sh. No package install or model download.

One model load, exactly four D calls for0003 NWSE, positions0/2/4/6;
seed594828327653148549, revision45d95c497444bbaebe766e1528792fc9158c0c3a,
576²/100steps/guidance3.5/max512/bf16/offload/max slicing. Full D prompts
passed directly; no suffix/caption prefix, ABC rerun or quality-based retry.
Shared flock and exclusive persistent launch/claim; timeout1200s.
Driver2035023, runner/driver exit0; final fresh compute-apps empty and driver absent.

NAS output `/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round4/t_9765d50e`.
Local output `/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round4/runs/t_9765d50e-5090`.
21 original files/3162903bytes source/destination size+SHA verified, including
fresh final rehash. Four real PNG full576² decode, exact plans/prompts/settings,
generator-before and receipt/calls verified locally and remotely. All four
actual packed-noise ([1,1296,64],torch.bfloat16) hashes match C/round2:
50306197e97afa73bf3cdf1ae957f7445b24c2af566f7f9c7124f6e9bc8a3273.
27 required historical/source hashes unchanged. Native two-row C historical / D
new sheet has eight pixel-identical uncropped576px tiles; separate D-only sheet.
Four CLIP truncation warnings and one token-length warning retained.
Calls160.142717913026s; runner222.83242551103467s includes CPU hash/import/preflight.
Lazy constructor/hooks0.338993109005969s is NOT full checkpoint I/O timing.

CPU regression command (17 tests including synthetic verifier-extra-arm rejection):
`python -m unittest discover -s scaffold_runner -p 'test_framing*.py' -v`.
Initial runtime deployed with16 tests; added17th is CPU-only, runtime unchanged.
`bash -n scaffold_runner/framing_round4_run.sh` and `git diff --check` pass.

Launch/collect/status/localqa/finalaudit/package scripts are bounded campaign
records, not a generic framework. DO NOT replay launch or overwrite a completed
collection. `framing_round4_localqa.py` regenerates mechanical results.json;
agent visual findings in final delivery are added separately and would need
preserving before rerunning localqa. All mock images are test-only, never results.

Agent native visual inspection: sofa only south and dining table only west;
C's west/east sofa duplication absent in D. All four functional roles remain.
North still narrow double-counter galley. East still cabinet-left/door-centered,
not requested door-left/cabinet-right. Plants appear outside east, south adds
window/curtain/lamp/side table. Architectural/light coherence not established.
Four deleted edge-link sentences are a bundle, not single-word causality; one
scene/seed. No calibrated T2I FOV/shared3D/convex/orbit/traversability claim.
Full prompts/images index.html, D-prompts.json; provenance, results.json and
Traditional Chinese visual-assessment in delivery ZIP. Pending same-card PM review.
