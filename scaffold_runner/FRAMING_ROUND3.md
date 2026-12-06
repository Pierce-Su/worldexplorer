# Round3 0003 semantic C-only pilot

Task t_c5281d36; PM approval via completed t_40b4f2cf and child comments.
Immutable fixture SHA7c0edefce4bd0d9a9fab7e398d38996d4f768b3ab60e0747c7e692230f4e4529.
Its false execution_authorized field is frozen preparation metadata, not changed.

Runtime commit31d146576e88be5e968e81da0ca01a28baba212c. One model load, four
C calls only. No historical A/B reruns or suffix append. Model revision
45d95c497444bbaebe766e1528792fc9158c0c3a, 576²/100steps/guidance3.5/max512,
bf16/CPU offload/attention slicing max. Native CUDA smoke and existing23
checkpoint-file hashes passed, no redownload. Four actual noise hashes match
round2 0003:50306197e97afa73bf3cdf1ae957f7445b24c2af566f7f9c7124f6e9bc8a3273.

NAS output: /mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round3/t_c5281d36
Local: /home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round3/runs/t_c5281d36-5090
All21 original files/3,171,389bytes size/SHA matched. Four PNGs decoded576²;
exact plan/prompts/seed/settings passed. Driver2028320 and runner exited0.
Calls176.598s; runner498.197s includes CPU rehash/import (not setup/QA).
Load1.717s is lazy constructor/hooks, not complete checkpoint I/O.
Four CLIP truncation warnings plus one length warning retained, T5 max512 unchanged.

CPU tests (13, local/NAS):
    python -m unittest discover -s scaffold_runner -p 'test_framing*.py' -v

Scripts are deliberately exact-path campaign tools, not a framework:
framing_round3_launch.py --check is CPU/read-only readiness; launch is one-shot
with exclusive launch JSON and shared flock/persistent claim in run.sh. Never
replay a completed/claimed run. Status and collection tools do not perform inference.
framing_round3_collect.py collects only completed originals; localqa.py validates
C and142 protected historical hashes, builds native3x4 historicalAB/newC sheet
and index.html with all four full prompts/native images. package.py verifies
CRC and every archived member. Collection/package refuse overwrite.

Visual outcome: C differentiates kitchen/dining/seating/balcony rather than
four complete kitchens. N retains oranges/window/counter but still galley; W
best matches adjacency; S lacks left storage; E puts cabinet left instead of
right and door central. Similar pale walls/wood floor/warm furniture, but style
shifts from historical rustic kitchens toward simple bright apartment corners.
No measured shared center/6x5m/3D/convex/orbit/traversability claim. One scene/seed,
bundled semantic expansion, not single-word causality or universal success rate.
All four retained; no extras/rerolls/odd/depth/geometric expansion/baseline changes.
