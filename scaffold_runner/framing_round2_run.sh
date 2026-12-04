#!/usr/bin/env bash
# Exact approved 24-image run; never automatically replay.
set -euo pipefail
cd /mnt/NAS/E3DQA_project/E3DQA_generation_methods/WorldExplorer
source scaffold_runner/framing_nas_env.sh
OUT=/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round2/t_e4315600
exec 9>"$WE_CACHE/framing-generation.lock"
flock -n 9
# Exclusive persistent claim complements the transient shared GPU lock.
mkdir "$OUT.claim"
trap 'rc=$?; printf "%s\n" "$rc" > "$OUT.driver.exit"' EXIT
printf 'DRIVER_PID=%s start=%s\n' "$$" "$(date -Is)"
timeout 2400 "$WE_ENV/bin/python" -u scaffold_runner/framing_four.py --pilot scaffold_runner/fixtures/framing-round2.json --model-report "$WE_CACHE/t_bc3ecc21/model-http.json" --output "$OUT"
"$WE_ENV/bin/python" scaffold_runner/framing_verify.py --pilot scaffold_runner/fixtures/framing-round2.json --run "$OUT"
