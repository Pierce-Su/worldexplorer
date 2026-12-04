#!/usr/bin/env bash
# Single authorized invocation, no automatic retry or reroll.
set -euo pipefail
cd /mnt/NAS/E3DQA_project/E3DQA_generation_methods/WorldExplorer
source scaffold_runner/framing_nas_env.sh
OUT=/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/t_bc3ecc21
TASK="$WE_CACHE/t_bc3ecc21"
finish() {
  rc=$?
  if test -d "$OUT/provenance"; then
    for name in cpu-accept.json setup.log setup.exit model.json model-http.json model-http.log model-http.exit http-recovery.json; do
      if test -f "$TASK/$name"; then cp --no-clobber "$TASK/$name" "$OUT/provenance/$name"; fi
    done
  fi
  printf '%s\n' "$rc" > "$OUT.driver.exit"
}
trap finish EXIT
printf 'RUN_DRIVER_PID=%s start=%s\n' "$$" "$(date -Is)"
timeout 1800 "$WE_ENV/bin/python" -u scaffold_runner/framing_four.py --pilot scaffold_runner/fixtures/framing0340.json --model-report "$TASK/model-http.json" --output "$OUT"
"$WE_ENV/bin/python" scaffold_runner/framing_verify.py --pilot scaffold_runner/fixtures/framing0340.json --run "$OUT"
