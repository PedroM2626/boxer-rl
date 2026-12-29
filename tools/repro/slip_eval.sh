#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
P=~/venvs/boxing_curriculum/bin/python

one() {
  local n=$1
  shift
  nice "$P" -u -m boxer.spar_match --ring --seconds 120 --knockdowns 3 --slip-window 2.0 "$@" \
    --output "runs/${n}.json" > "runs/${n}.log" 2>&1 || echo "FAILED $n"
}

one slip_power_vs_run6_orig --seeds 0 1 2 3 4 5 6 7 --swap \
  --checkpoint checkpoints/spar-native \
  --red-tactics checkpoints/whole-body-power --blue-tactics checkpoints/whole-body &
one slip_power_vs_run6_pow_fc --seeds 0 1 2 3 4 5 6 7 --swap --punch-impulse 2 --fixed-clock .5 \
  --checkpoint checkpoints/spar-native \
  --red-tactics checkpoints/whole-body-power --blue-tactics checkpoints/whole-body &
one slip_power_vs_self_pow_fc --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 --punch-impulse 2 --fixed-clock .5 \
  --checkpoint checkpoints/spar-native \
  --red-tactics checkpoints/whole-body-power --blue-tactics checkpoints/whole-body-power &
one slip_run6_vs_self_orig --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
  --checkpoint checkpoints/spar-native \
  --red-tactics checkpoints/whole-body --blue-tactics checkpoints/whole-body &

wait
for f in runs/slip_power_vs_run6_orig.json runs/slip_power_vs_run6_pow_fc.json runs/slip_power_vs_self_pow_fc.json runs/slip_run6_vs_self_orig.json; do
  echo "=== $f ==="
  "$P" -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k:d.get(k) for k in ("bouts","stoppages","total_knockdowns","total_slips","slip_window","tactics")})' "$f"
done
