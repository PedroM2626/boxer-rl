# whole-body-power against run 6 under the original scoring rule (no --punch-impulse), clock running and held.
ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
P=~/venvs/boxing_curriculum/bin/python
run() { # name seeds extra...
  n=$1; s=$2; shift 2
  nice $P -u -m boxer.spar_match --ring --swap --seeds $s --seconds 120 --knockdowns 3 --checkpoint checkpoints/spar-native \
    --red-tactics checkpoints/whole-body-power --blue-tactics checkpoints/whole-body "$@" --output runs/$n.json > runs/$n.log 2>&1 || echo "FAILED $n"
}
S=$SECONDS
run orig_run6_a "$(seq -s' ' 0 7)" &
run orig_run6_b "$(seq -s' ' 8 15)" &
run orig_clk_run6_a "$(seq -s' ' 0 7)" --fixed-clock .5 &
run orig_clk_run6_b "$(seq -s' ' 8 15)" --fixed-clock .5 &
wait
echo "seconds $((SECONDS-S))"; ls -la runs/orig_*.json
