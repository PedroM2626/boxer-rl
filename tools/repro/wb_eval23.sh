# Run 23's 1.0M step (run 16's recipe, seed 323): run 16's evaluation, in two shards per matchup.
ulimit -c 0
cd /mnt/e/boxer-agent
while pgrep -f 'after_orig_ppo23|native_finetune' > /dev/null; do sleep 5; done
export PYTHONPATH=. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
P=~/venvs/boxing_curriculum/bin/python
W=runs/whole-body-native23/gate/step-1000448
[ -d $W ] || { echo "no $W"; ls runs/whole-body-native23/gate; exit 1; }
C="--blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill"
run() { n=$1; s=$2; shift 2
  nice $P -u -m boxer.spar_match --ring --seeds $s --seconds 120 --knockdowns 3 --punch-impulse 2 --checkpoint checkpoints/spar-native \
    --red-tactics $W "$@" --output runs/$n.json > runs/$n.log 2>&1 || echo "FAILED $n"; }
A="$(seq -s' ' 0 7)"; B="$(seq -s' ' 8 15)"
run w23_vs_run6_a "$A" --swap --blue-tactics checkpoints/whole-body &
run w23_vs_run6_b "$B" --swap --blue-tactics checkpoints/whole-body &
run w23_vs_champion_a "$A" --swap $C &
run w23_vs_champion_b "$B" --swap $C &
wait
run w23_vs_striker_a "$A" --swap --blue-tactics checkpoints/striker &
run w23_vs_striker_b "$B" --swap --blue-tactics checkpoints/striker &
run w23_vs_self_a "$A" --blue-tactics $W &
run w23_vs_self_b "$B" --blue-tactics $W &
wait
echo done; ls runs/w23_*.json
