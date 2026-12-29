# Run 24's 1.0M step (chosen before training): 32 bouts per opponent, 16 mirror bouts, power rule, clock held.
ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
P=~/venvs/boxing_curriculum/bin/python
W=runs/whole-body-native24/gate/step-1000448
one() { n=$1; s=$2; shift 2
  nice $P -u -m boxer.spar_match --ring --seeds $s --seconds 120 --knockdowns 3 --punch-impulse 2 --fixed-clock .5 \
    --checkpoint checkpoints/spar-native --red-tactics $W "$@" --output runs/$n.json > runs/$n.log 2>&1 || echo "FAILED $n"; }
C="--blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill"
q() { while [ $(jobs -rp | wc -l) -ge 4 ]; do wait -n; done; one "$@" & }
for x in a b; do
  [ $x = a ] && S="$(seq -s' ' 0 7)" || S="$(seq -s' ' 8 15)"
  q w24_vs_run6_$x "$S" --swap --blue-tactics checkpoints/whole-body
  q w24_vs_power_$x "$S" --swap --blue-tactics checkpoints/whole-body-power
  q w24_vs_run23_$x "$S" --swap --blue-tactics runs/whole-body-native23/gate/step-1000448
  q w24_vs_champion_$x "$S" --swap $C
  q w24_vs_striker_$x "$S" --swap --blue-tactics checkpoints/striker
  q w24_vs_self_$x "$S" --blue-tactics $W
done
wait; echo done; ls runs/w24_*.json
