ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
[ -f runs/motor-anchor/checkpoint/latest.json ] || $P -u -m boxer.motor_native --init-from checkpoints/spar-native --output runs/motor-anchor \
  --weights 1 2 1 .5 --steps 3000000 --leg-anchor 20 --seed 21 > runs/motor-anchor.log 2>&1
tail -1 runs/motor-anchor.log | cut -c1-400
M="--ring --swap --seeds $(seq 0 15) --seconds 120 --knockdowns 3"
nice -n 10 $P -u -m boxer.spar_match $M --checkpoint runs/motor-anchor/checkpoint --red-tactics checkpoints/striker \
  --blue-tactics checkpoints/striker-v1 --output runs/motor_anchor_brawl.json > runs/motor_anchor_a.log 2>&1 &
nice -n 10 $P -u -m boxer.spar_match $M --checkpoint runs/motor-anchor/checkpoint --blue-checkpoint checkpoints/spar --red-tactics checkpoints/striker \
  --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill --output runs/motor_anchor_vs_champion.json > runs/motor_anchor_b.log 2>&1 &
wait
for n in motor_anchor_brawl motor_anchor_vs_champion; do python3 - "runs/$n.json" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))["tactics"]
print(sys.argv[1], "W-L-D", t["first_wins"], t["first_losses"], t["draws"], "clean", round(t["first_clean_per_bout"]), round(t["second_clean_per_bout"]), "kd", t["first_knockdowns"], t["second_knockdowns"])
PY
done
