ulimit -c 0
cd /mnt/e/boxer-agent
W=runs/whole-body-native6/gate/step-250880
bash runs/wb_eval.sh $W native6
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
M="--ring --swap --seeds $(seq 0 15) --seconds 120 --knockdowns 3"
nice -n 10 $P -u -m boxer.spar_match $M --checkpoint checkpoints/spar-native --blue-checkpoint checkpoints/spar --red-tactics $W \
  --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill --getup checkpoints/getup --count-separate 2 \
  --output runs/wb_native6_count_vs_champion.json > runs/wb_native6_c.log 2>&1 &
nice -n 10 $P -u -m boxer.spar_match $M --checkpoint checkpoints/spar-native --red-tactics $W --blue-tactics checkpoints/whole-body \
  --output runs/wb_native6_vs_run5.json > runs/wb_native6_d.log 2>&1 &
wait
nice -n 10 $P -u -m boxer.spar_match $M --checkpoint checkpoints/spar-native --red-tactics $W --blue-tactics $W \
  --output runs/wb_native6_vs_self.json > /dev/null 2>&1
for n in wb_native6_count_vs_champion wb_native6_vs_run5 wb_native6_vs_self; do python3 - "runs/$n.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); t = d["tactics"]
print(sys.argv[1], "W-L-D", t["first_wins"], t["first_losses"], t["draws"], "clean", round(t["first_clean_per_bout"]), round(t["second_clean_per_bout"]), "kd", t["first_knockdowns"], t["second_knockdowns"], "KOs", d.get("knockouts"))
PY
done
