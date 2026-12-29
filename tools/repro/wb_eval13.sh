ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
W=runs/whole-body-native13/gate/step-750592
# 32 bouts of 120 s per matchup (seeds 0-15, corners swapped), with defense and style.
M="--ring --swap --seeds $(seq 0 15) --seconds 120 --knockdowns 3 --checkpoint checkpoints/spar-native"
CH="--blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill"
run() { nice -n 10 $P -u -m boxer.spar_match $M --red-tactics $W "$@" > /dev/null 2>&1; }
run $CH --output runs/wb_native13_vs_champion.json &
run --blue-tactics checkpoints/striker --output runs/wb_native13_vs_striker.json
wait
run --blue-tactics checkpoints/whole-body-style --output runs/wb_native13_vs_style.json &
run --blue-tactics checkpoints/whole-body --output runs/wb_native13_vs_run6.json
wait
run --blue-tactics $W --output runs/wb_native13_vs_self.json
for n in champion striker style run6 self; do $P - runs/wb_native13_vs_$n.json $W <<'PY'
import json, sys
from boxer.tactics_gate import bout_style
d = json.load(open(sys.argv[1])); t = d["tactics"]; df = d["defense"]
r = lambda x: {k: round(v, 2) for k, v in x.items()}
print(sys.argv[1], "W-L-D", t["first_wins"], t["first_losses"], t["draws"], "clean", round(t["first_clean_per_bout"]), round(t["second_clean_per_bout"]), "kd", t["first_knockdowns"], t["second_knockdowns"])
print("  style ", r(bout_style(sys.argv[1], sys.argv[2])))
print("  first ", r(df["first"])); print("  second", r(df["second"]))
PY
done
