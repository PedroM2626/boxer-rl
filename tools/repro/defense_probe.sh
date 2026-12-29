ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Blocks and slips: 16 bouts of 120 s per matchup (seeds 0-7, corners swapped).
M="--ring --swap --seeds $(seq 0 7) --seconds 120 --knockdowns 3 --checkpoint checkpoints/spar-native"
CH="--blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill"
run() { nice -n 10 $P -u -m boxer.spar_match $M "$@" > /dev/null 2>&1; }
run --red-tactics checkpoints/whole-body $CH --output runs/def_run6_vs_champion.json &
run --red-tactics checkpoints/whole-body-style $CH --output runs/def_style_vs_champion.json
wait
run --red-tactics checkpoints/whole-body --blue-tactics checkpoints/whole-body --output runs/def_run6_vs_self.json &
run --red-tactics checkpoints/whole-body-style --blue-tactics checkpoints/whole-body-style --output runs/def_style_vs_self.json
wait
for n in run6_vs_champion style_vs_champion run6_vs_self style_vs_self; do python3 - runs/def_$n.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); t = d["tactics"]; df = d["defense"]
r = lambda x: {k: round(v, 2) for k, v in x.items()}
print(sys.argv[1], "W-L", t["first_wins"], t["first_losses"], "clean", round(t["first_clean_per_bout"]), round(t["second_clean_per_bout"]), "kd", t["first_knockdowns"], t["second_knockdowns"])
print("  first ", r(df["first"])); print("  second", r(df["second"]))
PY
done
