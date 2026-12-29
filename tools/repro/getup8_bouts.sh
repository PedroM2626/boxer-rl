ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
M="--ring --swap --seeds $(seq 0 15) --seconds 120 --knockdowns 3 --getup checkpoints/getup"
nice -n 10 $P -u -m boxer.spar_match $M --checkpoint checkpoints/spar-native --blue-checkpoint checkpoints/spar --red-tactics checkpoints/whole-body \
  --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill --output runs/getup8_wb_vs_champion.json > runs/getup8_bouts_a.log 2>&1
nice -n 10 $P -u -m boxer.spar_match $M --checkpoint checkpoints/spar-native --red-tactics checkpoints/striker \
  --blue-tactics checkpoints/striker-v1 --output runs/getup8_striker_brawl.json > runs/getup8_bouts_b.log 2>&1
wait
for n in getup8_wb_vs_champion getup8_striker_brawl; do python3 - "runs/$n.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); t = d["tactics"]
print(sys.argv[1], "W-L-D", t["first_wins"], t["first_losses"], t["draws"], "clean", round(t["first_clean_per_bout"]), round(t["second_clean_per_bout"]),
      "kd", t["first_knockdowns"], t["second_knockdowns"], "KOs", d["knockouts"], "s down/count", d["seconds_down_per_count"],
      "methods", {m: sum(b["method"] == m for b in d["results"]) for m in ("points", "tko", "ko", "draw")})
PY
done
