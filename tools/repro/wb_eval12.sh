ulimit -c 0
cd /mnt/e/boxer-agent
W=runs/whole-body-native12/gate/step-875520
bash runs/wb_eval.sh $W native12
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
M="--ring --swap --seeds $(seq 0 15) --seconds 120 --knockdowns 3 --checkpoint checkpoints/spar-native"
nice -n 10 $P -u -m boxer.spar_match $M --red-tactics $W --blue-tactics $W --output runs/wb_native12_vs_self.json > /dev/null 2>&1 &
nice -n 10 $P -u -m boxer.spar_match $M --red-tactics $W --blue-tactics checkpoints/whole-body --output runs/wb_native12_vs_run6.json > /dev/null 2>&1 &
wait
for n in wb_native12_vs_self wb_native12_vs_run6; do python3 - "runs/$n.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); t = d["tactics"]
print(sys.argv[1], "W-L-D", t["first_wins"], t["first_losses"], t["draws"], "clean", round(t["first_clean_per_bout"]), round(t["second_clean_per_bout"]), "kd", t["first_knockdowns"], t["second_knockdowns"])
PY
done
export MUJOCO_GL=egl
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --seeds 1 --checkpoint checkpoints/spar-native \
  --red-tactics $W --blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill \
  --video fights/style_vs_champion_60s.mp4 --output fights/style_vs_champion_60s.json 2>&1 | grep '^{"seed' | cut -c1-300
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --seeds 0 --checkpoint checkpoints/spar-native \
  --red-tactics $W --blue-tactics $W --video fights/style_vs_itself_60s.mp4 --output fights/style_vs_itself_60s.json 2>&1 | grep '^{"seed' | cut -c1-300
