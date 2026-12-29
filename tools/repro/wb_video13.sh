ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu MUJOCO_GL=egl
P=~/venvs/boxing_curriculum/bin/python
W=runs/whole-body-native13/gate/step-750592
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --seeds 1 --checkpoint checkpoints/spar-native \
  --red-tactics $W --blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill \
  --video fights/defense_vs_champion_60s.mp4 --output fights/defense_vs_champion_60s.json 2>&1 | grep '^{"seed' | cut -c1-300 &
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --seeds 0 --checkpoint checkpoints/spar-native \
  --red-tactics $W --blue-tactics $W --video fights/defense_vs_itself_60s.mp4 --output fights/defense_vs_itself_60s.json 2>&1 | grep '^{"seed' | cut -c1-300
wait
for f in fights/defense_vs_champion_60s.json fights/defense_vs_itself_60s.json; do python3 - $f <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); r = d["results"][0]
print(sys.argv[1], {k: r[k] for k in r if k.startswith(("punches", "clean", "knock"))})
PY
done
