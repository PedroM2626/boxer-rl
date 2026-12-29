ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu MUJOCO_GL=egl
P=~/venvs/boxing_curriculum/bin/python
W=checkpoints/whole-body-power
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --punch-impulse 2 --seeds 0 --checkpoint checkpoints/spar-native \
  --red-tactics $W --blue-tactics checkpoints/whole-body --video fights/power_vs_run6_60s.mp4 --output fights/power_vs_run6_60s.json 2>&1 | grep '^{"seed' | cut -c1-260
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --punch-impulse 2 --seeds 0 --checkpoint checkpoints/spar-native \
  --red-tactics $W --blue-tactics $W --video fights/power_vs_itself_60s.mp4 --output fights/power_vs_itself_60s.json 2>&1 | grep '^{"seed' | cut -c1-260
