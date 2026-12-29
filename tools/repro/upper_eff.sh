ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Scripted uppercut vs straight and hook, normal and high guard, at two reaches and an in-fighting defender.
nice $P -u -m tools.move_effectiveness --moves straight hook uppercut --reaches .62 .52 .45 --seconds 20 --seeds 0 1 2 3 4 5 6 7 \
  --output runs/moves/uppercut_effectiveness.json 2>&1 | grep '^{'
