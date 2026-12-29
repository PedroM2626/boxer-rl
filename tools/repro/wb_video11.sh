ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu MUJOCO_GL=egl
P=~/venvs/boxing_curriculum/bin/python
# Run 11's 0.125M step (red) against run 6 (blue): seed 4 of the 32-bout evaluation, run 11 outpunches run 6 and falls twice.
nice $P -u -m boxer.spar_match --ring --seconds 120 --knockdowns 3 --seeds 4 --checkpoint checkpoints/spar-native \
  --red-tactics runs/whole-body-native11/gate/step-125952 --blue-tactics checkpoints/whole-body \
  --video fights/run11_vs_run6_120s.mp4 --output fights/run11_vs_run6_120s.json 2>&1 | grep '^{"seed' | cut -c1-400
ls -la fights/run11_vs_run6_120s.mp4
