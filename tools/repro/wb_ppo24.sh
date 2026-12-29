ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Run 24: run 22 with a varied pool: run 6, run 23 and whole-body-power twice each, champion, striker.
# Decided before training. Step to evaluate: the gate's pick, or 1.0M if it rejects all.
# Goal, 32 bouts of 120 s each, power rule, clock held: beats run 6, whole-body-power, run 23, the champion
# and the striker; falls no more than each of them does; at most 2.5 clean/s and at least 20 % paused vs run 6
# and whole-body-power; in 16 mirror bouts at most 8 knockdowns and at least 50 clean punches a side.
# If it passes, repeat with a second seed before promoting it.
$P -u -m boxer.native_finetune --whole-body --init-from checkpoints/whole-body-power --output runs/whole-body-native24 \
  --motor checkpoints/spar-native --ring --arm checkpoints/arm-skill --punch-impulse 2 --fixed-clock .5 \
  --pool checkpoints/whole-body runs/whole-body-native23/gate/step-1000448 checkpoints/whole-body-power checkpoints/tactics checkpoints/whole-body runs/whole-body-native23/gate/step-1000448 checkpoints/whole-body-power checkpoints/striker \
  --scripted-fraction .1 --high-guard-fraction .6 --steps 1000000 --checkpoint-every 125000 \
  --min-std .05 --learning-rate 1.5e-5 --epochs 2 --fall-penalty 60 --stack-fall-penalty 150 --episode-seconds 60 \
  --tilt-cost 5 --leg-anchor 20 --gamma .99 --arm-motion-cost .05 \
  --start-bank checkpoints/getup-starts/getup_starts.npz --start-bank-fraction .25 \
  --taken-penalty 2.5 --in-range-reward 0 --hit-cooldown .6 --guard-reward 1 --idle-penalty 1 --style-gate 2.5 .2 \
  --workers 4 --native-gate 8 --long-gate 4 --mirror-gate 8 --long-gate-opponents checkpoints/whole-body checkpoints/tactics checkpoints/striker --seed 324 \
  > runs/whole-body-native24.log 2>&1
grep -E '"event": "native_(long_gate|gate_rejected|confirmation)"' runs/whole-body-native24.log | cut -c1-600
tail -n 2 runs/whole-body-native24.log | cut -c1-500
