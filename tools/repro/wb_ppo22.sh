ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Run 22: run 21 against itself: whole-body-power is 4 of 8 pool entries (about 45 % of bouts),
# 60 s episodes so the standoff can set in, 10 % scripted.
$P -u -m boxer.native_finetune --whole-body --init-from checkpoints/whole-body-power --output runs/whole-body-native22 \
  --motor checkpoints/spar-native --ring --arm checkpoints/arm-skill --punch-impulse 2 --fixed-clock .5 \
  --pool checkpoints/whole-body-power checkpoints/whole-body checkpoints/whole-body-power checkpoints/tactics checkpoints/whole-body-power checkpoints/striker checkpoints/whole-body-power checkpoints/whole-body-style \
  --scripted-fraction .1 --high-guard-fraction .6 --steps 1000000 --checkpoint-every 125000 \
  --min-std .05 --learning-rate 1.5e-5 --epochs 2 --fall-penalty 60 --stack-fall-penalty 150 --episode-seconds 60 \
  --tilt-cost 5 --leg-anchor 20 --gamma .99 --arm-motion-cost .05 \
  --start-bank checkpoints/getup-starts/getup_starts.npz --start-bank-fraction .25 \
  --taken-penalty 2.5 --in-range-reward 0 --hit-cooldown .6 --guard-reward 1 --idle-penalty 1 --style-gate 2.5 .2 \
  --workers 4 --native-gate 8 --long-gate 4 --mirror-gate 8 --long-gate-opponents checkpoints/whole-body checkpoints/tactics checkpoints/striker --seed 322 \
  > runs/whole-body-native22.log 2>&1
grep -E '"event": "native_(long_gate|gate_rejected|confirmation)"' runs/whole-body-native22.log | cut -c1-600
tail -n 2 runs/whole-body-native22.log | cut -c1-500
