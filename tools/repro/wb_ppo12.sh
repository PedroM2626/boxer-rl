ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Run 12: style. From the clone (2.2 clean punches/s, 29 % of the time in pauses), run 6's recipe with
# trading blows not paying (taken 2.5 > hit 2), no reward for staying at punching range, one rewarded hit
# per 0.6 s, a reward for arms at the guard, and a style check in the long gate.
$P -u -m boxer.native_finetune --whole-body --init-from runs/whole-body-clone/checkpoint --output runs/whole-body-native12 \
  --motor checkpoints/spar-native --ring --arm checkpoints/arm-skill \
  --pool checkpoints/whole-body-v2 checkpoints/tactics checkpoints/tactics-highguard-v1 checkpoints/striker checkpoints/striker-v1 \
  --scripted-fraction .3 --high-guard-fraction .6 --steps 1000000 --checkpoint-every 125000 \
  --min-std .05 --learning-rate 1.5e-5 --epochs 2 --fall-penalty 60 --stack-fall-penalty 150 --episode-seconds 20 \
  --tilt-cost 5 --leg-anchor 20 --gamma .99 --arm-motion-cost .05 \
  --start-bank checkpoints/getup-starts/getup_starts.npz --start-bank-fraction .25 \
  --taken-penalty 2.5 --in-range-reward 0 --hit-cooldown .6 --guard-reward 1 --style-gate 2.0 .25 \
  --workers 4 --native-gate 8 --long-gate 4 --long-gate-opponents checkpoints/tactics checkpoints/striker --seed 312 \
  > runs/whole-body-native12.log 2>&1
grep -E '"event": "native_(long_gate|gate_rejected|confirmation)"' runs/whole-body-native12.log | cut -c1-600
tail -n 2 runs/whole-body-native12.log | cut -c1-500
