ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Run 14: defense that stays up. Run 13 plus: blocks and evasions paid only after 1.5 s standing,
# a heavier fall penalty against whole-body opponents (100), whole-body-style in the pool, a mirror check.
$P -u -m boxer.native_finetune --whole-body --init-from checkpoints/whole-body-style --output runs/whole-body-native14 \
  --motor checkpoints/spar-native --ring --arm checkpoints/arm-skill \
  --pool checkpoints/whole-body-v2 checkpoints/tactics checkpoints/tactics-highguard-v1 checkpoints/striker checkpoints/striker-v1 checkpoints/whole-body-style \
  --scripted-fraction .3 --high-guard-fraction .6 --steps 1000000 --checkpoint-every 125000 \
  --min-std .05 --learning-rate 1.5e-5 --epochs 2 --fall-penalty 100 --stack-fall-penalty 150 --episode-seconds 20 \
  --tilt-cost 5 --leg-anchor 20 --gamma .99 --arm-motion-cost .05 \
  --start-bank checkpoints/getup-starts/getup_starts.npz --start-bank-fraction .25 \
  --taken-penalty 2.5 --in-range-reward 0 --hit-cooldown .6 --guard-reward 1 --style-gate 2.0 .25 \
  --block-reward .5 --evade-reward 2 --defense-hold 1.5 \
  --workers 4 --native-gate 8 --long-gate 4 --mirror-gate 6 --long-gate-opponents checkpoints/tactics checkpoints/striker --seed 314 \
  > runs/whole-body-native14.log 2>&1
grep -E '"event": "native_(long_gate|gate_rejected|confirmation)"' runs/whole-body-native14.log | cut -c1-600
tail -n 2 runs/whole-body-native14.log | cut -c1-500
