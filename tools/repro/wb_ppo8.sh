ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Run 6 with a tenth of the bouts, not a quarter, from the bank (from run 5, as run 6).
$P -u -m boxer.native_finetune --whole-body --init-from checkpoints/whole-body-v2 --output runs/whole-body-native8 \
  --motor checkpoints/spar-native --ring --arm checkpoints/arm-skill \
  --pool checkpoints/whole-body-v2 checkpoints/tactics checkpoints/tactics-highguard-v1 checkpoints/striker checkpoints/striker-v1 \
  --scripted-fraction .3 --high-guard-fraction .6 --steps 1000000 --checkpoint-every 250000 \
  --min-std .05 --learning-rate 1.5e-5 --epochs 2 --fall-penalty 60 --stack-fall-penalty 150 --episode-seconds 20 \
  --tilt-cost 5 --leg-anchor 20 --gamma .99 --arm-motion-cost .05 \
  --start-bank checkpoints/getup-starts/getup_starts.npz --start-bank-fraction .1 \
  --workers 4 --native-gate 4 --long-gate 2 --long-gate-opponents checkpoints/tactics checkpoints/striker --seed 306 \
  > runs/whole-body-native8.log 2>&1
grep -E '"event": "native_(long_gate|gate_rejected|confirmation|promoted)"' runs/whole-body-native8.log | cut -c1-500
tail -2 runs/whole-body-native8.log | cut -c1-500
