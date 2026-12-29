ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Uppercut 2: as uppercut 1, but the uppercut switch starts at mean 0 (more uppercuts while exploring)
# and, instead of paying a change of punch kind at launch, 1 per clean punch landing within 2 s
# of a clean punch of another kind (a combination). 30 % scripted bouts, 60 % of them behind a high guard.
$P -u -m boxer.native_finetune --init-from checkpoints/tactics --output runs/tactics-upper2 \
  --motor checkpoints/spar --ring --arm checkpoints/arm-skill \
  --pool checkpoints/tactics checkpoints/tactics-levelhook-v1 checkpoints/tactics-highguard-v1 checkpoints/striker \
  --scripted-fraction .3 --high-guard-fraction .6 --steps 2000000 --checkpoint-every 500000 \
  --learning-rate 3e-5 --new-action-mean 0 --combo-reward 1 \
  --workers 4 --native-gate 8 --long-gate 4 --long-gate-opponents checkpoints/striker --seed 402 \
  > runs/tactics-upper2.log 2>&1
grep -E '"event": "native_(gate|long_gate|gate_rejected|confirmation|promoted)"' runs/tactics-upper2.log | cut -c1-500
tail -n 2 runs/tactics-upper2.log | cut -c1-600
