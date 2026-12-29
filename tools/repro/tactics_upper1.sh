ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
# Uppercut 1: the champion stack's tactics, widened to 34 -> 8 with the uppercut switch starting
# at mean -0.3 (about one punch in six an uppercut while exploring), a small reward for changing
# punch kind, 30 % scripted bouts (60 % of them behind a held high guard, where uppercuts land best).
$P -u -m boxer.native_finetune --init-from checkpoints/tactics --output runs/tactics-upper1 \
  --motor checkpoints/spar --ring --arm checkpoints/arm-skill \
  --pool checkpoints/tactics checkpoints/tactics-levelhook-v1 checkpoints/tactics-highguard-v1 checkpoints/striker \
  --scripted-fraction .3 --high-guard-fraction .6 --steps 2000000 --checkpoint-every 500000 \
  --learning-rate 3e-5 --new-action-mean -.3 --variety-reward .1 \
  --workers 4 --native-gate 8 --long-gate 4 --long-gate-opponents checkpoints/striker --seed 401 \
  > runs/tactics-upper1.log 2>&1
grep -E '"event": "native_(gate|long_gate|gate_rejected|confirmation|promoted)"' runs/tactics-upper1.log | cut -c1-500
tail -n 2 runs/tactics-upper1.log | cut -c1-600
