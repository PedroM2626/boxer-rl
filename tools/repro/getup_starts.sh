ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu
P=~/venvs/boxing_curriculum/bin/python
$P -u -m boxer.getup_starts --output runs/getup_starts.npz --states 400 --seed 0 > runs/getup_starts.log 2>&1
tail -2 runs/getup_starts.log
