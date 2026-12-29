ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. XLA_PYTHON_CLIENT_MEM_FRACTION=.85 MUJOCO_GL=egl
P=~/venvs/boxing_curriculum/bin/python
prev=""
for a in 0.7 0.45 0.2 0; do
  out=runs/getup3-a$a
  if [ ! -f $out/checkpoint/latest.json ]; then
    $P -u -m boxer.curriculum_train --stage getup --output $out $prev --steps 40000000 --worlds 1024 \
      --checkpoints 8 --seed 53 --learning-rate 1e-4 --getup-assist $a --getup-head-weight 0 > $out.log 2>&1 || { tail -5 $out.log; exit 1; }
  fi
  $P -u -m boxer.getup_eval $out/checkpoint --output $out-eval.json 2>&1 | grep '^{' | python3 -c "
import json,sys; d=json.loads(sys.stdin.read()); print('$a', {k:{x:(round(v,2) if isinstance(v,float) else v) for x,v in d[k].items() if x in ('ever_up','up_at_end','seconds_to_up','end_height')} for k in ('standing','falling','lying')})"
  prev="--init-from $out/checkpoint"
done
