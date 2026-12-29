ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. XLA_PYTHON_CLIENT_MEM_FRACTION=.85
P=~/venvs/boxing_curriculum/bin/python
prev="--init-from runs/getup3-a0.45/checkpoint"
show() { python3 -c "
import json,sys; d=json.load(open('$1')); print('$2', {k:{x:(round(v,2) if isinstance(v,float) else v) for x,v in d[k].items() if x in ('ever_up','up_at_end','seconds_to_up')} for k in ('falling','lying')})"; }
for a in 0.38 0.32 0.26 0.2 0.14 0.08 0; do
  out=runs/getup4-a$a
  if [ ! -f $out/checkpoint/latest.json ]; then
    $P -u -m boxer.curriculum_train --stage getup --output $out $prev --steps 30000000 --worlds 1024 \
      --checkpoints 6 --seed 54 --learning-rate 1e-4 --getup-assist $a --getup-head-weight 0 > $out.log 2>&1 || { tail -5 $out.log; exit 1; }
  fi
  $P -u -m boxer.getup_eval $out/checkpoint --assist $a --output $out-assisted.json > /dev/null 2>&1; show $out-assisted.json "$a assisted"
  $P -u -m boxer.getup_eval $out/checkpoint --output $out-eval.json > /dev/null 2>&1; show $out-eval.json "$a alone"
  prev="--init-from $out/checkpoint"
done
