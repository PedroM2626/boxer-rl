"""Find a seed where the whole body is knocked down and gets up, and render it."""
import json, sys
import jax, numpy as np
from boxer import spar_match as sm
from boxer.arm_skill import ArmSkill
from boxer.curriculum_env import UnassistedG1
from boxer.curriculum_train import inference, load_policy_params
from boxer.paired_foundation import PairedFoundation
f = UnassistedG1('spar')
mot = lambda p: jax.jit(inference(f, load_policy_params(p)[0]))
motor = sm.corner_motors(mot('checkpoints/spar-native'), mot('checkpoints/spar'))
getup = mot('checkpoints/getup')
pair = PairedFoundation(f, ring=True, floor_body=True)
skills = {1: ArmSkill(load_policy_params('checkpoints/arm-skill')[0])}
for seed in range(100, 160):
    brains = {0: sm.load_brain('checkpoints/whole-body'), 1: sm.load_brain('checkpoints/tactics')}
    result, frames, times = sm.bout(pair, motor, seed, 50., True, brains, 3, skills, 2, getup=getup)
    rose = [c for c in result['counts'] if c['seconds_down'] is not None and c['time'] < 38]
    print(seed, result['clean_punches'], result['knockdowns_suffered'], result['counts'], flush=True)
    if rose:
        result.update(red='checkpoints/whole-body', blue='checkpoints/tactics + arm checkpoints/arm-skill + motor checkpoints/spar',
                      getup='checkpoints/getup')
        sm.render(pair, frames, times, 'fights/whole_body_getup_vs_champion.mp4',
                  f'Red whole-body vs Blue champion | seed {seed} | knockdown, count and get-up (checkpoints/getup)', 25)
        open('fights/whole_body_getup_vs_champion.json', 'w').write(json.dumps(result, indent=1))
        break
