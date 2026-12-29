import numpy as np, jax
from boxer import spar_match as sm
from boxer.curriculum_env import UnassistedG1
from boxer.curriculum_train import inference, load_policy_params
from boxer.paired_foundation import PairedFoundation
import sys
f = UnassistedG1('spar')
mot = lambda p: jax.jit(inference(f, load_policy_params(p)[0]))
pair = PairedFoundation(f, ring=True)
from boxer.arm_skill import ArmSkill
for name, red, blue in [("wb-champ", "checkpoints/whole-body", "checkpoints/tactics"), ("str-str", "checkpoints/striker", "checkpoints/striker"), ("champ-champ", "checkpoints/tactics", "checkpoints/tactics")]:
    d = []
    step = pair.step
    def logged(a):
        out = step(a)
        r = [pair.data.qpos[m['root']:m['root'] + 2] for m in pair.maps]
        d.append(pair.bodies_touching()); return out
    pair.step = logged
    motor = sm.corner_motors(mot("checkpoints/spar-native"), mot("checkpoints/spar-native" if blue != "checkpoints/tactics" else "checkpoints/spar"))
    skills = {1: ArmSkill(load_policy_params("checkpoints/arm-skill")[0])} if blue == "checkpoints/tactics" else {}
    for seed in (0, 1):
        sm.bout(pair, motor, seed, 30., False, {0: sm.load_brain(red), 1: sm.load_brain(blue)}, 3, skills)
    pair.step = step
    d = np.array(d)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, d.astype(int), 0])))[::2] * .02
    print(name, "touching share", d.mean().round(3), "spells", len(runs), "longest s", runs.max().round(2) if len(runs) else 0, "spells>1s", (runs > 1).sum(), "time in spells>1s", runs[runs > 1].sum().round(1), flush=True)
