"""Native MuJoCo: does the MJX-trained get-up policy stand a fallen robot up?"""
import numpy as np, jax, mujoco
from boxer.curriculum_env import UnassistedG1
from boxer.curriculum_train import inference, load_policy_params
from boxer.paired_foundation import PairedFoundation
from boxer.spar_match import motor_actions
f = UnassistedG1('spar')
getup = jax.jit(inference(f, load_policy_params('runs/getup4-a0/checkpoint')[0]))
motor = jax.jit(inference(f, load_policy_params('checkpoints/spar-native')[0]))
pair = PairedFoundation(f, ring=True, floor_body=True)
pair.stop_on_fall = False
key = jax.random.PRNGKey(0)
results = []
for trial in range(24):
    rng = np.random.default_rng(trial)
    pair.reset(seed=trial)
    m = pair.maps[0]; q = m['root']
    tilt = rng.uniform(1.3, 1.85); heading = rng.uniform(-np.pi, np.pi); yaw = rng.uniform(-np.pi, np.pi)
    axis = np.array([np.cos(heading), np.sin(heading), 0.])
    a = np.r_[np.cos(tilt / 2), np.sin(tilt / 2) * axis]
    b = np.r_[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    quat = np.zeros(4); mujoco.mju_mulQuat(quat, a, b)
    pair.data.qpos[q + 2] = max(.8 * np.cos(tilt) + .05, .3)
    pair.data.qpos[q + 3:q + 7] = quat
    pair.data.qpos[m['q']] = pair.pose + rng.uniform(-.25, .25, 29)
    pair.data.qvel[:] = 0
    mujoco.mj_forward(pair.model, pair.data)
    first_up, ups = None, []
    for t in range(250):  # 5 s
        obs = pair.observation(np.zeros((2, 3)))
        act = motor_actions(motor, obs)
        act[0] = motor_actions(getup, obs)[0]
        pair.step(act)
        up = pair.standing()[0]
        ups.append(up)
        if up and first_up is None:
            first_up = (t + 1) * pair.dt
    results.append((first_up, ups[-1], np.mean(ups[-50:])))
    print(trial, 'first up', first_up, 'up at end', ups[-1], 'blue up', pair.standing()[1], flush=True)
print('ever up', np.mean([r[0] is not None for r in results]), 'up at end', np.mean([r[1] for r in results]))
