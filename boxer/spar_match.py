"""Two unassisted G1 boxers fight in native MuJoCo.

Each corner is a three-layer controller:

* legs and waist: the learned full-body motor (normally the ``spar`` stage,
  trained to keep balance while its arms punch and it gets shoved);
* arms: the same arm moves the ``spar`` stage trains under
  (``boxer.moves``: straights and hooks from a normal or high guard), latched at
  launch and retracted to the guard;
* tactics: footwork commands and when, with which hand and at what height to
  punch. Either the scripted ``RingBrain`` or a learned self-play policy from
  ``boxer.tactics_train`` (``PolicyBrain``), chosen per corner.

A corner can instead be a striker (``boxer.striker``): one policy for
footwork and both arms' joint targets, in place of tactics and scripted arms.

No pelvis springs, welds or root forces. By default the first knockdown
ends the bout; otherwise it goes the distance and is decided on clean
punches. With ``knockdowns=N`` (``--knockdowns N``, N > 1) a knockdown is
counted and the referee restarts the bout instead. Only real falls count
(pelvis below 0.55 m or torso tilted past the limit), not the foundation's
self-trip rule (a foot touching the robot's own other foot or shin). Both
are reset standing at fresh starting positions, scores and the clock carry
on, and the N-th knockdown of one boxer stops the bout (TKO). Each knockdown
scored is worth ``KNOCKDOWN_POINTS`` clean punches on the cards.

With a get-up policy (``--getup``, trained in the ``getup`` stage) there is
no restart: the referee counts. The fallen boxer's get-up policy acts until
it has stood (``PairedFoundation.standing``) for ``COUNT_STEADY`` seconds
and the mandatory count (``MANDATORY_COUNT``, as in boxing's eight count) is
over; the other boxer waits in guard on its leg motor; then the bout goes on
from where they are. Still down after ``count_seconds``: knocked out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from boxer import moves
from boxer.curriculum_env import LEFT_ARM, UnassistedG1
from boxer.curriculum_train import inference, load_policy_params
from boxer.paired_foundation import PairedFoundation, bout_clock

KNOCKDOWN_POINTS = 10
COUNT_STEADY = .5          # seconds standing that end the referee's count
MANDATORY_COUNT = 8.       # but never before this many seconds after the knockdown
# Constant motor inputs, passed as NumPy so a step costs no extra JAX dispatch.
MOTOR_PRIVILEGED = np.zeros((2, 216), np.float32)
MOTOR_KEY = np.zeros(2, np.uint32)          # == jax.random.PRNGKey(0)


def motor_actions(motor, obs):
    """Both boxers' 29 joint targets from the motor (copy, safe to edit)."""
    action, _ = motor({'state': obs, 'privileged_state': MOTOR_PRIVILEGED}, MOTOR_KEY)
    return np.array(action)


def corner_motors(red, blue):
    """One motor whose row ``i`` (corner ``i``'s joint targets) comes from motor ``i``."""
    def motor(inputs, key):
        return np.stack([np.asarray(red(inputs, key)[0])[0], np.asarray(blue(inputs, key)[0])[1]]), None
    return motor


class PunchArm:
    """NumPy twin of the batched arm controller (``boxer.moves``) for one boxer.

    Holds the normal or high guard and runs one straight or hook at a time,
    latched at launch.
    """

    def __init__(self, pose, action_scale, dt):
        self.pose, self.scale, self.dt = np.asarray(pose), action_scale, dt
        self.age, self.hand, self.target, self.speed, self.aim = -1.0, 0, np.zeros(4), 1.0, 0.0
        self.move, self.high = moves.STRAIGHT, False
        # Learned correction to the punching arm's (shoulder, elbow) targets,
        # left-arm convention; set each step by ``arm_skill.ArmSkill``.
        self.residual = np.zeros(4)

    @property
    def ready(self):
        return self.age < 0

    def features(self):
        """(age fraction, active, hand sign, aim, hook, high guard, uppercut), as ``TacticsEnv._arm_features``."""
        active = self.age >= 0
        extend, retract = moves.durations(np, self.move, self.dt)
        return np.array([max(self.age, 0) / (extend + retract), float(active),
                         (2. * self.hand - 1) if active else 0., self.aim if active else 0.,
                         float(active and self.move == moves.HOOK), float(self.high),
                         float(active and self.move == moves.UPPERCUT)])

    def launch(self, hand, aim, rng, move=moves.STRAIGHT):
        self.hand, self.age, self.aim, self.move = int(hand), 0.0, float(aim), int(move)
        self.target = moves.strike_pose(np, self.move, self.aim, rng.uniform(-.06, .06, 4))
        self.speed = rng.uniform(.9, 1.15)
        self.residual = np.zeros(4)

    def actions(self, high=None):
        """14 arm actions for this step; ``high`` sets the guard height."""
        if high is not None:
            self.high = bool(high)
        arms = np.zeros(14)
        for side in range(2):
            start = LEFT_ARM + 7 * side
            guard = self.pose[start:start + 4]
            rest = moves.rest_pose(np, moves.mirror(np, guard, side), self.high)
            pose = rest
            if self.age >= 0 and self.hand == side:
                pose = moves.punch_pose(np, self.move, self.aim, self.target, self.age, rest, self.dt)
                pose = pose + self.residual
            arms[7 * side:7 * side + 4] = (moves.mirror(np, pose, side) - guard) / self.scale
        if self.age >= 0:
            self.age += self.speed
            if moves.finished(np, self.move, self.age, self.dt):
                self.age, self.residual = -1.0, np.zeros(4)
        return arms


class RingBrain:
    """Scripted tactics: close to range, punch in combos, step back, circle."""

    def __init__(self, rng, aggression=1.0, reach=.62, move=None, high=False):
        """``move``: always throw this ``boxer.moves`` punch (default straights);
        ``high``: hold the high guard. Both exist for move diagnostics."""
        self.rng, self.aggression, self.reach = rng, aggression, reach
        self.move, self.high = move, high
        self.wait = int(rng.integers(5, 30))
        self.circle, self.circle_steps = 0.0, 0

    def decide(self, distance, local, arm):
        """``local`` is the opponent's offset in this boxer's pelvis frame."""
        heading = float(np.clip(np.arctan2(local[1], local[0]), -.5, .5))
        direction = local / max(distance, 1e-6)
        if distance > self.reach + .08:
            speed = float(np.clip((distance - self.reach) * .8, .05, .4))
        elif distance < self.reach - .12:
            speed = -.15
        else:
            speed = 0.0
        command = [speed * direction[0], speed * direction[1], heading]
        if self.circle_steps <= 0 and self.rng.random() < .01:
            self.circle, self.circle_steps = self.rng.choice([-.1, .1]), 50
        if self.circle_steps > 0 and distance < self.reach + .2:
            command[1] += self.circle
            self.circle_steps -= 1
        self.wait -= 1
        punch = None
        if arm.ready and self.wait <= 0 and distance < self.reach + .1 and abs(heading) < .35:
            punch = (int(self.rng.integers(0, 2)), float(self.rng.random() > .5))
            if self.move is not None:
                punch += (int(self.move),)
            # Combos: a short pause after most punches, a long reset now and then.
            self.wait = int(self.rng.integers(2, 12) if self.rng.random() < .6 * self.aggression
                            else self.rng.integers(20, 50))
        return np.asarray(command), punch


class PolicyBrain:
    """A learned tactics policy (``boxer.tactics_train``) playing one corner."""

    def __init__(self, params, deterministic=True):
        from boxer.tactics_env import tactics_policy
        policy = tactics_policy(params, deterministic=deterministic)

        def act(obs, key):
            key, sub = jax.random.split(key)
            return policy(obs, sub)[0], key
        # Splitting the key inside the jitted call saves per-step dispatch.
        self.act = jax.jit(act)
        self.key = jax.random.PRNGKey(0)

    def decide_pair(self, pair, i, arms, clock):
        from boxer.tactics_env import decode, observe_tactics
        bodies = [_body(pair, k) for k in range(2)]
        obs = observe_tactics(np, bodies[i], bodies[1 - i], arms[i].features(), arms[1 - i].features(), clock)
        tactics, self.key = self.act(np.asarray(obs, np.float32), self.key)
        tactics = np.asarray(tactics, np.float64)
        delta = bodies[1 - i]['pos'] - bodies[i]['pos']
        command, want, hand, aim, move, high = decode(tactics, np.linalg.norm(delta),
                                                      bodies[i]['rot'].T @ delta)
        punch = (int(hand), float(aim), int(move)) if want and arms[i].ready else None
        return command, punch, bool(high)


def load_brain(path, deterministic=True):
    """A learned corner: tactics (``PolicyBrain``), a striker (``boxer.striker``) or a
    whole-body policy (``boxer.whole_body``), told apart by their network sizes."""
    from boxer.striker import StrikerBrain, is_striker
    from boxer.whole_body import WholeBodyBrain, is_whole_body
    params = load_policy_params(path)[0]
    kind = WholeBodyBrain if is_whole_body(params) else StrikerBrain if is_striker(params) else PolicyBrain
    return kind(params, deterministic=deterministic)


def _new_arm(pair, brain):
    """The brain's own arm (a striker drives its arms itself) or the scripted one."""
    if hasattr(brain, 'new_arm'):
        return brain.new_arm(pair)
    return PunchArm(pair.pose, pair.action_scale, pair.dt)


def _body(pair, i):
    m = pair.maps[i]
    rot = pair.data.site(m['side'] + 'imu_in_pelvis').xmat.reshape(3, 3)[:2, :2].copy()
    rot /= max(np.linalg.norm(rot[:, 0]), 1e-6)
    return dict(pos=pair.data.qpos[m['root']:m['root'] + 2].copy(), rot=rot,
                vel=pair.data.qvel[m['rootv']:m['rootv'] + 2].copy(),
                up=float(pair.data.sensor(m['side'] + 'upvector_torso').data[2]),
                # float32, as when this subtracted the JAX array directly.
                height=float(np.float32(pair.data.qpos[m['root'] + 2]) - pair.init_height32))


def bout(pair, motor, seed, seconds=20.0, record=False, brains=None, knockdowns=1, arm_skills=None,
         frame_every=2, clinch_break=0., getup=None, count_seconds=10., mandatory_count=MANDATORY_COUNT,
         count_separate=0., observer=None, slip_seconds=None):
    """One bout; ``brains`` maps corner -> PolicyBrain, others are scripted.

    ``knockdowns``: knockdowns of one boxer that stop the bout (1: the first
    fall ends it, the original rule). ``arm_skills`` maps corner ->
    ``arm_skill.ArmSkill`` that steers that corner's punches. When
    ``record``, a frame is kept every ``frame_every`` control steps.
    ``observer(elapsed, pair, outcome)``, if given, is called after every
    boxing step (not during a count), before any restart.
    ``clinch_break``: seconds of unbroken body contact (anything but fists
    and forearms, ``PairedFoundation.bodies_touching``) after which the
    referee separates the boxers to fresh spots, as after a knockdown but
    with nothing counted; 0 never breaks.
    ``getup``: a get-up policy (as ``motor``, both rows); knockdowns are then
    counted where they happen instead of restarted (module docstring). The
    pair needs ``floor_body`` colliders for it.

    Networks run on the CPU even when a GPU is visible. GPU float32 matmuls
    use TF32 by default (motor actions differ by up to 5e-4), and a bout is
    chaotic enough that the same seed then plays out differently. On the CPU
    a seed always replays the same bout.
    """
    # Under knockdown rules only real falls count: a robot whose feet touch
    # (the foundation's self-trip rule) is still standing and boxes on.
    trips, pair.self_trip_falls = pair.self_trip_falls, knockdowns == 1
    try:
        with jax.default_device(jax.devices('cpu')[0]):
            return _bout(pair, motor, seed, seconds, record, brains, knockdowns, arm_skills or {},
                         frame_every, clinch_break, getup, count_seconds, mandatory_count, count_separate,
                         observer, slip_seconds)
    finally:
        pair.self_trip_falls = trips
        pair.stop_on_fall = True


def _bout(pair, motor, seed, seconds, record, brains, knockdowns, arm_skills, frame_every=2, clinch_break=0.,
          getup=None, count_seconds=10., mandatory_count=MANDATORY_COUNT, count_separate=0., observer=None,
          slip_seconds=None):
    from boxer.paired_foundation import slip_window as resolve_slip_window
    slip_seconds = resolve_slip_window(slip_seconds)
    if getup is not None and not pair.floor_body:
        raise ValueError("getting up needs a pair built with floor_body colliders")
    rng = np.random.default_rng(seed)
    pair.reset(seed=seed)
    brains = [(brains or {}).get(i) or RingBrain(np.random.default_rng([seed, i]))
              for i in range(2)]
    arms = [_new_arm(pair, brain) for brain in brains]
    scored, thrown, frames, times, events = np.zeros(2), np.zeros(2, int), [], [], []
    stamina_sum, stamina_low, stamina_steps = np.zeros(2), np.ones(2), 0
    blocked, clashed, missed, evaded = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)   # by attacking corner
    hooks, uppercuts, guarded, high = np.zeros(2, int), np.zeros(2, int), np.zeros(2, int), [False, False]
    fallen = np.zeros(2, bool)
    downs, restarts = np.zeros(2, int), []
    slips, last_hit_time = np.zeros(2, int), np.full(2, -np.inf)
    turned_away = np.zeros(2, int)      # steps facing more than 45 deg off the opponent
    roped = np.zeros(2, int)            # steps touching the ropes
    clinched, holding, breaks = 0, 0, []   # steps in body contact, current spell, referee breaks
    # Radians the shoulder and elbow targets of both arms move, summed over steps.
    arm_joints = np.r_[LEFT_ARM:LEFT_ARM + 4, LEFT_ARM + 7:LEFT_ARM + 11]
    motion, last_arms = np.zeros(2), None
    # The referee's count: who is down, since when, and for how long they have stood.
    down, down_since, steady = np.zeros(2, bool), np.zeros(2), np.zeros(2, int)
    counts, counted_out = [], np.zeros(2, bool)
    pair.stop_on_fall = True
    steps = int(round(seconds / pair.dt))
    for t in range(steps):
        if down.any():
            obs = pair.observation(np.zeros((2, 3)))
            action, lifted = motor_actions(motor, obs), motor_actions(getup, obs)
            for i in range(2):
                if down[i]:
                    action[i] = lifted[i]
                else:
                    action[i, LEFT_ARM:] = arms[i].actions(False)
            pair.step(action)
            elapsed = (t + 1) * pair.dt
            if record and t % frame_every == 0:
                frames.append(pair.data.qpos.copy())
                times.append((elapsed, scored.copy(), downs.copy()))
            standing = pair.standing()
            # The waiting boxer can fall too: a knockdown of its own.
            new = ~down & pair.fallen() & ~standing
            if new.any():
                downs += new
                down |= new
                down_since[new] = elapsed
                counts.append(dict(time=round(elapsed, 3), fallen=new.tolist(), seconds_down=None))
            steady = np.where(down & standing, steady + 1, 0)
            for i in np.flatnonzero(down & (steady * pair.dt >= COUNT_STEADY)
                                    & (elapsed - down_since >= mandatory_count)):
                down[i] = False
                for c in counts:
                    if c['fallen'][i] and c['seconds_down'] is None:
                        c['seconds_down'] = round(elapsed - down_since[i], 2)
            counted_out = down & (elapsed - down_since >= count_seconds)
            if counted_out.any() or downs.max() >= knockdowns:
                break
            if not down.any():
                # Both up: box on from here, or from neutral spots ``count_separate`` apart.
                if count_separate:
                    pair.separate(count_separate)
                pair.stop_on_fall = True
                arms = [_new_arm(pair, brain) for brain in brains]
                last_arms = None
            continue
        roots = [pair.data.qpos[m['root']:m['root'] + 2] for m in pair.maps]
        commands, launches = [], []
        for i, m in enumerate(pair.maps):
            delta = roots[1 - i] - roots[i]
            rotation = pair.data.site(m['side'] + 'imu_in_pelvis').xmat.reshape(3, 3)
            local = rotation[:2, :2].T @ delta
            turned_away[i] += abs(np.arctan2(local[1], local[0])) > np.pi / 4
            if hasattr(brains[i], 'decide_pair'):
                command, punch, high[i] = brains[i].decide_pair(pair, i, arms, bout_clock(t, steps))
            else:
                command, punch = brains[i].decide(float(np.linalg.norm(delta)), local, arms[i])
                high[i] = getattr(brains[i], 'high', False)
            commands.append(command)
            if punch is not None:
                arms[i].launch(*punch[:2], rng, *punch[2:])
                thrown[i] += 1
                hooks[i] += len(punch) > 2 and punch[2] == moves.HOOK
                uppercuts[i] += len(punch) > 2 and punch[2] == moves.UPPERCUT
            elif getattr(arms[i], 'launched', False):
                thrown[i] += 1          # a striker's arm left the guard
        commands = np.clip(commands, [-.35, -.25, -.5], [.55, .25, .5])
        obs = pair.observation(commands)
        action = motor_actions(motor, obs)
        for i in range(2):
            if hasattr(brains[i], 'legs'):     # a whole-body policy sets its own legs and waist
                action[i, :LEFT_ARM] = brains[i].legs
            if i in arm_skills:
                arm_skills[i].steer(pair, i, arms[i])
            action[i, LEFT_ARM:] = arms[i].actions(high[i])
            guarded[i] += high[i]
        if last_arms is not None:
            motion += np.abs(action[:, arm_joints] - last_arms).sum(1) * pair.action_scale
        last_arms = action[:, arm_joints].copy()
        outcome = pair.step(action)
        roped += pair.on_ropes()
        elapsed = (t + 1) * pair.dt
        if observer is not None:
            observer(elapsed, pair, outcome)
        touching = pair.bodies_touching()
        clinched += touching
        holding = holding + 1 if touching else 0
        if outcome['scored'].any():
            log = getattr(getattr(pair, 'scorecard', None), 'log', None)
            events.append(dict(time=round(elapsed, 3),
                               scored=outcome['scored'].tolist(),
                               # The scorecard's own entries: their impulse keeps
                               # growing over the punch's contact window.
                               **({} if not log else dict(punches=log[-int(outcome['scored'].sum()):]))))
        scored += outcome['scored']
        if outcome['scored'].any():
            for k in range(2):
                if outcome['scored'][k] > 0:
                    last_hit_time[k] = elapsed
        if 'stamina' in outcome:
            stamina_sum += outcome['stamina']
            stamina_low = np.minimum(stamina_low, outcome['stamina'])
            stamina_steps += 1
        # Pairs without the defense counters (test doubles) leave them at zero.
        blocked += outcome.get('blocked', 0.)
        clashed += outcome.get('clashed', 0.)
        missed += outcome.get('missed', 0.)
        evaded += outcome.get('evaded', 0.)
        if record and t % frame_every == 0:
            frames.append(pair.data.qpos.copy())
            times.append((elapsed, scored.copy(), downs.copy()))
        if outcome['done']:
            fallen = np.asarray(outcome['fallen'], bool)
            if slip_seconds > 0:
                real_kd = fallen & ((elapsed - last_hit_time[::-1]) <= slip_seconds)
                slip = fallen & ~real_kd
                slips += slip
                downs += real_kd
            else:
                real_kd, slip = fallen, np.zeros(2, bool)
                downs += fallen
            if downs.max() >= knockdowns or t == steps - 1:
                break
            if getup is not None:
                # The referee counts; the bout goes on where it is.
                down, steady[:] = fallen.copy(), 0
                down_since[fallen] = elapsed
                counts.append(dict(time=round(elapsed, 3), fallen=fallen.tolist(), seconds_down=None))
                pair.done, pair.stop_on_fall = False, False
                arms = [_new_arm(pair, brain) for brain in brains]   # back to the guard
                last_hit_time[:] = -np.inf
                continue
            # The referee's restart: both boxers stand again at fresh spots.
            entry = dict(time=round(elapsed, 3), fallen=fallen.tolist())
            if slip_seconds > 0:
                entry['slip'] = slip.tolist()
            restarts.append(entry)
            pair.reset(seed=int(rng.integers(1 << 30)))
            arms = [_new_arm(pair, brain) for brain in brains]
            fallen = np.zeros(2, bool)
            last_hit_time[:] = -np.inf
            last_arms = None
        elif clinch_break and holding * pair.dt >= clinch_break and t < steps - 1:
            # The referee's break: separated to fresh spots, nothing counted.
            breaks.append(round(elapsed, 3))
            pair.reset(seed=int(rng.integers(1 << 30)))
            arms = [_new_arm(pair, brain) for brain in brains]
            holding, last_arms = 0, None
    stopped = (downs >= knockdowns) | counted_out
    cards = scored + KNOCKDOWN_POINTS * downs[::-1]
    if knockdowns > 1:
        fallen = stopped
    if fallen.any() and not fallen.all():
        winner = int(np.flatnonzero(~fallen)[0])
        method = 'ko' if counted_out.any() else 'knockdown' if knockdowns == 1 else 'tko'
    elif fallen.all():
        winner, method = None, 'double knockdown'
    elif cards[0] != cards[1]:
        winner, method = int(np.argmax(cards)), 'points'
    else:
        winner, method = None, 'draw'
    result = dict(seed=seed, seconds=round(min(steps, t + 1) * pair.dt, 2), clean_punches=scored.tolist(),
                  knockdowns_suffered=downs.tolist(), restarts=restarts, counts=counts,
                  counted_out=counted_out.tolist(), cards=cards.tolist(),
                  **({} if slip_seconds <= 0 else dict(slips_suffered=slips.tolist(), slip_window=slip_seconds)),
                  punches_thrown=thrown.tolist(), hooks_thrown=hooks.tolist(),
                  uppercuts_thrown=uppercuts.tolist(),
                  high_guard_seconds=(guarded * pair.dt).round(2).tolist(),
                  turned_away_seconds=(turned_away * pair.dt).round(2).tolist(),
                  rope_seconds=(roped * pair.dt).round(2).tolist(), fallen=fallen.tolist(),
                  clinch_seconds=round(clinched * pair.dt, 2), clinch_breaks=breaks,
                  arm_motion_rad=motion.round(1).tolist(),
                  punches_blocked=blocked.tolist(), punches_clashed=clashed.tolist(),
                  punches_missed=missed.tolist(),
                  punches_evaded=evaded.tolist(),
                  **({} if not hasattr(pair, 'stamina') else dict(
                      arm_work_j=pair.stamina.work.round(1).tolist(),
                      stamina_mean=(stamina_sum / max(stamina_steps, 1)).round(3).tolist(),
                      stamina_low=stamina_low.round(3).tolist())),
                  winner=None if winner is None else ('red', 'blue')[winner],
                  method=method, impact_events=events)
    return result, frames, times


def defense_summary(bouts, first):
    """Per bout, for the first-named and the second boxer: the opponent's punches
    that landed clean, were blocked, met its own punch (glove on glove, not a
    block), missed and were evaded (a miss while the target moved away,
    ``boxer.defense``), and the share stopped by its own guard or slipped
    among those that landed, were blocked or were evaded."""
    out = {}
    for name, me in (("first", True), ("second", False)):
        rows = []
        for b in bouts:
            k = (0 if b['red'] == first else 1) if me else (1 if b['red'] == first else 0)
            o = 1 - k
            rows.append([b['clean_punches'][o], b['punches_blocked'][o], b['punches_missed'][o],
                         b['punches_evaded'][o], b.get('punches_clashed', [0., 0.])[o]])
        landed, blocked, missed, evaded, clashed = np.mean(rows, axis=0)
        out[name] = dict(taken_per_bout=float(landed), blocked_per_bout=float(blocked),
                         clashed_per_bout=float(clashed),
                         missed_per_bout=float(missed), evaded_per_bout=float(evaded),
                         defended_share=float((blocked + evaded) / max(landed + blocked + evaded, 1e-9)))
    return out


def resample(model, frames, times, fps):
    """Frames at ``fps`` from recorded ones, interpolated between neighbouring states.

    Joint angles and positions are blended linearly and free/ball joint
    quaternions normalized after the blend (recorded states are 20 ms apart).
    Never blends across a referee restart: frames there hold the last state.
    """
    import mujoco
    free, ball = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)
    quats = [int(model.jnt_qposadr[j]) + (3 if model.jnt_type[j] == free else 0)
             for j in range(model.njnt) if model.jnt_type[j] in (free, ball)]
    stamps = np.array([t[0] for t in times])
    out_frames, out_times = [], []
    j = 0
    for now in np.arange(stamps[0], stamps[-1] + 1e-9, 1. / fps):
        while j + 1 < len(stamps) and stamps[j + 1] <= now + 1e-9:
            j += 1
        qpos = frames[j]
        if j + 1 < len(stamps) and (times[j + 1][2] == times[j][2]).all():
            w = (now - stamps[j]) / (stamps[j + 1] - stamps[j])
            following = frames[j + 1].copy()
            for a in quats:
                if following[a:a + 4] @ qpos[a:a + 4] < 0:
                    following[a:a + 4] *= -1
            qpos = (1 - w) * qpos + w * following
            for a in quats:
                qpos[a:a + 4] /= np.linalg.norm(qpos[a:a + 4])
        out_frames.append(qpos)
        out_times.append((now, *times[j][1:]))
    return out_frames, out_times


def render(pair, frames, times, path, caption, fps=25):
    """Writes the bout at ``fps``; frames are resampled when recorded at another rate."""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw
    from boxer.paired_foundation import build_pair
    model = build_pair(pair.foundation, visual_fists=True, ring=pair.ring, floor_body=pair.floor_body)
    data = mujoco.MjData(model)
    if len(frames) > 1 and abs((times[1][0] - times[0][0]) * fps - 1) > 1e-6:
        frames, times = resample(model, frames, times, fps)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3.6, 100, -15
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=540, width=960) as renderer, \
            imageio.get_writer(path, fps=fps) as writer:
        last_down, downs_before = -np.inf, np.zeros(2)
        for qpos, (elapsed, score, downs) in zip(frames, times):
            if (downs != downs_before).any():
                last_down, downs_before = elapsed, downs
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            roots = [qpos[m['root']:m['root'] + 3] for m in pair.maps]
            camera.lookat[:] = [*(np.mean(roots, axis=0)[:2]), .8]
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 960, 44), fill='black')
            draw.text((10, 6), caption, fill='white')
            knockdowns = f'   knockdowns {int(downs[0])}-{int(downs[1])}' if downs.any() else ''
            draw.text((10, 25), f'{elapsed:6.2f} s   Red {int(score[0])}  -  Blue {int(score[1])}{knockdowns}'
                      '   | free legs, no pelvis support', fill='white')
            if elapsed - last_down < 2.:
                draw.rectangle((330, 470, 630, 510), fill='darkred')
                draw.text((345, 482), 'KNOCKDOWN - referee count' if pair.floor_body
                          else 'KNOCKDOWN - referee restart', fill='white')
            writer.append_data(np.asarray(image))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path("checkpoints/spar"))
    parser.add_argument('--blue-checkpoint', type=Path,
                        help='a different leg motor for blue (default: --checkpoint for both)')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--seconds', type=float, default=20.0)
    parser.add_argument('--output', type=Path, default=Path('runs/spar/match.json'))
    parser.add_argument('--video', type=Path, help='render the first seed')
    parser.add_argument('--fps', type=int, default=60, help='video frame rate')
    parser.add_argument('--red-tactics', type=Path,
                        help='learned tactics (or striker, boxer.striker) checkpoint for red')
    parser.add_argument('--blue-tactics', type=Path, help='learned tactics checkpoint for blue')
    parser.add_argument('--knockdowns', type=int, default=1,
                        help='knockdowns of one boxer that stop the bout; earlier ones restart it')
    parser.add_argument('--ring', action='store_true', help='fight inside the roped ring')
    parser.add_argument('--red-arm', type=Path, help='arm-skill checkpoint steering red punches')
    parser.add_argument('--blue-arm', type=Path, help='arm-skill checkpoint steering blue punches')
    parser.add_argument('--clinch-break', type=float, default=0.,
                        help='seconds of body contact before the referee separates the boxers (0: never)')
    parser.add_argument('--getup', type=Path,
                        help='get-up policy (stage getup): knockdowns are counted, not restarted')
    parser.add_argument('--count-seconds', type=float, default=10.,
                        help='with --getup: seconds down before a knockout')
    parser.add_argument('--count-separate', type=float, default=0.,
                        help='with --getup: metres apart the referee sets the boxers after a count (0: where they are)')
    parser.add_argument('--mandatory-count', type=float, default=MANDATORY_COUNT,
                        help='with --getup: seconds after a knockdown before boxing resumes, even if up')
    parser.add_argument('--fixed-clock', type=float,
                        help='hold the bout clock the policies observe at this share of the bout')
    parser.add_argument('--punch-impulse', type=float,
                        help='power rule: impulse (N s) a clean punch must carry (default 0.5)')
    parser.add_argument('--slip-window', type=float,
                        help='slip rule: seconds after a clean punch within which an opponent fall '
                             'counts as a knockdown (0 or omitted: every fall counts)')
    parser.add_argument('--stamina', type=float, nargs='+', metavar='VALUE',
                        help='arm fatigue for both corners: energy store (J), refill rate (W) and '
                             'optionally the strength left when empty (paired_foundation.Stamina)')
    parser.add_argument('--swap', action='store_true',
                        help='also play every seed with the tactics exchanged between corners')
    args = parser.parse_args(argv)
    if args.fixed_clock is not None:
        import os
        from boxer.paired_foundation import FIXED_CLOCK_ENV
        os.environ[FIXED_CLOCK_ENV] = str(args.fixed_clock)
    if args.punch_impulse is not None:
        import os
        from boxer.paired_foundation import PUNCH_IMPULSE_ENV
        os.environ[PUNCH_IMPULSE_ENV] = str(args.punch_impulse)
    if args.slip_window is not None:
        import os
        from boxer.paired_foundation import SLIP_WINDOW_ENV
        os.environ[SLIP_WINDOW_ENV] = str(args.slip_window)
    params, metadata = load_policy_params(args.checkpoint)
    tactics = {i: load_brain(path)
               for i, path in enumerate((args.red_tactics, args.blue_tactics)) if path}
    names = [str(path) if path else 'scripted' for path in (args.red_tactics, args.blue_tactics)]
    from boxer.arm_skill import ArmSkill
    skills = {i: ArmSkill(load_policy_params(path)[0])
              for i, path in enumerate((args.red_arm, args.blue_arm)) if path}
    # A corner's arm skill belongs to the policy named for it, like its tactics.
    names = [n + (f' + arm {p}' if p else '') for n, p in zip(names, (args.red_arm, args.blue_arm))]
    foundation = UnassistedG1('spar')
    motor = jax.jit(inference(foundation, params))
    motors = [motor, motor]
    if args.blue_checkpoint:
        # So is its leg motor: the two stacks differ from the legs up.
        motors[1] = jax.jit(inference(foundation, load_policy_params(args.blue_checkpoint)[0]))
        names = [n + f' + motor {p}' for n, p in zip(names, (args.checkpoint, args.blue_checkpoint))]
    pair = PairedFoundation(foundation, ring=args.ring, floor_body=args.getup is not None)
    if args.stamina:
        from boxer.paired_foundation import Stamina
        pair.stamina = Stamina(*args.stamina)
    getup = jax.jit(inference(foundation, load_policy_params(args.getup)[0])) if args.getup else None
    bouts = []
    schedule = [(seed, False) for seed in args.seeds]
    if args.swap:
        schedule += [(seed, True) for seed in args.seeds]
    for index, (seed, swapped) in enumerate(schedule):
        record = args.video is not None and index == 0
        brains = {1 - i if swapped else i: brain for i, brain in tactics.items()}
        arm_skills = {1 - i if swapped else i: skill for i, skill in skills.items()}
        if args.blue_checkpoint:
            motor = corner_motors(*(motors[::-1] if swapped else motors))
        # Every control step (50 Hz) when the video rate is not 25 fps, for resampling.
        result, frames, times = bout(pair, motor, seed, args.seconds, record, brains, args.knockdowns,
                                     arm_skills, 2 if args.fps == 25 else 1, args.clinch_break,
                                     getup, args.count_seconds, args.mandatory_count,
                                     args.count_separate)
        result.update(red=names[1] if swapped else names[0], blue=names[0] if swapped else names[1])
        bouts.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != 'impact_events'}), flush=True)
        if record:
            render(pair, frames, times, args.video,
                   f"Red {result['red']} vs Blue {result['blue']} | seed {seed}", args.fps)
    survived = sum(not any(b['fallen']) for b in bouts)
    # Win rate of the tactics named for red at launch, across both corner assignments.
    first = names[0]
    wins = sum(b['winner'] == ('red' if b['red'] == first else 'blue') for b in bouts if b['winner'])
    losses = sum(1 for b in bouts if b['winner']) - wins
    points = [b['clean_punches'][0 if b['red'] == first else 1] for b in bouts]
    against = [b['clean_punches'][1 if b['red'] == first else 0] for b in bouts]
    downs = [sum(b['knockdowns_suffered'][k if b['red'] == first else 1 - k] for b in bouts) for k in (0, 1)]
    rise = [c['seconds_down'] for b in bouts for c in b['counts'] if c['seconds_down'] is not None]
    summary = dict(checkpoint=str(args.checkpoint), stage=metadata['stage'],
                   stage_steps=metadata['stage_steps'], checkpoint_sha256=metadata['sha256'],
                   bouts=len(bouts), went_the_distance=survived,
                   knockdowns=sum(b['method'] == 'knockdown' for b in bouts),
                   stoppages=sum(b['method'] in ('knockdown', 'tko', 'ko', 'double knockdown') for b in bouts),
                   total_knockdowns=int(sum(sum(b['knockdowns_suffered']) for b in bouts)),
                   **({} if not args.slip_window else dict(
                       total_slips=int(sum(sum(b.get('slips_suffered', (0, 0))) for b in bouts)),
                       slip_window=args.slip_window)),
                   mean_seconds=float(np.mean([b['seconds'] for b in bouts])),
                   clean_punches_per_bout=float(np.mean([sum(b['clean_punches']) for b in bouts])),
                   punches_thrown_per_bout=float(np.mean([sum(b['punches_thrown']) for b in bouts])),
                   turned_away_seconds_per_boxer=float(np.mean([b['turned_away_seconds'] for b in bouts])),
                   ring=args.ring, rope_seconds_per_boxer=float(np.mean([b['rope_seconds'] for b in bouts])),
                   clinch_seconds_per_bout=float(np.mean([b['clinch_seconds'] for b in bouts])),
                   clinch_breaks=int(sum(len(b['clinch_breaks']) for b in bouts)),
                   getup=str(args.getup) if args.getup else None, count_separate=args.count_separate,
                   knockouts=sum(b['method'] == 'ko' for b in bouts),
                   seconds_down_per_count=float(np.mean(rise)) if rise else None,
                   tactics=dict(first=names[0], second=names[1], first_wins=wins, first_losses=losses,
                                draws=len(bouts) - wins - losses,
                                first_clean_per_bout=float(np.mean(points)),
                                second_clean_per_bout=float(np.mean(against)),
                                first_knockdowns=int(downs[0]), second_knockdowns=int(downs[1])),
                   defense=defense_summary(bouts, first),
                   assistance=False, results=bouts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'results'}), flush=True)


if __name__ == '__main__':
    main()
