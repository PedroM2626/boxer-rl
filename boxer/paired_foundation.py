"""Native MuJoCo transfer harness for two unassisted foundation actors.

The learned feet, dynamics and 103-input interface come from the foundation.
Opponent collision geometry is additional physics, never a stabilizing force.
This harness is deliberately separate from legacy assisted boxing controllers.
"""
from __future__ import annotations

from math import isfinite
import os

import mujoco

import numpy as np

from boxer import scene
from boxer.impact_scorecard import ImpactScorecard

# The opponent's arms and gloves: a punch landing there is blocked.
GUARD_GEOMS = tuple(name for name in scene.UPPER_TARGET_GEOMS
                    if name not in ("head_collision", "torso_collision"))
# A fist on a glove that is itself driving at the puncher (this fast, m/s,
# toward the puncher's torso) is two punches meeting, not a block.
CLASH_SPEED = .3


STRIKE_SENSOR_TARGETS = ('head_collision', 'torso_collision')
# Roped ring, scaled to the 1.32 m G1 (0.73 x a human ring): 4 m between the
# ropes, three ropes at 0.35 / 0.60 / 0.85 m (human: 0.46 / 0.81 / 1.17 m).
RING_HALF = 2.0
ROPE_HEIGHTS = (.35, .60, .85)
ROPE_RADIUS = .02
# Ropes give like stiff springs (50 ms time constant) rather than walls.
ROPE_SOLREF = (.05, 1.)
# Up again after a knockdown (as boxer.getup_eval counts it).
UP_HEIGHT, UP_GRAVITY = .72, .9
# Robot geoms that collide with the ropes.
ROPE_CONTACTS = (scene.HAND_GEOMS + scene.FOREARM_GEOMS + scene.UPPER_TARGET_GEOMS
                 + scene.BODY_TARGET_GEOMS + ('left_shin', 'right_shin', 'left_foot', 'right_foot'))


PUNCH_IMPULSE_ENV = 'BOXER_PUNCH_IMPULSE'
FIXED_CLOCK_ENV = 'BOXER_FIXED_CLOCK'
SLIP_WINDOW_ENV = 'BOXER_SLIP_WINDOW'


def slip_window(seconds=None):
    """Seconds after a clean punch within which an opponent's fall counts as a
    knockdown rather than a slip (0 disables the rule: every fall counts).
    Reads ``BOXER_SLIP_WINDOW`` when ``seconds`` is None so training workers
    and gate matches inherit it."""
    if seconds is not None:
        return float(seconds)
    env = os.environ.get(SLIP_WINDOW_ENV)
    return float(env) if env else 0.


def bout_clock(step, steps):
    """The bout clock policies observe: the share of the bout gone, or the
    value in ``BOXER_FIXED_CLOCK`` all bout. Policies trained on 20 s episodes
    learned late-episode habits from the clock; a fixed one removes them."""
    fixed = os.environ.get(FIXED_CLOCK_ENV)
    return float(fixed) if fixed else step / steps
class _Motion:
    """Velocities of the state before a substep, computed only for what is asked.

    ``mj_objectVelocity`` reads the body velocities, the object's position and
    frame, and the centres of mass. Copying those four arrays into a spare
    ``MjData`` keeps the pre-impact state after the solver has moved on, so a
    contact can ask for its own geoms instead of every substep computing all
    of them. Same function on the same numbers: the same bits.
    """

    def __init__(self, model):
        self.model, self.spare = model, mujoco.MjData(model)
        self.cache = {}

    def snapshot(self, data):
        spare = self.spare
        spare.cvel[:], spare.subtree_com[:] = data.cvel, data.subtree_com
        spare.geom_xpos[:], spare.site_xpos[:] = data.geom_xpos, data.site_xpos
        if self.cache:
            self.cache = {}

    def _velocity(self, kind, index):
        found = self.cache.get((kind, index))
        if found is None:
            found = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.spare, kind, index, found, 0)
            self.cache[kind, index] = found
        return found


class _GeomVelocity(_Motion):
    def __getitem__(self, geom):
        return self._velocity(mujoco.mjtObj.mjOBJ_GEOM, int(geom))[3:]


class _TorsoMotion:
    def __init__(self, motion, sites):
        self.motion, self.sites = motion, sites

    def __getitem__(self, corner):
        site = self.sites[corner]
        return (self.motion.spare.site_xpos[site],
                self.motion._velocity(mujoco.mjtObj.mjOBJ_SITE, site))


ARMS = slice(15, 29)          # both arms' actuators of one G1 (after legs and waist)


class Stamina:
    """Arm fatigue, the same rule for both corners.

    Each boxer has an energy store of ``capacity`` joules. Its arm actuators'
    mechanical power (|force x joint speed|, summed) drains it and it refills
    at ``recovery`` watts. Tired arms are weaker: their position gains scale
    from 1 (full) down to ``floor`` (empty), so punches slow down and the
    guard sags. ``capacity=None`` turns the rule off (arm work is still
    measured)."""

    def __init__(self, capacity=None, recovery=0., floor=.5):
        self.capacity, self.recovery, self.floor = capacity, recovery, floor
        self.reset()

    def reset(self):
        self.level = np.ones(2)
        self.work = np.zeros(2)

    def update(self, power, dt):
        power = np.asarray(power, float)
        self.work += power * dt
        if self.capacity is not None:
            self.level = np.clip(self.level + (self.recovery - power) * dt / self.capacity, 0., 1.)
        return self.strength()

    def strength(self):
        return self.floor + (1. - self.floor) * self.level


def add_ring(spec, robot_geoms):
    """Four corner posts and three ropes per side, colliding with each robot."""
    h = RING_HALF + ROPE_RADIUS
    corners = [(h, h), (-h, h), (-h, -h), (h, -h)]
    ropes = []
    for k, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1])):
        for level, z in enumerate(ROPE_HEIGHTS):
            rope = spec.worldbody.add_geom(
                name=f'rope_{k}_{level}', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[a[0], a[1], z, b[0], b[1], z], size=[ROPE_RADIUS, 0, 0],
                contype=0, conaffinity=0)
            rope.rgba = [.85, .85, .85, 1]
            ropes.append(rope.name)
    for k, (x, y) in enumerate(corners):
        post = spec.worldbody.add_geom(
            name=f'post_{k}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x * 1.02, y * 1.02, .5], size=[.04, .5, 0], contype=0, conaffinity=0)
        post.rgba = [.55, .55, .55, 1]
    for rope in ropes:
        for side in scene.SIDES:
            for name in ROPE_CONTACTS:
                if name in robot_geoms:
                    pair = spec.add_pair(geomname1=rope, geomname2=side + name, condim=3,
                                         friction=[.3, .3, .005, .0001, .0001])
                    pair.solref = list(ROPE_SOLREF)


def strike_sensor_name(side, hand, target):
    """Contact sensor: ``side``'s ``hand`` fist touching the opponent's ``target``."""
    return f'{side}{hand}_on_{target}'


def build_pair(foundation, separation=2.0, *, visual_fists=False, diagnostic_excluded_pairs=(),
               strike_sensors=False, ring=False, floor_body=False):
    """Both robots on a shared floor; ``ring`` adds the roped ring (``add_ring``).

    ``floor_body`` lets the pelvis, torso, head, arms and thighs rest on the
    floor (the ``getup`` stage's massless colliders), so a fallen robot can push
    itself up. Without it only the feet and shins touch the floor.
    """
    if not np.isfinite(separation) or separation < 1.8:
        raise ValueError("transfer spawns must be separated by at least 1.8 m")
    source = foundation.mj_model
    spec = mujoco.MjSpec()
    for name in ("timestep", "integrator", "iterations", "ls_iterations", "cone",
                 "disableflags", "solver", "impratio", "gravity"):
        setattr(spec.option, name, getattr(source.opt, name))
    spec.compiler.degree = False
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                    size=[0, 0, .01], contype=1, conaffinity=0)
    floor.rgba = [.2, .25, .3, 1]
    spec.worldbody.add_light(pos=[0, 0, 4])
    # Read measured target geometry from the existing scene; retain the learned
    # robot rather than replacing its foot shapes or joint dynamics with it.
    targets = scene.build_model(separation, visual=False)
    for index, side in enumerate(scene.SIDES):
        robot = mujoco.MjSpec.from_file(foundation.xml_path, assets=foundation._model_assets)
        if visual_fists:
            # Reuse the original closed-hand visual graft only in replay models.
            # The live learner keeps its exact compiled model and geom ordering.
            scene._graft_fists(robot, scene.FIST_COLORS[side])
        for sensor in list(robot.sensors):
            if sensor.type == mujoco.mjtSensor.mjSENS_CONTACT:
                robot.delete(sensor)
        floor_pairs = []
        for pair in list(robot.pairs):
            if "floor" in (pair.geomname1, pair.geomname2):
                floor_pairs.append((pair.geomname1, pair.geomname2, pair.condim,
                                    np.array(pair.friction), np.array(pair.solref),
                                    np.array(pair.solimp)))
                robot.delete(pair)
        robot.delete(robot.geom("floor"))
        for key in list(robot.keys):
            robot.delete(key)
        existing = {g.name for g in robot.geoms}
        if floor_body:
            from boxer.curriculum_env import FLOOR_BODY_GEOMS, FLOOR_LIMB_GEOMS
            kinds = dict(capsule=mujoco.mjtGeom.mjGEOM_CAPSULE, sphere=mujoco.mjtGeom.mjGEOM_SPHERE)
            for body, name, kind, radius, where in FLOOR_BODY_GEOMS:
                geom = robot.body(body).add_geom(name=name, type=kinds[kind], size=[radius, 0, 0],
                                                 contype=0, conaffinity=0, density=0, group=3)
                if kind == "capsule":
                    geom.fromto = where
                else:
                    geom.pos = where
            floor_pairs += [(name, "floor", 3, np.array([.6, .6, .005, .0001, .0001]), None, None)
                            for name in [g[1] for g in FLOOR_BODY_GEOMS] + list(FLOOR_LIMB_GEOMS)]
        # Head, torso and blocking surfaces are absent from feet-only contacts.
        # Copy massless collision surfaces only: body inertials remain explicit.
        for name in set(scene.UPPER_TARGET_GEOMS + scene.BODY_TARGET_GEOMS):
            if name in existing:
                continue
            reference = targets.geom(scene.RED + name)
            body_name = targets.body(reference.bodyid[0]).name[len(scene.RED):]
            geom = robot.body(body_name).add_geom(name=name, type=reference.type[0],
                size=reference.size.copy(), pos=reference.pos.copy(), quat=reference.quat.copy(),
                contype=0, conaffinity=0, mass=0, group=3)
            geom.rgba = [.7, .2, .2, .25] if index == 0 else [.2, .3, .8, .25]
        frame = spec.worldbody.add_frame(pos=[(-.5 if index == 0 else .5) * separation, 0, 0],
                                         quat=[1, 0, 0, 0] if index == 0 else [0, 0, 0, 1])
        robot_geoms = {g.name for g in robot.geoms}
        spec.attach(robot, prefix=side, frame=frame)
        for first, second, dim, friction, solref, solimp in floor_pairs:
            pair = spec.add_pair(geomname1="floor" if first == "floor" else side + first,
                                 geomname2="floor" if second == "floor" else side + second)
            pair.condim, pair.friction = dim, friction
            if solref is not None:
                pair.solref, pair.solimp = solref, solimp
    wanted = set()
    for side in scene.SIDES:
        other = scene.OPPONENT[side]
        for strikers, surfaces in scene.STRIKE_TARGETS:
            for fist in strikers:
                for target in surfaces:
                    wanted.add(tuple(sorted((side + fist, other + target))))
        for limb in ("left_foot", "right_foot", "left_shin", "right_shin",
                     "left_thigh", "right_thigh", "torso_collision", "pelvis_collision"):
            for target in ("left_foot", "right_foot", "left_shin", "right_shin",
                           "left_thigh", "right_thigh", "torso_collision", "pelvis_collision"):
                wanted.add(tuple(sorted((side + limb, other + target))))
    excluded={tuple(sorted(pair)) for pair in diagnostic_excluded_pairs}
    if not excluded <= wanted:
        raise ValueError('diagnostic exclusion must name existing cross-robot pairs')
    for first, second in sorted(wanted-excluded):
        spec.add_pair(geomname1=first, geomname2=second, condim=3, friction=[.6, .6, .005, .0001, .0001])
    if ring:
        add_ring(spec, robot_geoms)
    if strike_sensors:
        # Read-only "found" flags for batched training: fist-on-target and the
        # chest-to-chest clinch. They add no force and no contact pairs.
        def found(name, first, second):
            sensor = spec.add_sensor(name=name, type=mujoco.mjtSensor.mjSENS_CONTACT)
            sensor.objtype = sensor.reftype = mujoco.mjtObj.mjOBJ_GEOM
            sensor.objname, sensor.refname = first, second
            sensor.intprm[0] = 1      # data: found
            sensor.intprm[1] = 1      # reduce: mindist
            sensor.intprm[2] = 1      # num
        for side in scene.SIDES:
            other = scene.OPPONENT[side]
            for hand in scene.HAND_GEOMS:
                for target in STRIKE_SENSOR_TARGETS:
                    found(strike_sensor_name(side, hand, target), side + hand, other + target)
        found('clinch', scene.RED + 'torso_collision', scene.BLUE + 'torso_collision')
    model = spec.compile()
    if model.neq or np.any(model.body_gravcomp):
        raise ValueError("paired transfer forbids constraints and gravity compensation")
    # Contract checks fail before any action if composition changes learned DOFs.
    for side in scene.SIDES:
        ids = [model.actuator(side + source.actuator(i).name).id for i in range(source.nu)]
        np.testing.assert_allclose(model.actuator_gainprm[ids], source.actuator_gainprm)
        np.testing.assert_allclose(model.actuator_biasprm[ids], source.actuator_biasprm)
    return model


class PairedFoundation:
    """Both policies act on shared physics; the first fall ends the round."""

    dt = .02

    def __init__(self, foundation, separation=2.0, *, diagnostic_excluded_pairs=(), model=None,
                 ring=False, floor_body=False):
        """``model``: an already built ``build_pair`` model (e.g. loaded in a worker)."""
        self.foundation = foundation
        self.model = model if model is not None else build_pair(
            foundation, separation, diagnostic_excluded_pairs=diagnostic_excluded_pairs, ring=ring,
            floor_body=floor_body)
        # A loaded model (native fine-tuning workers) carries its own ring.
        self.ring = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'rope_0_0') >= 0
        self.floor_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                            scene.SIDES[0] + 'torso_floor') >= 0
        # False while the referee counts a fallen boxer: the bout goes on.
        self.stop_on_fall = True
        self.data = mujoco.MjData(self.model)
        self.pose = np.asarray(foundation._default_pose)
        self.init_height32 = np.float32(foundation._init_q[2])
        self.action_scale = float(foundation._config.action_scale)
        self.substeps = round(self.dt / self.model.opt.timestep)
        if not np.isclose(self.substeps * self.model.opt.timestep, self.dt):
            raise ValueError("physics/control interval mismatch")
        self.maps = []
        for side in scene.SIDES:
            actuators = np.array([self.model.actuator(side + foundation.mj_model.actuator(i).name).id
                                  for i in range(29)])
            joints = self.model.actuator_trnid[actuators, 0]
            root = next(j for j in range(self.model.njnt)
                        if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                        and self.model.joint(j).name.startswith(side))
            self.maps.append(dict(act=actuators, q=self.model.jnt_qposadr[joints],
                                  v=self.model.jnt_dofadr[joints], root=int(self.model.jnt_qposadr[root]),
                                  rootv=int(self.model.jnt_dofadr[root]), side=side))
        self.fists = np.array([[self.model.geom(side + hand).id for hand in scene.HAND_GEOMS]
                               for side in scene.SIDES])
        self.targets = [{self.model.geom(side + target).id
                         for target in ('head_collision', 'torso_collision')}
                        for side in scene.SIDES]
        self.scorecard = ImpactScorecard()
        # Power rule: a clean punch must carry this impulse (N s) within its
        # contact window. Set through the environment so training workers and
        # gate matches inherit it.
        power = os.environ.get(PUNCH_IMPULSE_ENV)
        if power:
            self.scorecard.minimum_impulse = float(power)
        # Punches stopped by the opponent's arms, under the clean-punch rules.
        self.blockcard = ImpactScorecard()
        self.clashcard = ImpactScorecard()
        self.guard_geoms = [{self.model.geom(side + name).id for name in GUARD_GEOMS} for side in scene.SIDES]
        # The foundation also ends a trial when a robot's foot touches its own
        # other foot or shin. Knockdown rules may count only real falls.
        self.self_trip_falls = True
        self.stamina = Stamina()
        self.arm_actuators = [m['act'][ARMS] for m in self.maps]
        self.arm_dofs = [self.model.actuator_trnid[a, 0] for a in self.arm_actuators]
        self.arm_dofs = [self.model.jnt_dofadr[j] for j in self.arm_dofs]
        self.arm_gain = [self.model.actuator_gainprm[a, 0].copy() for a in self.arm_actuators]
        self.arm_bias = [self.model.actuator_biasprm[a, :3].copy() for a in self.arm_actuators]
        runs = [(a, d) for a, d in zip(self.arm_actuators, self.arm_dofs)]
        self._arm_slices = None
        if all((np.diff(x) == 1).all() for run in runs for x in run):
            self._arm_slices = [tuple(slice(int(x[0]), int(x[-1]) + 1) for x in run) for run in runs]
        self._index_geoms()
        from boxer.defense import MissTracker
        self.misses = MissTracker(self)
        self.reset()

    def _index_geoms(self):
        """Integer lookups that replace per-substep name and set work in ``step``."""
        model = self.model
        self._tracked = sorted(set(self.fists.ravel()) | self.targets[0] | self.targets[1]
                               | self.guard_geoms[0] | self.guard_geoms[1])
        self._guard_of = {int(g): i for i in range(2) for g in self.guard_geoms[i]}
        self._torso_sites = [model.site(m['side'] + 'imu_in_torso').id for m in self.maps]
        self._aim_geoms = [(model.geom(side + 'head_collision').id, model.geom(side + 'torso_collision').id)
                           for side in scene.SIDES]
        self._warnings = [w for w in (getattr(mujoco.mjtWarning, name, None) for name in (
            'mjWARN_BADQPOS', 'mjWARN_BADQVEL', 'mjWARN_BADQACC',
            'mjWARN_CNSTRFULL', 'mjWARN_CONTACTFULL')) if w is not None]
        self._motion = _GeomVelocity(model)
        self._torso = _TorsoMotion(self._motion, self._torso_sites)
        # Arrays and addresses behind the named accessors, which cost more than the reads.
        sensor = lambda side, name: slice(int(model.sensor(side + name).adr[0]),
                                          int(model.sensor(side + name).adr[0] + model.sensor(side + name).dim[0]))
        self._sensors = [dict(linvel=sensor(m['side'], 'local_linvel_pelvis'), gyro=sensor(m['side'], 'gyro_pelvis'),
                              up=sensor(m['side'], 'upvector_torso')) for m in self.maps]
        self._pelvis_sites = [model.site(m['side'] + 'imu_in_pelvis').id for m in self.maps]
        self._warning_ids = [(int(w), w) for w in self._warnings]
        # owner[g] = (corner, hand) for fists; target_of[g] = corner whose target g is.
        self._fist_owner = {int(g): (i, hand) for i in range(2) for hand, g in enumerate(self.fists[i])}
        self._target_of = {int(g): i for i in range(2) for g in self.targets[i]}
        # Self-contacts that count as a fall (foot on foot or foot on the other shin).
        trips = ({'left_foot', 'right_foot'}, {'left_foot', 'right_shin'}, {'right_foot', 'left_shin'})
        self._trip = {}
        names = [model.geom(g).name for g in range(model.ngeom)]
        self._ropes = {g for g, n in enumerate(names) if n.startswith('rope_')}
        self._corner_of = {g: i for i, side in enumerate(scene.SIDES)
                           for g, n in enumerate(names) if n.startswith(side)}
        legs = ('foot', 'shin', 'thigh', 'thigh_collision', 'hip_collision')
        self._legs = {g for g in self._corner_of if names[g].endswith(legs)}
        # Everything but the fists and forearms: contact here is holding or leaning, not punching.
        self._clinch = {g for g in self._corner_of if not names[g].endswith(('hand_collision', 'wrist_collision'))}
        for i, side in enumerate(scene.SIDES):
            own = {n[len(side):]: g for g, n in enumerate(names) if n.startswith(side)}
            for pair in trips:
                a, b = sorted(pair)
                if a in own and b in own:
                    self._trip[frozenset((own[a], own[b]))] = i
        self._trip_of = {order: i for (a, b), i in ((tuple(k), i) for k, i in self._trip.items())
                         for order in ((a, b), (b, a))}

    def reset(self, seed=0, swap=False, randomized=True):
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)
        self.phase = np.tile([0., np.pi], (2, 1))
        self.frequency = rng.uniform(1.25, 1.5, (2, 1))
        self.last_action = np.zeros((2, 29))
        self.done = False
        self.scorecard.reset()
        self.blockcard.reset()
        self.clashcard.reset()
        if hasattr(self, 'misses'):
            self.misses.reset()
        if hasattr(self, 'stamina'):
            self.stamina.reset()
            self._set_arm_strength(self.stamina.strength())
        self.elapsed = 0.
        for index, mapping in enumerate(self.maps):
            q, rv, side = mapping['root'], mapping['rootv'], mapping['side']
            self.data.qpos[mapping['q']] = self.pose * (rng.uniform(.5, 1.5, 29) if randomized else 1.)
            self.data.qpos[q + 2] = float(self.foundation._init_q[2])
            if swap:
                self.data.qpos[q:q+2] *= -1
                self.data.qpos[q+3:q+7] = [0, 0, 0, 1] if index == 0 else [1, 0, 0, 0]
            if randomized:
                self.data.qpos[q:q+2] += rng.uniform(-.05, .05, 2)
                self.data.qvel[rv:rv+6] = rng.uniform(-.5, .5, 6)
            self.data.ctrl[mapping['act']] = self.data.qpos[mapping['q']]
        mujoco.mj_forward(self.model, self.data)
        return self.observation(np.zeros((2, 3)))

    def observation(self, commands):
        commands = np.asarray(commands)
        if commands.shape != (2, 3) or not np.isfinite(commands).all():
            raise ValueError("commands must be finite with shape (2, 3)")
        rows = []
        for i, mapping in enumerate(self.maps):
            gravity = self.data.site_xmat[self._pelvis_sites[i]].reshape(3, 3).T @ [0, 0, -1]
            sensors, values = self._sensors[i], self.data.sensordata
            rows.append(np.concatenate([
                values[sensors['linvel']], values[sensors['gyro']], gravity, commands[i],
                self.data.qpos[mapping['q']] - self.pose, self.data.qvel[mapping['v']],
                self.last_action[i], np.cos(self.phase[i]), np.sin(self.phase[i])]))
        return np.asarray(rows, dtype=np.float32)

    def approach_commands(self, stop_distance=.75):
        roots = [self.data.qpos[m['root']:m['root']+2] for m in self.maps]
        delta = roots[1] - roots[0]
        distance = np.linalg.norm(delta)
        speed = np.clip((distance - stop_distance) * .8, 0., .45)
        commands = []
        for i, mapping in enumerate(self.maps):
            rotation = self.data.site(mapping['side'] + 'imu_in_pelvis').xmat.reshape(3, 3)
            local = rotation[:2, :2].T @ (delta if i == 0 else -delta)
            commands.append([*(speed * local / max(distance, 1e-6)),
                             np.clip(np.arctan2(local[1], local[0]), -.5, .5)])
        return np.asarray(commands)

    def on_ropes(self):
        """Per corner: is any part of the robot touching a rope now?"""
        touching = np.zeros(2, bool)
        if self._ropes:
            for g1, g2 in self.data.contact.geom:
                g1, g2 = int(g1), int(g2)
                if g1 in self._ropes or g2 in self._ropes:
                    touching[self._corner_of.get(g2 if g1 in self._ropes else g1, 0)] = True
        return touching

    def legs_touching(self):
        """Are the two robots' legs (hips to feet) in contact with each other now?"""
        for g1, g2 in self.data.contact.geom:
            g1, g2 = int(g1), int(g2)
            if g1 in self._legs and g2 in self._legs and self._corner_of[g1] != self._corner_of[g2]:
                return True
        return False

    def bodies_touching(self):
        """Are the robots touching with anything but fists and forearms (a clinch)?"""
        for g1, g2 in self.data.contact.geom:
            g1, g2 = int(g1), int(g2)
            if g1 in self._clinch and g2 in self._clinch and self._corner_of[g1] != self._corner_of[g2]:
                return True
        return False

    def separate(self, distance=2.0):
        """The referee's neutral corners: move both boxers, as they stand, ``distance``
        apart about the ring centre along the line between them, each turned to face
        the other. Joint angles and body velocities are kept (rotated with the turn)."""
        roots = [self.data.qpos[m['root']:m['root'] + 2].copy() for m in self.maps]
        line = roots[1] - roots[0]
        line = line / np.linalg.norm(line) if np.linalg.norm(line) > 1e-6 else np.array([1., 0.])
        for i, m in enumerate(self.maps):
            q, rv = m['root'], m['rootv']
            toward = line if i == 0 else -line
            self.data.qpos[q:q + 2] = (-.5 if i == 0 else .5) * distance * line
            heading = self.data.site(m['side'] + 'imu_in_pelvis').xmat.reshape(3, 3)[:2, 0]
            turn = np.arctan2(toward[1], toward[0]) - np.arctan2(heading[1], heading[0])
            c, s = np.cos(turn / 2), np.sin(turn / 2)
            w, x, y, z = self.data.qpos[q + 3:q + 7]
            # Yaw about world z applied before the current orientation: (c, 0, 0, s) * q.
            self.data.qpos[q + 3:q + 7] = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
            rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            self.data.qvel[rv:rv + 2] = rot @ self.data.qvel[rv:rv + 2]   # world-frame velocity
        mujoco.mj_forward(self.model, self.data)

    def standing(self):
        """Per corner: pelvis at standing height and torso near upright (the get-up test)."""
        return np.array([self.data.qpos[m['root'] + 2] >= UP_HEIGHT
                         and self.data.sensor(m['side'] + 'upvector_torso').data[2] >= UP_GRAVITY
                         for m in self.maps])

    def fallen(self):
        qpos, qvel = self.data.qpos, self.data.qvel
        # A finite sum means every entry is finite; only a bad one needs the full test.
        finite = (isfinite(qpos.sum()) and isfinite(qvel.sum())
                  or np.isfinite(qpos).all() and np.isfinite(qvel).all())
        flags = []
        for m, sensors in zip(self.maps, self._sensors):
            flags.append(not finite or qpos[m['root'] + 2] < .55
                         or self.data.sensordata[sensors['up']][2] < .6)
        # Keep the foundation's self-foot/leg contact termination rule.
        if not self.self_trip_falls:
            return np.array(flags)
        for pair in self.data.contact.geom.tolist():
            corner = self._trip_of.get(tuple(pair))
            if corner is not None:
                flags[corner] = True
        return np.array(flags)

    def step(self, actions):
        if self.done:
            raise RuntimeError("first-fall termination requires an explicit reset")
        actions = np.asarray(actions)
        if actions.shape != (2, 29) or not np.isfinite(actions).all():
            raise ValueError("actions must be finite with shape (2, 29)")
        impulses = np.zeros(2)
        scored = np.zeros(2)
        blocked = np.zeros(2)
        clashed = np.zeros(2)
        touched = np.zeros((2, 2), bool)
        self.data.xfrc_applied[:] = 0
        self.data.qfrc_applied[:] = 0
        for i, m in enumerate(self.maps):
            self.data.ctrl[m['act']] = self.pose + self.action_scale * actions[i]
        for _ in range(self.substeps):
            # Cache velocities before the constraint solver changes them on
            # impact. A motionless fist cannot score when an opponent falls in.
            self._motion.snapshot(self.data)
            velocities, positions, torso_motion = self._motion, self._motion.spare.geom_xpos, self._torso
            punch_trace = getattr(self, 'diagnostic_punch_trace', None)
            if punch_trace is not None:
                # The trace keeps what it is given: hand it plain copies.
                punch_trace.before_substep(self, positions.copy(), {g: velocities[g].copy() for g in self._tracked},
                                           [(torso_motion[i][0].copy(), torso_motion[i][1].copy()) for i in range(2)])
            self._physics_step()
            self._tire_arms()
            warned = self.data.warning.number
            for index, warning in self._warning_ids:
                if warned[index]:
                    # Native MuJoCo can reset an invalid state internally.
                    # Such a reset must never become apparent trial survival.
                    raise FloatingPointError(f'Invalid paired physics: {warning.name}')
            contact_times = getattr(self, 'diagnostic_contact_times', None)
            contacts = self.data.contact.geom.tolist()
            owners = self._fist_owner
            if (contact_times is None and punch_trace is None
                    and not any(g1 in owners or g2 in owners for g1, g2 in contacts)):
                # No fist touches anything: nothing to score, only the hands' release clocks run.
                for card in (self.scorecard, self.blockcard, self.clashcard):
                    card.idle(self.model.opt.timestep)
                if self.fallen().any() and self.stop_on_fall:
                    self.done = True
                    break
                continue
            present = np.zeros((2, 2), bool)
            per_hand = np.zeros((2, 2))
            closing = np.zeros((2, 2))
            advancing = np.zeros((2, 2))
            guard = [np.zeros((2, 2), bool), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))]
            clash = [np.zeros((2, 2), bool), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))]
            for k, (g1, g2) in enumerate(contacts):
                # Optional passive diagnostic: first positive normal force at
                # native substep resolution; no physics/scoring modification.
                if contact_times is not None:
                    pair_key = tuple(sorted({g1, g2}))
                    if pair_key not in contact_times:
                        diagnostic_force = np.zeros(6)
                        mujoco.mj_contactForce(self.model, self.data, k, diagnostic_force)
                        if diagnostic_force[0] > 0:
                            contact_times[pair_key] = float(self.data.time)
                if g1 not in self._fist_owner and g2 not in self._fist_owner:
                    continue
                # A legal hit: one geom a fist, the other a target of the
                # fist owner's opponent (corner 0 before corner 1, as before).
                hits = sorted(self._fist_owner[f] + (t,) for f, t in ((g1, g2), (g2, g1))
                              if f in self._fist_owner and self._target_of.get(t) == 1 - self._fist_owner[f][0])
                # A punch on the guard: a fist on the opponent's arms or gloves.
                stops = sorted(self._fist_owner[f] + (t,) for f, t in ((g1, g2), (g2, g1))
                               if f in self._fist_owner and self._guard_of.get(t) == 1 - self._fist_owner[f][0])
                for found, (i, hand, target) in [(0, h) for h in hits] + [(1, h) for h in stops]:
                    into = (present, per_hand, closing, advancing) if found == 0 else guard
                    if found == 1 and self.glove_punching(i, target, positions, velocities, torso_motion):
                        into = clash
                    fist = self.fists[i][hand]
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, k, force)
                    into[1][i, hand] += max(0., force[0]) * self.model.opt.timestep
                    into[0][i, hand] = True
                    direction = positions[target] - positions[fist]
                    direction /= max(np.linalg.norm(direction), 1e-8)
                    into[2][i, hand] = max(into[2][i, hand],
                        float((velocities[fist] - velocities[target]) @ direction))
                    origin, velocity = torso_motion[i]
                    torso_at_fist = velocity[3:] + np.cross(velocity[:3], positions[fist] - origin)
                    into[3][i, hand] = max(into[3][i, hand],
                        float((velocities[fist] - torso_at_fist) @ direction))
            impulses += per_hand.sum(axis=1)
            fallen = self.fallen()
            scored += self.scorecard.update(present, per_hand, closing, advancing,
                self.data.time, self.model.opt.timestep, both_up=not fallen.any())
            touched |= present | guard[0] | clash[0]
            blocked += self.blockcard.update(*guard, self.data.time, self.model.opt.timestep,
                                             both_up=not fallen.any())
            clashed += self.clashcard.update(*clash, self.data.time, self.model.opt.timestep,
                                             both_up=not fallen.any())
            if punch_trace is not None:
                punch_trace.after_substep(self, present, per_hand, closing, advancing)
            if fallen.any() and self.stop_on_fall:
                self.done = True
                break
        self.last_action = actions.copy()
        self.phase = (self.phase + 2 * np.pi * self.dt * self.frequency + np.pi) % (2*np.pi) - np.pi
        self.elapsed = float(self.data.time)
        missed, evaded = self.misses.update(self.model, self.data, touched)
        return dict(done=self.done, fallen=self.fallen(), legal_contact_impulse=impulses, stamina=self.stamina.level.copy(),
                    scored=scored, blocked=blocked, clashed=clashed, missed=missed, evaded=evaded)

    def glove_punching(self, attacker, glove, positions, velocities, torso_motion):
        """Is ``glove`` (a geom of ``attacker``'s opponent) one of its fists,
        moving toward ``attacker``'s torso at ``CLASH_SPEED`` or faster?"""
        defender = 1 - attacker
        if int(glove) not in {int(g) for g in self.fists[defender]}:
            return False
        toward = torso_motion[attacker][0] - positions[glove]
        toward[2] = 0.
        toward /= max(np.linalg.norm(toward), 1e-8)
        defender_torso = torso_motion[defender][1][3:]
        return float((velocities[glove] - defender_torso) @ toward) >= CLASH_SPEED

    def _tire_arms(self):
        if self.stamina.capacity is None and self._arm_slices is not None:
            force, qvel = self.data.actuator_force, self.data.qvel
            dt = self.model.opt.timestep
            for i, (a, d) in enumerate(self._arm_slices):
                self.stamina.work[i] += float(np.abs(force[a] * qvel[d]).sum()) * dt
            return
        power = [float(np.abs(self.data.actuator_force[a] * self.data.qvel[d]).sum())
                 for a, d in zip(self.arm_actuators, self.arm_dofs)]
        strength = self.stamina.update(power, self.model.opt.timestep)
        if self.stamina.capacity is not None:
            self._set_arm_strength(strength)

    def _set_arm_strength(self, strength):
        for actuators, gain, bias, s in zip(self.arm_actuators, self.arm_gain, self.arm_bias, strength):
            self.model.actuator_gainprm[actuators, 0] = gain * s
            self.model.actuator_biasprm[actuators, :3] = bias * s

    def _physics_step(self):
        """Native production dynamics; experimental backends override this hook."""
        mujoco.mj_step(self.model, self.data)
