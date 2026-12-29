import numpy as np

from boxer.native_finetune import REWARD, NativeBout
from boxer.paired_foundation import SLIP_WINDOW_ENV, slip_window
from boxer.spar_match import bout


class _FakePose:
    def __init__(self):
        self.q = np.zeros(14)


class _FakeData:
    def __init__(self):
        self.qpos = np.zeros(80)
        self.qpos[0], self.qpos[40] = -0.5, 0.5
        self.qvel = np.zeros(80)

    def site(self, name):
        return type("Site", (), {"xmat": np.eye(3).ravel()})()

    def sensor(self, name):
        return type("Sensor", (), {"data": np.array([0.0, 0.0, 1.0])})()


class _FakePair:
    def __init__(self, script):
        """``script`` maps step index -> (scored, fallen)."""
        self.script = script
        self.dt = 0.02
        self.action_scale = 1.0
        self.pose = np.zeros(29)
        self.floor_body = False
        self.self_trip_falls = True
        self.stop_on_fall = True
        self.done = False
        self.data = _FakeData()
        self.init_height32 = np.float32(0.0)
        self.maps = [
            {"root": 0, "rootv": 0, "side": "r_"},
            {"root": 40, "rootv": 40, "side": "b_"},
        ]
        self.t = 0

    def reset(self, seed=0):
        self.done = False

    def observation(self, commands):
        return np.zeros((2, 100), dtype=np.float32)

    def on_ropes(self):
        return np.zeros(2, bool)

    def bodies_touching(self):
        return False

    def legs_touching(self):
        return False

    def step(self, action):
        scored, fallen = self.script.get(self.t, ((0.0, 0.0), (False, False)))
        self.t += 1
        fallen = np.asarray(fallen, bool)
        self.done = bool(fallen.any())
        return dict(scored=np.asarray(scored, float), fallen=fallen, done=self.done)


def _zero_motor(obs, key):
    return np.zeros((2, 29), dtype=np.float32), {}


def test_slip_window_helper_reads_env(monkeypatch):
    monkeypatch.delenv(SLIP_WINDOW_ENV, raising=False)
    assert slip_window() == 0.0
    assert slip_window(2.0) == 2.0
    monkeypatch.setenv(SLIP_WINDOW_ENV, "1.5")
    assert slip_window() == 1.5
    assert slip_window(0.0) == 0.0


def test_bout_slip_rule_distinguishes_slip_from_knockdown(monkeypatch):
    monkeypatch.delenv(SLIP_WINDOW_ENV, raising=False)
    # Step 10 (0.22 s): red lands clean punch. Step 20 (0.42 s): blue falls -> knockdown.
    # Step 200 (4.02 s): blue falls with no recent punch -> slip (not counted, not a knockdown).
    script = {
        10: ((1.0, 0.0), (False, False)),
        20: ((0.0, 0.0), (False, True)),
        200: ((0.0, 0.0), (False, True)),
    }
    res, _, _ = bout(_FakePair(script), _zero_motor, seed=0, seconds=5.0, knockdowns=3, slip_seconds=2.0)
    assert res["knockdowns_suffered"] == [0, 1]
    assert res["slips_suffered"] == [0, 1]
    assert res["restarts"][0]["slip"] == [False, False]
    assert res["restarts"][1]["slip"] == [False, True]
    assert res["cards"] == [11.0, 0.0]

    # Without the slip rule both falls count as knockdowns.
    res_orig, _, _ = bout(_FakePair(script), _zero_motor, seed=0, seconds=5.0, knockdowns=3)
    assert res_orig["knockdowns_suffered"] == [0, 2]
    assert "slips_suffered" not in res_orig
    assert res_orig["cards"] == [21.0, 0.0]


def test_native_bout_slip_window_gates_opponent_fell_reward():
    pair = _FakePair({})
    # Minimal arm stub matching PunchArm interface used by NativeBout.
    class _Arm:
        def __init__(self, *args):
            self.ready = True
            self.launched = False
            self.move = 0

        def actions(self, high=False):
            return np.zeros(14)

    bout_env = NativeBout.__new__(NativeBout)
    bout_env.pair = pair
    bout_env.motor = _zero_motor
    bout_env.rng = np.random.default_rng(0)
    bout_env.arm_skill = None
    bout_env.leg_contact_penalty = 0.0
    bout_env.striker = False
    bout_env.arm_motion_cost = 0.0
    bout_env.whole_body = False
    bout_env.tilt_cost = 0.0
    bout_env.stack_fall_penalty = 30.0
    bout_env.fall_penalty = 30.0
    bout_env.reward = dict(REWARD)
    bout_env.hit_cooldown = 0.0
    bout_env.guard_reward = 0.0
    bout_env.defense_hold = 0.0
    bout_env.variety_reward = 0.0
    bout_env.combo_reward = 0.0
    bout_env.combo_window = 2.0
    bout_env.idle_penalty = 0.0
    bout_env.idle_seconds = 2.0
    bout_env.idle_range = 1.2
    bout_env.slip_window = 2.0
    bout_env.learner = 0
    bout_env.opponent = type("Opp", (), {
        "decide": lambda self, d, l, a: (np.zeros(3), None),
        "high": False,
    })()
    bout_env.arms = [_Arm(), _Arm()]
    bout_env.t = 0
    bout_env.episode_steps = 500
    bout_env.last_attack = 0.0
    bout_env.last_hit_time = -np.inf
    bout_env.last_move = None
    bout_env.last_landed = (None, -np.inf)
    bout_env.last_rewarded_hit = -np.inf
    bout_env.pending_defense = []

    # Opponent falls with no prior clean hit -> slip: no opponent_fell reward.
    pair.script = {0: ((0.0, 0.0), (False, True))}
    r_slip, term, _, _ = bout_env.step(np.zeros(7))
    assert term
    assert r_slip < REWARD["opponent_fell"] - 1.0

    # Clean hit at step 0, opponent falls at step 50 (1.0 s later) -> knockdown: pays opponent_fell.
    bout_env.t = 0
    bout_env.last_hit_time = -np.inf
    pair.t = 0
    pair.script = {0: ((1.0, 0.0), (False, False)), 50: ((0.0, 0.0), (False, True))}
    bout_env.step(np.zeros(7))
    bout_env.t = 50
    pair.t = 50
    r_kd, term2, _, _ = bout_env.step(np.zeros(7))
    assert term2
    assert r_kd >= REWARD["opponent_fell"] - 1.0
