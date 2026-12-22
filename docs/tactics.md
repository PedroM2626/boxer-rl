# Learned boxing tactics (self-play PPO)

Date: 2026-10-30. Builds on the [sparring motor](spar-motor.md).

## Architecture

Each boxer is three layers. Only the top one is trained here.

| Layer | What it does | Source |
| --- | --- | --- |
| Tactics (PPO, 50 Hz) | 5 numbers: left punch, right punch, aim (body ↔ head), advance/retreat, circle left/right | `boxer/tactics_env.py`, `boxer/tactics_train.py` |
| Punch primitives | Launch latches hand, aim, ±0.06 rad jitter and 0.9–1.15× speed; 0.18 s extension, 0.26 s retraction | `punch_arms` / `spar_match.PunchArm` |
| Sparring motor (frozen) | Legs and waist follow footwork commands and keep balance while punching or hit | `checkpoints/spar` |

`decode` (shared by the batched env and native play) turns tactics into a
motor command. Advance is up to 0.4 m/s forward or 0.3 m/s back, lateral up to
0.2 m/s, and turning toward the opponent is automatic. A punch request is a
positive left/right output while the arm is free.

Tactics observation (26 floats, `observe`): opponent position and distance in
the pelvis frame, distance minus reach, which way the opponent faces, both
velocities, both uprightness and height, both punch states (phase, active,
hand, aim: the opponent's punch is visible as it starts), round clock and
bearing.

## Batched training environment

`TacticsEnv` puts both robots in one MJX/Warp world: 72 qpos, 158 contact pairs.
The physics matches native `PairedFoundation` (same model builder, 4 ms
substeps, same motor observation). `build_pair(strike_sensors=True)` adds
read-only contact sensors for fist-on-head, fist-on-torso and chest-to-chest.

* **Clean hit, training proxy:** the first fist-on-target touch of a punch,
  during extension, with the fist closing on the target at ≥ 0.5 m/s. Head
  1.0, torso 0.6. All reported results use the native impact scorecard
  instead.
* **Reward (red learner):** 2 × own hits − 1.5 × hits taken, −10 for falling,
  +5 for the opponent falling, +0.3/s near punching range (0.62 m), −1/s in a
  clinch, −0.02 per punch thrown.
* **Episode:** 20 s or the first fall. Spawns are 0.9–1.7 m apart with random
  global yaw and facing noise, so corner colour carries no advantage.
* **Throughput:** 11.6k world-steps/s scripted-only. PPO with 512 worlds runs
  at about 25k learner steps/s on the RTX 3060 (`training/sps`), roughly
  100× native MuJoCo play.

Generation 0 trains against the scripted `RingBrain` (JAX twin
`TacticsEnv._scripted`). Generation *g* trains against a frozen copy of
generation *g − 1* in 70 % of bouts and the scripted brain in 30 %. Each
generation warm-starts from the previous weights, with fresh Adam:

```bash
bash tools/run_spar.sh boxer.tactics_train --output runs/tactics \
  --generations 3 --steps-per-generation 20000000 --worlds 512
```

## Native evaluation

Every result below is native MuJoCo (`boxer.spar_match`): free roots, no
support, native impact scorecard, 20 s or first knockdown. Each pairing plays
seeds 0–7 twice with corners exchanged (`--swap`), 16 bouts.

```bash
bash tools/run_spar.sh boxer.spar_match --red-tactics checkpoints/tactics \
  --seeds 0 1 2 3 4 5 6 7 --swap --output runs/tactics/eval/final_vs_scripted.json
```

Both corners balance with `--checkpoint` (the leg motor). `--blue-checkpoint`
gives blue its own motor, which follows blue's tactics when corners swap, so
two whole stacks can meet ([phantom stack](spar-motor.md#phantom-shins-and-real-falls-2026-11-01)).
`native_finetune --motor` trains on, and gates with, another motor.
`native_finetune --leg-contact-penalty P` charges `P` per second of leg
contact between the robots (default 0; [result](spar-motor.md#phantom-shins-and-real-falls-2026-11-01)).

## Results (native MuJoCo, 16 bouts per row)

"First" is the policy named first; wins, losses and draws count across both
corner assignments. Clean punches use the native scorecard.

| First | Second | W–L–D | Clean punches / bout (first : second) | Full 20 s | Falls |
| --- | --- | --- | --- | --- | --- |
| scripted | scripted (8 bouts, [spar motor](spar-motor.md)) | – | 18.6 total | 8/8 | 0 |
| gen‑0 | scripted | **16–0–0** | **20.1 : 5.7** | 16/16 | 0 |
| gen‑1 | scripted | 16–0–0 | 19.1 : 5.8 | 16/16 | 0 |
| gen‑2 | scripted | 15–1–0 | 17.6 : 4.8 | 15/16 | gen‑2 once |
| gen‑3 | scripted | 15–1–0 | 16.8 : 5.0 | 15/16 | gen‑3 once |
| gen‑0 | gen‑0 (mirror) | – | 37.6 total | 16/16 | 0 |
| gen‑1 | gen‑0 | 3–13–0 | 9.4 : 16.2 | 14/16 | one each |
| gen‑2 | gen‑0 | 4–10–2 | 11.8 : 15.8 | 14/16 | one each |
| gen‑3 | gen‑0 | **8–8–0** | 14.2 : 14.0 | 15/16 | gen‑0 once |
| v2 gen‑0 | gen‑0 | 4–12–0 | 10.9 : 17.1 | 15/16 | gen‑0 once |
| v2 gen‑1 | gen‑0 | 3–12–1 | 10.8 : 14.3 | 16/16 | 0 |
| v2 gen‑2 | gen‑0 | 4–12–0 | 10.8 : 14.4 | 15/16 | 1 |
| gen‑3 | gen‑0, **fresh seeds 8–23** (32 bouts) | 10–22–0 | 12.8 : 14.8 | 28/32 | 4 |

What this shows:

* **Learned tactics clearly beat scripted tactics.** Every generation wins
  15–16 of 16 against `RingBrain` and lands 3–4× as many clean punches.
  Learned-vs-learned bouts are twice as busy as scripted ones (37.6 vs 18.6
  clean punches per 20 s) and still go the distance.
* **Self-play progress does not transfer one-to-one from batched to native
  physics.** Gen‑1 trained only against gen‑0. In batched physics it beats
  gen‑0 82–41 over 128 bouts (`tools/batched_league.py`), yet natively it
  loses 3–13. It matches gen‑0 against the scripted brain natively, so it is
  not weaker overall: it exploits a gen‑0 behaviour that exists only in MJX/Warp
  contact dynamics. Codex's earlier backend comparison
  ([GPU recovery](gpu-training-recovery.md)) measured the same kind of
  contact disagreement.
* **Opponent pool and native-style starts close the gap gradually:** gen‑1
  3–13 → gen‑2 4–10–2 → gen‑3 8–8 against gen‑0.
* **Matching the native scoring rules in training (v2) did not help:** 4–12,
  3–12–1 and 4–12 over three generations.
  The remaining gap is more likely the physics backend than the reward.

## Domain randomization (v3)

`TacticsEnv.randomizer` draws a separate physics model for each world. Floor
friction U(0.4, 1.0), robot-robot friction U(0.3, 0.9), contact time constants
×U(0.7, 1.5), joint friction ×U(0.5, 2), armature ×U(1, 1.05), link masses
×U(0.9, 1.1), torso ±1 kg and actuator stiffness ×U(0.9, 1.1). It plugs into
`ppo.train` through Playground's randomization wrapper (`--randomize 1.0`).
Scripted bouts under full randomization still run at 10.5k world-steps/s.
The frozen motor falls in 23/256 of them, against 4/256 nominal.

v3 started from the champion, kept punch-style scoring and half native-style
starts, and used a pool of the champion plus v1 gen 1–3. It ran 3 generations
× 20M steps. Each row is native, 48 bouts against the champion: seeds 0–7 plus
fresh seeds 8–23, corners swapped.

| Policy | vs champion, seeds 0–7 | fresh 8–23 | Total W–L–D | Clean punches / bout | vs scripted |
| --- | --- | --- | --- | --- | --- |
| v1 gen‑3 (no randomization) | 8–8–0 | 10–22–0 | 18–30–0 | 13.2 : 14.5 | 15–1 |
| **v3 gen‑0** | 10–5–1 | 11–18–3 | **21–23–4** | 15.1 : 16.1 | – |
| v3 gen‑1 | 6–8–2 | 6–24–2 | 12–32–4 | 10.3 : 14.1 | – |
| v3 gen‑2 | 4–10–2 | 5–23–4 | 9–33–6 | 10.1 : 13.6 | 15–1 |

* **Randomization helps the first step.** v3 gen‑0 is the first self-play
  policy to reach rough parity with the champion natively. On fresh seeds it
  goes 11–18 where unrandomized gen‑3 went 10–22. A 16-bout result alone is
  not enough: on seeds 0–7 it looked like a 10–5 win.
* **Continued self-play drifts.** Later generations stay strong against the
  scripted brain (15–1) but lose more to the champion, and both sides land
  fewer punches (about 22 per bout, against 32). In batched physics v3 gen‑2
  still beats the champion 137–103 over 256 deterministic bouts, while falling
  in 56 of them. Native physics punishes those risky positions, so the policy
  learns batched-specific risk-taking.
* **The champion is unchanged.** Promising next steps:
  1. Select or gate every checkpoint by native evaluation (48 bouts, about
     12 CPU minutes), instead of trusting the last generation.
  2. Penalize falls harder and reward staying up, because risk-taking is
     what fails to transfer.
  3. Retrain the `spar` motor under the same randomization, so balance is
     robust before tactics exploit it.

## Native gate and fall penalty (v4)

`boxer/tactics_gate.py` stops trusting a generation's last checkpoint. After
each generation, its last 4 checkpoints play the champion natively (seeds 0–7,
corners swapped). The best continues training and joins the pool, and it is
confirmed on fresh seeds 8–23 for a 48-bout record (`--native-gate 4`). v4
started from v3 gen‑0, with randomization, a fall penalty of 30 instead of 10,
and a pool of the champion, v3 gen‑0 and v1 gen‑3.

| v4 gen‑0 checkpoint | vs champion, seeds 0–7 | Clean punches / bout |
| --- | --- | --- |
| 5M | 6–8–2 | 13.8 : 16.4 |
| 10M | 4–11–1 | 11.1 : 16.7 |
| 15M | 5–10–1 | 12.5 : 16.1 |
| 20M | 3–13–0 | 14.5 : 19.0 |
| **gate pick 5M, 48 bouts** | **16–30–2** | 15.4 : 18.4, 2 falls |

* **The fall penalty works.** Only 2 knockdowns in 48 bouts.
* **The gate shows the drift directly.** Native strength against the champion
  falls the longer the policy trains in batched self-play: starting point
  21–23–4, then 6–8 at 5M and 3–13 at 20M. Randomization, pools, native-style
  starts, native scoring and fall penalties do not change that direction.
  v4 was stopped after generation 0 because more generations would only
  repeat it.

**Conclusion.** The batched MJX/Warp environment is good for learning
tactics against a fixed scripted opponent (champion: 16–0). Refining against
learned opponents optimizes contact details that native MuJoCo does not
share. The next step that addresses this directly is **native-physics
fine-tuning**: PPO on rollouts from parallel CPU `PairedFoundation`
processes. Native play runs at about 100 control steps/s per process, so 16
cores give roughly 1.5k steps/s, about 5M steps in an hour. An alternative is
to run tactics training on `mujoco_warp` directly, the backend Codex
validated against native for this model.

## Native-physics fine-tuning: the new champion

`boxer/native_finetune.py` trains on the physics used for evaluation. Eight
spawn workers each run `PairedFoundation` bouts with the frozen spar motor, the
native impact scorecard and the same `observe`/`decode`/`PunchArm` code as
evaluation. Each bout draws the learner's corner at random, and its opponent
from the scripted brain (30 %) or the batched champion or v3 gen‑0 (sampled
or deterministic). A central PPO learner (clip 0.2, 4 epochs, learning rate
1e‑4, entropy 1e‑3) updates the policy and value nets. The normalizer stays
frozen at the starting checkpoint, so behaviour log-probabilities are exact.
An exploration floor (scale ≥ 0.15) re-opens the nearly deterministic
starting policy. Reward matches `TacticsEnv` with native scorecard events and
a fall penalty of 30.

Engineering notes. Building the Playground environment costs over 1 GB per
process, so the learner builds the pair model once in a throwaway process and
saves it (`pair.mjb`). Workers load it through `FoundationStub` (0.6 GB each)
and start one at a time: 8 starting together peak at 1.0–1.7 GB each and
were OOM-killed in WSL's 7.8 GB. CUDA is hidden from workers. Throughput is
about 630 native steps/s with 8 workers.

From the batched champion, 2M native steps (53 minutes), then the native
gate:

| Checkpoint | vs batched champion, seeds 0–7 | Clean punches / bout |
| --- | --- | --- |
| 0.5M | 8–7–1 | 17.8 : 17.6 |
| 1.0M | 13–3–0 | 22.4 : 15.9 |
| 1.5M | 13–2–1 | 23.0 : 16.5 |
| **2.0M** | **15–0–1** | 21.9 : 14.8 |
| **2.0M, 48 bouts with fresh seeds 8–23** | **42–2–4** | **21.9 : 15.0**, 3 falls |
| 2.0M vs scripted (16 bouts) | 15–1–0 | 21.6 : 5.3, 2 falls |

During training, hits per 1000 steps rose from 18.9 to about 24 while hits
taken stayed near 14, and falls rose a little. **Unlike every batched
continuation, native strength improves monotonically.** This confirms that the
earlier drift came from the physics mismatch, not from self-play itself.

PPO and reward flags of `native_finetune` that the reports do not explain
elsewhere (`--help` lists all of them):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--unroll` | 256 | steps per worker per PPO iteration |
| `--minibatches` | 4 | minibatches per epoch |
| `--entropy-cost` | 1e-3 | entropy bonus |
| `--lam` | 0.95 | GAE λ |
| `--hit-reward` | the `REWARD` table's `hit` | reward per clean punch landed |
| `--mirror-bank-fraction` | 0.15 | with `--mirror-bank`: share of bouts starting from a banked state |
| `--mirror-opponent` | `checkpoints/whole-body` | with `--mirror-bank`: the opponent in those bouts |

### Second native round: plateau

A further 3M native steps started from the new champion, with the champion,
the batched champion and v3 gen‑0 as opponents (`runs/tactics-native2`), all
gated against the new champion:

| Checkpoint | vs champion, seeds 0–7 | Clean punches / bout |
| --- | --- | --- |
| 0.75M | 5–8–3 | 21.1 : 22.6 |
| 1.5M | 8–7–1 | 21.8 : 22.5 |
| 2.25M | 7–9–0 | 24.1 : 25.4 |
| 3.0M | 7–6–3 | 21.1 : 22.1 |
| gate pick 1.5M, 48 bouts | 18–28–2 | 22.2 : 23.2; candidate fell 9×, champion 5× |

Training against a pool that contains the champion itself reaches parity
rather than dominance, and play becomes riskier, with more knockdowns. The
champion is unchanged. With only straight punches and footwork, the
tactics look close to saturated. Further gains should come from a richer
move set (hooks, uppercuts, guard and blocks in the `spar` generator and
`PunchArm`) and from making falls costlier in native training.

## Long rounds (120 s, 2026-10-31)

Bouts so far lasted 20 s. To test robustness the current champion and the
level-hook champion fought 16 native bouts of 120 s (8 seeds, corners
swapped; `boxer.spar_match --seconds 120`). `spar_match` now also reports
how long each boxer faces more than 45 deg away from its opponent
(`turned_away_seconds`).

The motor and tactics mostly hold up: 13 of 16 bouts went the distance and
scoring continued to the final second. One bout broke down. After about
55 s both boxers drifted until they faced 90–170 deg away from each other.
They stopped scoring for 33 s, collided and one fell. The cause is in
`decode`, not the policy. Turning is automatic (yaw rate = bearing error,
clipped to 0.5 rad/s), but the policy's sideways circling turns the bearing
faster than the motor yaws. Even in normal play both boxers sit 15–25 deg
off-axis.

Two fixes were tried, applied to both corners:

| Variant | Went the distance | Knockdowns | Turned away (s per boxer) | Clean punches per bout | Longest scoreless gap |
| --- | --- | --- | --- | --- | --- |
| baseline | 13/16 | 3 | 1.74 | 216.7 | 33 s |
| yaw gain ×2, circling fades out at 25–45 deg | 6/16 | **10** | 0.06 | 123.2 | 17 s |
| **circling fades out at 35–55 deg, yaw gain unchanged** | **15/16** | **1** | 0.37 | **223.8** | 21 s |

Turning harder fixes the facing but destabilizes the motor: knockdowns
tripled, starting as early as 19 s. Fading out sideways circling only when
the opponent is well off-axis keeps normal play unchanged and prevents the
drift. That variant is now `decode`, shared by batched training and native
bouts. The champion keeps a 13–3 edge over the level-hook champion either
way. The fix reduces the drift but does not remove it: in the 180 s bouts
below, one boxer of 16 bouts still spent 23 s turned away.

## Knockdown rules (2026-10-31)

Until now the first fall ended a bout. `boxer.spar_match --knockdowns N`
(the `knockdowns` argument of `bout`) adds a referee:

* A knockdown is counted against the boxer who fell (both, if both fall).
  Since 2026-11-01 only real falls count (pelvis below 0.55 m or torso
  tilted), not the foundation's self-trip rule (a foot touching the robot's
  own other foot or shin); see [spar motor](spar-motor.md#phantom-shins-and-real-falls-2026-11-01).
  The results in this section predate that change.
* The G1s could not get up by themselves then (a [get-up policy](getup.md)
  exists since 2026-11-12, `--getup`), so the referee restarts the bout:
  both robots are reset standing at fresh, randomized starting positions
  2 m apart. Punches in flight are cancelled. Scores and the bout clock
  carry on; the reset takes no bout time.
* The N-th knockdown of one boxer stops the bout (TKO).
* Otherwise the bout is decided on the cards: clean punches, plus
  `KNOCKDOWN_POINTS` (10) for every knockdown scored against the opponent.

`--knockdowns 1` (the default) is the original rule, so gates and earlier
results are unchanged. Results report `knockdowns_suffered`, the `restarts`
(time and who fell), the `cards`, and the totals `stoppages` and
`total_knockdowns`.

Test: current champion vs level-hook champion, 16 native bouts of 180 s
(3 minutes, a professional round), corners swapped, TKO at 3 knockdowns:

| | Result |
| --- | --- |
| Bouts | 16 of 180 s; all went the distance, no TKO |
| Knockdowns | 10 in total, 5 per side; 7 bouts had at least one restart |
| Champion vs level-hook champion | **15–1** on the cards, 178.6 : 160.8 clean punches per bout |
| Clean punches per bout (both boxers) | 339 |
| Turned away (> 45 deg off) | 15 of 16 bouts under 2.1 s per boxer; one boxer 23 s |
| Longest stretch without a score | 4–10 s in 15 bouts, 37 s in one |

After a restart both boxers re-engage and keep scoring. Knockdowns come
about once every 4–5 minutes of boxing (10 in 48 min), evenly split, so
falling is now a cost rather than the end of the bout.

Video: [`fights/tactics_knockdown_rules_180s.mp4`](../fights/tactics_knockdown_rules_180s.mp4),
seed 6, level-hook champion (red) vs high-guard champion (blue), rendered on
CPU. Knockdowns at 39.6 s (blue) and 143.6 s (red), each followed by a
restart; blue wins on the cards 169 : 150. The overlay shows the knockdown
count and a banner for 2 s after each restart. A GPU (CUDA) run of the same
seed played out differently, with no knockdowns. That led to the
reproducibility fix below.

## Reproducible native bouts (CPU vs GPU)

The same seed gave different bouts depending on whether JAX ran the networks
on the GPU or the CPU. MuJoCo physics runs on the CPU either way; the
difference is in the networks. On this RTX 3060 (Ampere), XLA runs float32
matrix multiplies in TF32 by default. The motor's actions then differ from
the CPU by up to 5.2e-4 (1.8e-7 with `jax.default_matmul_precision("highest")`),
and a bout is chaotic enough to amplify that: seed 3, champion vs itself,
scored 17–18 on the CPU with the first point at 3.42 s, and 20–19 on the GPU
with the first point at 5.22 s. Two CPU runs were identical.

`spar_match.bout` now always runs the motor and tactics networks on the CPU
(`jax.default_device(cpu)`), even when a GPU is visible. With the GPU
visible, the seed-3 bout now replays the CPU result exactly (17–18, same
events). The native gate, native fine-tuning workers and the learner already
ran on the CPU, so their results are unchanged. Batched GPU training is
unaffected; it never replays native bouts.

## Faster native stepping (2026-10-31)

Native fine-tuning ran at about 640 steps/s with 8 workers, so 3M steps took
about 80 minutes. A profile of one worker showed MuJoCo's `mj_step` was only
about 20 % of a step. The rest was Python overhead:

* the paired harness looked up geom names and built sets for every contact
  on every 2 ms substep (hit detection and the self-trip fall rule);
* each control step dispatched several small JAX operations: a fresh
  `PRNGKey(0)` and zero array for the motor, splitting keys outside `jit`,
  and subtracting a JAX scalar for the observed height;
* the impact scorecard did its full array update on every substep, even
  when no fist touched a target.

These now use integer lookups precomputed at start-up, constant NumPy motor
inputs, key splits inside the jitted calls, a cached float32 start height
(the same arithmetic as before), and a no-contact fast path in the
scorecard with the same result.

`tools/native_fingerprint.py` checks the result. It plays a learned bout, a
scripted bout under knockdown rules and 1500 fine-tuning steps, and
compares events, rewards and observations with a reference recorded before
the change. **All are bit-for-bit identical.**

| | Before | After |
| --- | --- | --- |
| One worker, fine-tuning steps/s | 141 | 388 (2.75×) |
| 20 s learned bout (`spar_match`) | 7.9 s | 3.3 s (2.4×) |
| 8 workers + learner, steps/s | ~640 | **1,353** (2.1×) |

3M native steps now take about 37 minutes instead of 80. In the fine-tuning
workers, which build the model from a stub, the observed height used to be
computed in float64 and is now float32, the same as in native evaluation.

## Roped ring (2026-10-31)

Bouts used to take place on an endless floor. `build_pair(ring=True)`
(`--ring` in `spar_match`, `native_finetune` and the native gate) adds a
roped ring scaled to the 1.32 m G1, about 0.73× a human ring:

* 4 m between the ropes (`RING_HALF` = 2 m), boxers start 2 m apart in the
  middle;
* three ropes per side at 0.35, 0.60 and 0.85 m (human: 0.46 / 0.81 /
  1.17 m), 2 cm capsules, plus four corner posts (two red, two blue);
* the ropes collide with fists, forearms, arms, head, torso, pelvis, thighs,
  shins and feet. They give like stiff springs (50 ms contact time constant)
  rather than walls.

Bouts report `rope_seconds`, the time each boxer touches a rope. The
tactics observation grows from 30 to 32 inputs: the ring centre in the
boxer's own frame, in units of `RING_HALF`. Older policies read their own
prefix of the observation, and `widen_legacy` widens them exactly (a test
checks the outputs match).

**Previous champions in the ring.** 16 bouts of 120 s (TKO at 3
knockdowns): all went the distance, 6 knockdowns, ropes touched 0.85 s per
boxer, high-guard champion 11–5 over the level-hook champion.

**Fine-tune inside the ring.** `runs/tactics-ring`: from the high-guard
champion, 3M native steps in the ring, same pool and opponents as the
high-guard run. Gate against the high-guard champion:

| Candidate | W–L–D (16 bouts) | Clean punches per bout |
| --- | --- | --- |
| 0.75M | 9–6–1 | 19.8 : 18.4 |
| **1.5M** | **13–2–1** | **21.7 : 17.7** |
| 2.25M | 12–3–1 | 16.4 : 14.1 |
| 3.0M | 13–3–0 | 19.5 : 15.3 |
| **1.5M, 48 bouts with fresh seeds** | **27–16–5** | **20.5 : 18.3**; no falls in the 32 confirmation bouts |

The gate's 20 s bouts start in the middle of the ring and never reach the
ropes (0 s of rope contact), so they score exactly as they would without a
ring. The long bouts test the ring itself:

| 16 bouts of 120 s in the ring | Knockdowns | Rope contact (s per boxer) | Result |
| --- | --- | --- | --- |
| high-guard vs level-hook champion | 6 | 0.85 | 11–5, 118.7 : 105.3 |
| **ring 1.5M vs high-guard champion** | **2** | **0.57** | **14–2, 146.8 : 129.9** |

The 1.5M checkpoint becomes `checkpoints/tactics`. The high-guard champion
moves to `checkpoints/tactics-highguard-v1`.

## Champion history

* `checkpoints/tactics-batched`: batched v1 gen‑0 (2026-10-30).
* `checkpoints/tactics-native-v1`: native fine-tune, straights only (2026-10-31).
* `checkpoints/tactics-guard-v1`: native fine-tune with hooks and the high guard;
  33–12–3 against native-v1 ([moves](moves.md)).
* `checkpoints/tactics-levelhook-v1`: native fine-tune with the level long hook
  and its motor; 37–9–2 against guard-v1, hooks still only ~2 % of punches.
* `checkpoints/tactics-highguard-v1`: native fine-tune with scripted
  high-guard opponents in the pool; 27–17–4 against levelhook-v1. It beats a
  held high guard with straights and throws no hooks
  ([moves](moves.md#fine-tune-against-a-held-high-guard)).
* `checkpoints/tactics-ring-v1`: native fine-tune inside the roped ring, 32
  inputs (sees the ring centre); 27–16–5 against highguard-v1, 14–2 in 120 s
  ring bouts ([roped ring](#roped-ring-2026-10-31)).
* `checkpoints/tactics-arm-v1`: native fine-tune in the ring with the arm skill
  steering punches; with the arm skill on both sides 35–11–2 against
  ring-v1. Play it with `--red-arm checkpoints/arm-skill`
  ([arm skill](arm-skill.md#tactics-trained-with-the-arm-skill)).
* `checkpoints/tactics`: the same fine-tune on the rapid-punching leg motor
  (`checkpoints/spar` from 2026-11-02, `checkpoints/spar-v2` since 2026-11-03;
  it also plays on the current motor, see
  [legs for the striker's arms](spar-motor.md#legs-for-the-strikers-arms-2026-11-03)); 30–13–5 against arm-v1 on that
  motor, and as a whole stack 22–9–1 against arm-v1 on its own motor
  ([legs for rapid punching](spar-motor.md#legs-for-rapid-punching-2026-11-02)).
  Every earlier tactics checkpoint was trained on `checkpoints/spar-v1`:
  play it with `--checkpoint checkpoints/spar-v1` (or `--blue-checkpoint`).

## Native-v1 champion (native fine-tune, 2026-10-31)

The 2.0M native fine-tune is now `checkpoints/tactics-native-v1`
(its `native-gate.json` holds the gate record). The previous
champion, batched v1 gen‑0, moved to `checkpoints/tactics-batched`. Videos:
[`fights/tactics_native_vs_batched.mp4`](../fights/tactics_native_vs_batched.mp4)
(new red vs old blue, seed 3: 26–15, both standing for 20 s) and
[`fights/tactics_selfplay.mp4`](../fights/tactics_selfplay.mp4) (old champion
mirror).

```bash
bash tools/run_spar.sh boxer.native_finetune --init-from checkpoints/tactics-batched \
  --pool checkpoints/tactics-batched runs/tactics-v3/gen-0/checkpoint \
  --steps 2000000 --workers 8 --output runs/tactics-native
bash tools/run_spar.sh boxer.spar_match --red-tactics checkpoints/tactics \
  --blue-tactics checkpoints/tactics-batched --seeds 3 --video runs/tactics/native.mp4
```

Runs: `runs/tactics` holds v1 gen 0–3 (`gen-2-oom-killed` is an interrupted
attempt that ran out of host memory when a GPU evaluation ran alongside
training). `runs/tactics-v2` holds the native-scoring league. Native evaluation
JSONs are in `runs/tactics/eval/`.

## Limitations and next steps

* **Batched → native transfer of policy-vs-policy skill is the bottleneck.**
  Options, in order of expected value:
  1. Domain randomization in `TacticsEnv` (friction, motor strength, link
     masses, contact softness) so a policy cannot rely on one solver's
     contact details.
  2. Fine-tune with a slower native or `mujoco_warp` collector, the
     backend Codex already optimized for this model, as a final stage.
  3. Choose checkpoints by native evaluation, not by training reward.
     `spar_match --swap` already provides this.
* **Close-range rotation.** Robots drift chest to chest late in the round.
  The clinch sensor rarely fires (torso capsules barely touch), so the clinch
  penalty never acts. A distance floor or a penalty on arm/shoulder contacts
  would.
* **Move set.** Hooks, the high guard (2026-10-31) and the uppercut
  (2026-11-15) are in ([moves](moves.md)); the learned tactics still throw
  almost only straights.
* **Falls.** Solved since: [knockdown rules](#knockdown-rules-2026-10-31)
  restart the bout, and a separate [get-up policy](getup.md) stands a fallen
  G1 up.
