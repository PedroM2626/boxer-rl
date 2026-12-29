# Whole-body policy (2026-11-11)

**Current strongest boxer:** `checkpoints/whole-body`, run 6 (see
[starts from the end of a referee's count](#starts-from-the-end-of-a-referees-count-run-6-promoted)).
Run 5, which it replaced, is kept as `checkpoints/whole-body-v2`, and run 3
as `checkpoints/whole-body-v1`
([long episodes, tilt cost and leg anchor](#long-episodes-tilt-cost-and-leg-anchor)).

Every boxer before this was a hierarchy of separately trained parts. A brain
(tactics or striker) sent a footwork command to a leg motor and set the
arms, and the motor turned the command into leg and waist targets. Each part
trained with the others frozen, and changing one broke another: when the
striker's arm style changed, its legs began to fall
([striker](striker.md#arm-motion-cost-2026-11-03)). The whole-body policy
(`boxer/whole_body.py`) removes the hierarchy: one network sets every joint
target the robot has, every control step.

**Reading the "vs itself" numbers.** Bouts are deterministic, and `--swap`
replays every seed with the corners exchanged. When a policy boxes itself
that replay is the same bout again, so "32 bouts" are 16 distinct ones and
each knockdown is counted twice (checked on the raw results, 2026-12-22).
Totals against itself in this report are as recorded, doubled. Comparisons
between policies stand, on half the evidence the count suggests.

## Interface

| | Size | Contents |
| --- | --- | --- |
| Observation | 174 | the striker observation (74: opponent, ring, both arms' motion) and the motor's proprioception without the footwork command (100: pelvis velocity, gyro, gravity, joint positions and velocities, last actions, gait clock) |
| Action | 23 | 15 leg and waist targets in the motor's units, and 8 shoulder and elbow targets in the striker's units (the pose box around every scripted pose, moved at most `striker.RATE` per step, wrists held) |

The network is 512–256–256 for both the policy and the value function.
`spar_match` recognizes a whole-body checkpoint by its sizes (174 → 23)
wherever it takes tactics. Such a corner has no motor: its leg and waist
targets replace the motor's row for that robot. `native_finetune --whole-body`
trains one, and a whole-body policy can also be an opponent in the native
pools.

## Imitation: one network for striker and legs

`python -m boxer.whole_body_train collect` plays 800k native ring steps with
the striker (`checkpoints/striker`) on its legs (`checkpoints/spar-native`). The
opponents are the champion, the high-guard champion, both strikers, and a
scripted brain in 30 % of bouts. At every step it records the whole-body
observation and what the two layers did together: the motor's 15 executed
leg targets and the striker's 8 arm targets. `clone` fits the policy mean to
those labels, with leg errors weighted 4× because they cost falls, and the
value function to discounted native returns. It runs for 40 epochs, starting
the policy scale at 0.1. Held-out mean squared error is 0.0014 for the legs
and 0.0010 for the arms.

The clone (`checkpoints/whole-body-clone`) boxes end to end with no motor.
In 32 bouts of 120 s (seeds 0–15, corners swapped), the clone on no motor
against each opponent on its own legs:

| Opponent | Record | Clean punches per bout | Knockdowns (clone : opponent) |
| --- | --- | --- | --- |
| champion stack | 32–0 | 259 : 88 | 6 : 2 |
| striker (its teacher) | 16–16 | 256 : 252 | 13 : 8 |

The clone matches its teacher's punching but falls more often. The striker
itself goes 1 : 4 against the champion and suffers 6 knockdowns in 32
striker brawls, as measured below. Imitation errors in the legs add up over
120 s.

## Native PPO: more punches, more falls

Two runs, each 2M native transitions starting from the clone. Opponents:
champion, high-guard champion, both strikers, and scripted bouts (30 %).
Arm-motion cost 0.05, minimum policy std 0.05, gate on the last four
checkpoints. The long check ran against the clone, the champion tactics and
the striker.

| Run | Settings | Long check (120 s, seeds 24–31) | Gate |
| --- | --- | --- | --- |
| 1 | lr 5e-5, 4 epochs, fall penalty 30 | 1M: 12 : 5 knockdowns vs the clone; 1.5M: 11 : 10 vs the clone, then 15 : 0 vs the champion (300 clean punches per bout to 20) | rejected |
| 2 | lr 1.5e-5, 2 epochs, fall penalty 60 | 1M: 7 knockdowns vs the clone (431 clean punches per bout to 109); 1.5M: 16 vs the clone | rejected |

In run 1 the updates were large: KL 0.1–0.25 per iteration, with 64 % of
probability ratios outside the PPO clip. Run 2 brought both down (KL 0.02,
21 % clipped). Both runs show what the arm-only experiments showed. PPO in
20 s training episodes raises hits by 1.5–2× and wins the 20 s gate bouts
(14–2, 15–1 against the clone), and the falls appear only in long bouts.
The long-bout gate is what caught it. Neither run was promoted.

At 50 Hz a 1000-step training episode lasts 20 s, and with γ = 0.97 the
return looks about 0.7 s ahead. A fall builds up over longer than that, so
the only signal against it was the terminal fall penalty.

## Long episodes, tilt cost and leg anchor

Run 3 kept run 2's settings and changed what training sees and values:

- `--episode-seconds 120`: training episodes as long as the judged bouts.
- `--gamma .99`: returns look about 2 s ahead instead of 0.7 s.
- `--tilt-cost 5`: every step the learner loses `dt · 5 · (2 |g_xy|² + 0.15 |ω_xy|²)`.
  `g_xy` is the horizontal part of gravity in the torso frame and `ω_xy` the
  roll and pitch rate. These are the leg motor's own upright terms
  (`motor_native.REWARD`), 5 times stronger (`native_finetune.tilt_penalty`).
- `--leg-anchor 20`: the PPO loss adds 20 × the mean squared gap between the
  leg outputs' means and those of the starting clone
  (`native_finetune.leg_drift`). The arms and every scale are free.

During training the leg drift stayed around 0.001 and KL around 0.005–0.03.
Hits per 1000 steps rose from 23 to 66 while the tilt penalty fell from 0.14
to 0.13 per step.

The gate selected the 1M checkpoint, the first whole-body checkpoint it
accepted. Its long check (120 s, seeds 24–31) found it stable against all
three opponents: 1 : 1 knockdowns vs the clone, 0 : 0 vs the champion
tactics, 2 : 2 vs the striker. Confirmation: 47–0–1 over 48 bouts.

Evaluation, 32 bouts of 120 s (seeds 0–15, corners swapped). The
whole-body policy has no motor; each opponent plays on its own legs:

| Bouts | Record | Clean punches per bout | Knockdowns (whole body : opponent) |
| --- | --- | --- | --- |
| **vs champion stack** | **32–0** | **361 : 81** | **1 : 0** |
| vs striker (`checkpoints/striker` on `spar-native`) | 31–1 | 362 : 114 | 2 : 2 |
| vs itself | — | 389 : 391 | 4 in all |
| *for comparison:* striker vs champion | 32–0 | 256 : 87 | 1 : 4 |
| *for comparison:* striker vs itself | — | 234 : 252 | 20 in all |

It lands 41 % more clean punches than the striker against the same
champion. Its own brawls fall 4 times in 32 bouts, where two strikers fall 20
times. Promoted as `checkpoints/whole-body`
([60 s video](../fights/whole_body_vs_champion_60s.mp4)).

The changes were made together; the ablations below separate them.

Commands:

```bash
python -m boxer.whole_body_train collect --output runs/whole-body-data
python -m boxer.whole_body_train clone --data runs/whole-body-data --output runs/whole-body-clone
python -m boxer.native_finetune --whole-body --init-from runs/whole-body-clone/checkpoint   --output runs/whole-body-native3 --motor checkpoints/spar-native --ring --arm checkpoints/arm-skill   --pool checkpoints/tactics checkpoints/tactics-highguard-v1 checkpoints/striker checkpoints/striker-v1   --scripted-fraction .3 --high-guard-fraction .6 --steps 2000000 --checkpoint-every 500000   --min-std .05 --learning-rate 1.5e-5 --epochs 2 --fall-penalty 60 --arm-motion-cost .05   --episode-seconds 120 --gamma .99 --tilt-cost 5 --leg-anchor 20   --native-gate 4 --long-gate 2 --long-gate-opponents checkpoints/tactics checkpoints/striker
bash tools/run_spar.sh boxer.spar_match --ring --seconds 120 --knockdowns 3 --seeds 0 1 2 3 --swap   --checkpoint checkpoints/spar-native --red-tactics checkpoints/whole-body   --blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill
```

In `spar_match`, `--checkpoint` still names a motor for that corner. A
whole-body corner overrides the motor's leg targets every step, so the motor
does not move it.

## Ablations: the leg anchor and the horizon carry it

Each run below drops one of run 3's four changes and trains 1M steps from
the clone with run 3's seed (302); `full-seed303` keeps all four with
another seed. No gate: every run is judged at 1M steps over 32 bouts of
120 s (seeds 0–15, corners swapped) against the champion and against
itself. Training hits and tilt are the last 20 progress rows.

| Run | Dropped | vs champion | Clean per bout | Knockdowns (wb : champ) | Own brawls: knockdowns | Training hits / 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| run 3 (promoted) | — | 32–0 | 361 : 81 | 1 : 0 | 4 | 66 |
| full-seed303 | — (other seed) | 31–0–1 | 376 : 81 | 0 : 0 | 2 | 69 |
| no-long | 120 s episodes (20 s) | 32–0 | 352 : 58 | 2 : 2 | 4 | 56 |
| no-tilt | tilt cost | 32–0 | 382 : 113 | 6 : 5 | 10 | 67 |
| no-gamma | γ 0.99 (0.97) | 32–0 | 326 : 74 | 7 : 5 | 38 | 66 |
| no-anchor | leg anchor | 31–1 | 404 : 28 | 14 : 1 | **108** | 65 |

- **The leg anchor is essential.** Without it the legs drift from the
  clone's gait. The policy lands the most punches against the champion (404
  to 28) and loses one bout on knockdowns (14 : 1); two of them fall 108
  times in 32 bouts, and the brawls barely produce clean punches (139 per
  bout).
- **The longer horizon matters next.** With γ 0.97 the own brawls fall 38
  times.
- **The tilt cost helps a little** (10 knockdowns without it, against 4).
- **Long episodes do not matter** once the other three are in place: 20 s
  episodes give the same 4 knockdowns, with fewer training hits (56 against
  66).
- The second seed reproduces the result (2 knockdowns in own brawls).

## Continued training with itself in the pool (rejected)

Run 4 started from `checkpoints/whole-body`, with the same settings as run 3
and the policy itself added to the opponent pool. The leg anchor moved with
it: it now holds the legs near the promoted policy's legs. 2M steps, seed 304.

Every checkpoint beat the promoted policy in the 20 s gate (13–2–1 at 0.5M,
then 15–0–1, 15–0–1, 15–1). Over 120 s it beat it 16–0 (443 : 280 clean
punches per bout at 1.5M) with no falls. But against the champion stack it
fell 9 times in 16 long bouts at 1M and 3 times at 1.5M, where the champion
fell 0 times; the gate allows 2. Nothing was promoted.

Training against itself makes it stronger against itself and less steady
against the champion's different style. Keeping the champion stacks and
the strikers in the pool did not prevent this within 2M steps.

## Self-play with a heavier fall penalty against stacks (run 5, promoted)

Run 4 fell against the champion because nothing in self-play made a fall
against a stack cost more than a fall against itself. Run 5 adds that:
`native_finetune --stack-fall-penalty 150` charges 150 for the learner's fall
against an opponent that is not a whole-body policy (the champion stacks and
the strikers). Falls against the whole-body policy still cost the usual 60
(`NativeBout.learner_fall_penalty`). The other settings are run 3's, with
three changes:

- 20 s episodes, since the ablation showed 120 s episodes add nothing;
- 4 workers;
- seed 305, starting from run 3.

The opponent pool is run 3 itself, two champion stacks and two strikers.
Training ran 2M steps.

Gate (`runs/whole-body-native5/gate`):

| Step | 20 s gate vs run 3 | 120 s check vs run 3 (own : its knockdowns) | 120 s vs champion | 120 s vs striker |
| --- | --- | --- | --- | --- |
| 0.5M | 13–0–3 | 16–0, 418 : 159 clean, 0 : 0 | 16–0, 1 : 0 | 15–1, 2 : 0 |
| 1M | 16–0 | 16–0, 422 : 209, 5 : 1 (rejected) | — | — |
| 1.5M | 14–2, 2 : 0 | not checked | — | — |
| 2M | 12–4, 4 : 1 | not checked | — | — |

The 0.5M checkpoint passed every long check and the 48-bout confirmation
(43–1–4, 2 falls). Beyond 0.5M the policy got steadily worse again.

Full evaluation (32 bouts of 120 s, seeds 0–15 with corners swapped, ring,
knockdown rules), against run 3's numbers:

| Opponent | Run 3 (`whole-body-v1`) | Run 5 (`whole-body`) |
| --- | --- | --- |
| champion stack | 32–0, 361 : 81 clean, knockdowns 1 : 0 | 32–0, 419 : 96, knockdowns 8 : 3 |
| striker | 31–1, 362 : 114, 2 : 2 | 32–0, 445 : 50, 4 : 0 |
| itself | 389 : 391, 4 knockdowns | 473 : 472, 0 knockdowns |
| run 3, head to head (gate, 16 bouts) | — | 16–0, 418 : 159, 0 : 0 |

Run 5 wins everything, lands 15–25 % more clean punches, and beats run 3
16–0. It was promoted as the strongest boxer. The cost is falls against the
champion stack: 8 knockdowns in 32 bouts, against run 3's 1. The heavier
penalty kept those falls within the gate's long check (1 in 16 bouts on
seeds 24–31), but not on seeds 0–15. Against itself and the strikers it is
steadier than run 3. With the [get-up policy](getup.md) a knockdown no longer
needs a restart, so these falls cost points rather than the bout.

```bash
bash runs/wb_ppo5.sh     # native_finetune --whole-body ... --stack-fall-penalty 150 --episode-seconds 20 --workers 4
```

**Episode length.** 20 s episodes are the recommended default for native
fine-tuning, and `native_finetune --episode-seconds` defaults to 20. The
ablation (no long episodes: 4 knockdowns, the same as 120 s) and run 5 both
show that the long episodes are not what keeps the legs steady. The 120 s
gate check is what catches long-bout falls.

## Starts from the end of a referee's count (run 6, promoted)

With the [referee's count](getup.md#in-bouts-the-referees-count), boxers
often fell again just after resuming: they restart from where the get-up
policy left them, a stance no training bout began from. Run 6 trains from
there. `python -m boxer.getup_starts` builds a bank of such states in native
MuJoCo: one robot lying (the get-up stage's lying starts), the other
standing in guard on its motor, the get-up policy run through the 8 s
count, then both set 2 m apart facing each other
(`PairedFoundation.separate`), as `spar_match --getup --count-separate 2`
resumes a bout. 395 of 405 counts ended with the boxer up and steady; the
bank keeps 400 (`checkpoints/getup-starts/getup_starts.npz`, 0.6 MB).
`native_finetune --start-bank` starts a share of training bouts
(`--start-bank-fraction`, 0.25 here) from a banked state, the learner in the
risen corner three times in four.

Everything else is run 5's (`runs/wb_ppo6.sh`): from run 5, 1M steps, seed
306. The gate picked 0.5M and 0.25M for the long check; 0.5M fell 3 times
against the champion and was rejected, 0.25M passed every check (16–0 against
run 5, the champion and the striker; confirmation 45–1–2, 2 falls).
The training log shows more KL spikes than run 5 (46 of the first 359
iterations above 1, against 48 of 1954), most likely from the unusual
banked states; the clipped updates did not harm the result.

Full evaluation (32 bouts of 120 s, seeds 0–15, corners swapped, ring,
knockdown rules), with the same run without the bank as a control (same
seed and settings; its gate rejected every candidate, so its 0.25M step was
evaluated directly):

| Opponent | Run 5 (`whole-body-v2`) | Run 6 without the bank, 0.25M | Run 6 (`whole-body`) |
| --- | --- | --- | --- |
| champion stack | 32–0, 419 : 96, knockdowns 8 : 3 | 32–0, 417 : 124, 18 : 1 | 32–0, 427 : 143, **2 : 0** |
| striker | 32–0, 445 : 50, 4 : 0 | 32–0, 413 : 74, 1 : 1 | 32–0, 374 : 43, 1 : 0 |
| champion, count and 2 m apart (`--getup --count-separate 2`) | 29–3, 10 : 2, 3 KOs | — | **32–0, 435 : 148, 0 : 0** |
| run 5, head to head | — | — | **32–0, 348 : 199, 7 : 17** |
| itself | 473 : 472, 0 knockdowns | — | 392 : 381, 8 : 8 |

Run 6 falls a quarter as often as run 5 against the champion, and beats
run 5 32–0. The control shows the bank is what did it: without it, the same
seed and step fall 18 times against the champion. Against the champion with
the count, run 6 was never knocked down, so no count happened. The bank did
not teach it to box on after getting up so much as to stay up from the
unusual stances the bank starts it in. The cost is in mirror bouts: 8
knockdowns each against itself, where run 5 had none
([runs 7 to 11](#falls-against-itself-runs-7-to-11-rejected)). Run 6 was promoted as
the strongest boxer; run 5 is kept as `checkpoints/whole-body-v2`.

```bash
bash runs/getup_starts.sh   # python -m boxer.getup_starts --output runs/getup_starts.npz --states 400
bash runs/wb_ppo6.sh        # native_finetune ... --start-bank runs/getup_starts.npz --start-bank-fraction .25
bash runs/wb_eval6.sh       # the evaluation above
```

## Falls against itself (runs 7 to 11, rejected)

Run 6's 16 knockdowns in 32 mirror bouts come late (14 of 16 after 60 s,
beyond the 20 s training episodes), with more body contact than run 5's
(1.5 s per bout against 0.4 s). Mirror bouts, 32 of 120 s (seeds 0–15,
corners swapped), total knockdowns:

| Policy | vs itself | vs champion (its own) |
| --- | --- | --- |
| run 5 (`whole-body-v2`) | 0 | 8 |
| run 6 without the bank, 0.25M | 2 | 18 |
| **run 6** (`whole-body`, bank 25 %) | 16 | 2 |
| run 7, 0.25M | 12 | — |
| run 8, 0.25M (bank 10 %) | 8 | 5 |

The bank that keeps run 6 up against the champion is also what makes it
fall against itself; the control without it hardly falls in the mirror.
Two attempts to keep the first without the second:

- **Run 7**: from run 6, run 6 and run 5 in the pool, fall penalty 150
  against every opponent (`runs/wb_ppo7.sh`, seed 307). Rejected by the
  gate: 14 and 19 knockdowns against run 6 in 16 long bouts at 0.5M and
  0.75M. Its 0.25M step, not checked by the gate, still falls 12 times
  against itself. Self-play in the pool hurt again, as in run 4.
- **Run 8**: run 6 with 10 % of bouts from the bank, not 25 %
  (`runs/wb_ppo8.sh`, from run 5, seed 306). 0.25M passed the gate
  (confirmation 46–1–1) and halves the mirror falls (8), but falls 5 times
  against the champion and 14 against the striker (5 : 9), and loses to
  run 6 0–32 (284 : 382 clean punches). Not promoted.

- **Run 9**: run 6's recipe (from run 5, bank 25 %) with another seed (309),
  8 candidates, and a mirror check added to the long gate
  (`--mirror-gate 2`: at most 2 knockdowns in 16 bouts of 120 s against
  itself, seeds 24–31, corners swapped; `tactics_gate.mirror_stable`). Five
  candidates passed the short gate against run 5 (14–2 to 16–0), and the four
  sent to the long gate all beat run 5 16–0 or 15–1 over 120 s. But all four fell
  16 to 21 times in 16 long bouts against the champion (run 6's selected step:
  2), so none reached the mirror check (`runs/wb_ppo9.sh`). Rejected.
- **Run 10**: from run 6, its recipe with 60 s training episodes instead of
  20 s, since the mirror falls come after a minute (`--episode-seconds 60`,
  `--mirror-gate 4`, seed 310, `runs/wb_ppo10.sh`). It only drew level with
  run 6 in the short gate (best 10–4–2 at 0.5M and 0.625M; 2–13 and 3–12 by
  the end). In 16 long bouts the four candidates fell 5 to 14 times against
  the champion, and 3 to 18 times against run 6 (run 6: 3 to 13). None
  reached the mirror check. Rejected.
- **Run 11**: from run 6, its recipe plus starts taken just before its own
  falls against itself. `boxer.mirror_starts` played run 6 against itself
  (100 bouts of 120 s) and kept the state 0.5 to 3 s before every fall:
  333 states (`checkpoints/mirror-starts`). `--mirror-bank` started 15 % of
  training bouts from one, against run 6, the learner in the corner that
  fell three times in four (`runs/wb_ppo11.sh`, seed 311). The gate
  rejected it: the later candidates fell 14 to 32 times against run 6 in 16
  long bouts; 0.125M passed against run 6 and the champion but fell 6 times
  against the striker. Over 32 bouts that step beats the champion 32–0
  (4 : 2 kd) and the striker 32–0 (2 : 1), but against itself it falls
  far more than run 6 (22 + 34 = 56 knockdowns, against 16), and it falls 21
  times against run 6 (run 6: 7). Learning from those states against a
  frozen run 6 made it a worse partner for itself. Rejected.

Run 9 shows that run 6's low knockdowns against the champion are partly its
seed: the same recipe with another seed falls as often as the control
without the bank. Run 6 stays the strongest boxer: it wins every matchup
that has an opponent other than itself.

## A boxing rhythm (run 12, kept as `whole-body-style`)

Runs 3 to 6 won by volume: from the clone to run 6 the whole body went from
2.2 to 3.6 clean punches a second, and from 29 % to 6 % of the time in pauses
(1 s or more between its clean punches). The champion stack lands 1.2 a
second and pauses half the time, with its high guard up 44 % of it. It looks
like boxing; runs 3 to 6 look like a brawl. The reward caused it
(`REWARD`): a punch landed paid 2 and one taken cost 1.5, so trading blows
paid both boxers, and a bonus paid every second spent at punching range.

Run 12 (`runs/wb_ppo12.sh`, from the clone, run 6's recipe otherwise, seed
312) changes the reward only, not the scorecard:

- `--taken-penalty 2.5`: trading blows no longer pays;
- `--in-range-reward 0`: no pay for standing at punching range;
- `--hit-cooldown .6`: at most one rewarded clean punch per 0.6 s (the bout's
  scorecard still counts every one);
- `--guard-reward 1`: per second, for arm targets near the guard or high
  guard (`guard_closeness`);
- `--style-gate 2.0 .25`: the long gate also rejects a candidate landing
  more than 2 clean punches a second or pausing less than 25 % of the time
  (`tactics_gate.bout_style`).

The gate rejected every candidate: 0.875M kept the style (1.5 and 2.0 a
second, 49 % and 34 % paused) but fell 6 times against the champion in 16
long bouts. That step is kept as `checkpoints/whole-body-style` for its
rhythm. 32 bouts of 120 s:

| Matchup | W–L–D | Clean punches | Knockdowns | Its clean punches a second | Its time in pauses |
| --- | --- | --- | --- | --- | --- |
| vs champion | 32–0–0 | 177 : 52 | 10 : 0 | 1.47 (run 6: 3.56) | 48 % (run 6: 6 %) |
| vs striker | 32–0–0 | 159 : 59 | 13 : 2 | 1.32 (3.12) | 55 % (13 %) |
| vs itself | — | 85 : 92 | 6 : 4 | 0.71 (3.26) | 75 % (13 %) |
| vs run 6 | 0–31–1 | 111 : 329 | 34 : 6 | 0.93 | 77 % |

It boxes at the champion's pace and falls less against itself than run 6
(10 knockdowns in 32 bouts, against 16), but it falls more against everyone
else, and run 6's volume beats it every time. Videos:
`fights/style_vs_champion_60s.mp4` and `fights/style_vs_itself_60s.mp4`.

## Blocks and slips (runs 13 and 14, rejected)

The scorecard now also counts the punches a boxer stops
(`PairedFoundation`'s `blocked`, `defense.MissTracker`):

- *blocked*: a fist lands on the opponent's arms or gloves under the clean
  punch rules;
- *clashed* (since 2026-11-15): the same contact, but the glove it hits is
  itself punching: moving toward the attacker's torso at 0.3 m/s or more,
  relative to its own torso. Clashes no longer count as blocks;
- *missed*: a fist drives at the head or torso (closing at 1 m/s or faster,
  within 0.35 m), comes within 0.10 m of it and pulls back without touching
  a target or the guard;
- *evaded*: a miss during which the target moved away from the fist at
  0.3 m/s or faster (a slip or a step back).

`spar_match` reports them per bout (`defense`), with the defended share =
(blocked + evaded) / (landed + blocked + evaded). Before any training for it
(16 bouts of 120 s, `runs/defense_probe.sh`), boxing the champion, run 6
defends 61 % of the punches thrown at it and evades 1.4 a bout;
`whole-body-style` defends 83 % and evades 4.8.

Run 13 (`runs/wb_ppo13.sh`, from `whole-body-style`, run 12's style terms,
seed 313) pays 0.5 per punch blocked and 2 per punch evaded
(`--block-reward .5 --evade-reward 2`). The gate rejected every candidate:
all fell 4 to 17 times in 16 long bouts against the champion. 0.75M, the
stylish one that fell least, over 32 bouts of 120 s (`runs/wb_eval13.sh`):

| Matchup | W–L–D | Clean punches | Knockdowns | Punches a second / pauses | Taken / blocked / evaded a bout | Defended |
| --- | --- | --- | --- | --- | --- | --- |
| vs champion | 32–0–0 | 187 : 24 | 5 : 2 | 1.56 / 48 % | 24 / 255 / 8.2 | 92 % (champion 55 %) |
| vs striker | 31–1–0 | 147 : 30 | 29 : 3 | 1.25 / 60 % | 30 / 263 / 2.7 | 90 % |
| vs `whole-body-style` | 27–5–0 | 96 : 63 | 19 : 33 | 0.89 / 70 % | 63 / 167 / 2.0 | 73 % (style 61 %) |
| vs run 6 | 0–32–0 | 47 : 133 | 58 : 12 | 0.43 / 90 % | 133 / 139 / 5.8 | 52 % (run 6 82 %) |
| vs itself | — | 37 : 32 | 32 : 60 | 0.48 / 84 % | 32 / 95 / 1.1 | 75 % |

The defense rewards work as far as the scorecard goes: against the champion
it takes 24 clean punches a bout instead of run 12's 52, and evades almost
twice as often, keeping the champion's pace. But it stays up worse: 92
knockdowns in 32 bouts against itself (run 12: 10), 29 against the striker,
58 against run 6. Evasions stay rare (1 to 8 a bout, against 100 to 260
blocks), so the guard does nearly all the defending; slipping or stepping
back at speed seems to cost the legs their balance. Videos:
`fights/defense_vs_champion_60s.mp4` and `fights/defense_vs_itself_60s.mp4`.

Run 14 (`runs/wb_ppo14.sh`, seed 314) pays a block or an evasion only once
the learner has stayed up 1.5 s after it (`--defense-hold 1.5`; a fall first
forfeits it), raises the fall penalty against whole-body opponents from 60
to 100, adds `whole-body-style` to the pool and checks the mirror bout
(`--mirror-gate 6`). Its candidates fell 2 or 3 times in 16 long bouts
against the champion, but the gate still rejected all of them: those that
fell least landed 2.0 to 2.5 clean punches a second, over the style limit.
0.25M (2.02 a second), over 32 bouts of 120 s (`runs/wb_eval14.sh`):

| Matchup | W–L–D | Clean punches | Knockdowns | Punches a second / pauses | Taken / blocked / evaded a bout | Defended |
| --- | --- | --- | --- | --- | --- | --- |
| vs champion | 32–0–0 | 248 : 67 | 6 : 0 | 2.06 / 33 % | 67 / 232 / 8.3 | 78 % |
| vs striker | 31–1–0 | 163 : 46 | 9 : 4 | 1.36 / 55 % | 46 / 235 / 3.1 | 84 % |
| vs `whole-body-style` | 28–3–1 | 129 : 43 | 17 : 4 | 1.10 / 63 % | 43 / 252 / 1.7 | 86 % |
| vs run 6 | 0–32–0 | 121 : 287 | 51 : 7 | 1.07 / 74 % | 287 / 150 / 5.6 | 35 % |
| vs itself | 14–16–2 | 78 : 78 | 20 : 12 | 0.67 / 75 % | 78 / 169 / 0.7 | 68 % |

It falls a third as often as run 13 against itself (32 knockdowns, against
92) and against the striker (9, against 29), but it buys that with volume:
faster and fewer pauses, and fewer of the champion's punches defended (78 %,
against run 13's 92 % and `whole-body-style`'s 83 %). Neither run defends
better and stays up as well as `whole-body-style` (10 knockdowns against
itself). Evasions stay at 1 to 8 a bout.

## Punches with weight (runs 15 to 18, `whole-body-power` kept)

Goal: a policy that is strong and also boxes, with rhythm, pauses and a
guard instead of volume.

### Why run 6 wins: volume

Each scored punch now records its speed at contact onset and its impulse
over the 80 ms contact window (`ImpactScorecard.log`). 60 s bouts against
the champion (median, 10th to 90th percentile):

| Boxer | Clean punches a second | Closing speed (m/s) | Impulse (N s) |
| --- | --- | --- | --- |
| run 6 | 3.4 | 3.8 (2.4–4.5) | 0.84 (0.56–3.0) |
| champion, against run 6 | 1.0 | 1.05 (0.57–1.6) | 2.5 (1.3–4.2) |
| `whole-body-style` | 1.7 | 2.1 (1.2–3.1) | 0.80 (0.54–4.9) |

Run 6 lands more than three times as many clean punches, and faster ones.
The impulses are a lower bound, because the log stops at the first break in
contact, and they do not show that run 6 punches lightly. An earlier version
of this section said so and was wrong: when a clean punch must carry 2 N s
(below), run 6 still lands 2.94 a second against 3.61, about 80 % of them.

### Two rules, the same for both corners

- **Power rule**, `--punch-impulse` (`spar_match`, `native_finetune`): the
  impulse a clean punch must carry. It reaches training workers and gate
  matches through `BOXER_PUNCH_IMPULSE`. All bouts below use 2 N s.
- **Arm fatigue**, `--stamina JOULES WATTS [FLOOR]` (`paired_foundation.Stamina`):
  arm actuator power drains an energy store and tired arms' position gains
  drop toward the floor. Run 6 spends about 640 W on its arms and the
  champion 370 W. With 2000 J and 400 W, run 6 settles at 56–65 % stamina:
  weaker arms spend less power. It still lands 194 : 66 against the
  champion in 60 s, so fatigue does not cut volume and was not used.

Under the power rule alone (16 bouts of 120 s against the champion):

| Boxer | W–L–D | Clean punches | Knockdowns | Clean punches a second / paused |
| --- | --- | --- | --- | --- |
| run 6 | 16–0 | 353 : 97 | 1 : 0 | 2.94 / 11 % |
| `whole-body-style` | 16–0 | 167 : 34 | 3 : 0 | 1.39 / 49 % |
| striker | 16–0 | 202 : 61 | 1 : 2 | 1.68 / 36 % |

The rule trims run 6's count by about a fifth, but it is still the volume
boxer. Against itself under the rule it falls 8 times in 16 bouts.

### Runs

All runs use the power rule in training and in the gate, the `--style-gate`
and a mirror check (`--mirror-gate 8`).

| Run | From | Change | Outcome |
| --- | --- | --- | --- |
| 15 (`runs/wb_ppo15.sh`) | run 6 | run 6's recipe | Stronger and brawlier: each long-gate candidate beats run 6 16–0, at 2.7–3.1 clean punches a second and 7–16 % paused. Rejected (style). |
| 16 (`runs/wb_ppo16.sh`) | run 6 | plus run 12's rhythm terms (`--taken-penalty 2.5 --in-range-reward 0 --hit-cooldown .6 --guard-reward 1`) | 1.0M beats run 6 9–7 in the long gate at 2.01 a second, 31 % paused; rejected only for its rate, 0.01 over the limit (knockdowns 7 : 13 passed). Kept as **`whole-body-power`**. |
| 17 (`runs/wb_ppo17.sh`) | `whole-body-power` | itself in the pool, fall penalty 100, `--style-gate 2.5 .2` | Passive: against `whole-body-power` 0.0–0.1 clean punches a second, 97–100 % paused, 11–33 knockdowns in 16 bouts. Rejected. |
| 18 (`runs/wb_ppo18.sh`) | `whole-body-power` | as 17, but fall penalty 60, a punch taken costs 2 like one landed, 60 s episodes | The same standoff: 84–98 % paused, 23–34 knockdowns in 16 bouts against `whole-body-power`. Rejected. |

`whole-body-power` (run 16's 1.0M step), 32 bouts of 120 s under the power
rule:

| Matchup | W–L–D | Clean punches | Knockdowns | Clean punches a second / paused | Of the opponent's punches defended |
| --- | --- | --- | --- | --- | --- |
| vs champion | 31–0–1 | 281 : 7 | 2 : 0 | 2.34 / 18 % | 97 % |
| vs run 6 | **19–13** | 232 : 233 | **6 : 19** | 1.96 / 33 % | 42 % |
| vs striker | 32–0 | 144 : 10 | 9 : 20 | 1.20 / 60 % | |
| vs itself | — | 29 : 28 | 52 in all (26 in 16 distinct bouts) | 0.25 / 91 % | |

Under this rule it beats every opponent, run 6 included, and against run 6 it boxes at about
two clean punches a second with a third of the time in pauses. Run 6 also
goes down three times as often as it does, though rarely from a punch
([falls](#a-varied-pool-run-24-rejected)). Against itself it breaks down: in 12 of the 16
mirror pairings neither boxer lands more than 6 punches. Neither clinches
(0 s of body contact). Three quarters of the falls (18 of 24 distinct
restarts) come after 88 s, most with almost no punches landed. Two counter-punchers wait, and the policy, trained on
20 s episodes, falls after standing for a minute and a half. Runs 17 and
18 put it in its own pool and learned that standoff instead of fixing it.

**Only under the power rule.** The same matchup under the original scoring
rule (2026-12-22, `runs/orig_eval.sh`, seeds 0–15, corners swapped, 120 s):

| `whole-body-power` vs run 6 | W–L–D | Clean punches | Knockdowns | Clean punches a second / paused |
| --- | --- | --- | --- | --- |
| power rule, clock running | 19–13 | 232 : 233 | 6 : 19 | 1.96 / 33 % |
| original rule, clock running | **1–31** | 282 : 333 | 6 : 19 | 2.37 / 26 % |
| original rule, clock held at 0.5 | **4–28** | 270 : 313 | 8 : 28 | 2.28 / 32 % |

The knockdowns are the same with and without the power rule. Only the count
differs: the rule removes 30 % of run 6's clean punches here and 17 % of
`whole-body-power`'s. Run 6 is still the strongest boxer under the original
rule.

**One seed.** Run 23 (`runs/wb_ppo23.sh`, 2026-12-22) repeats run 16 with
training seed 323 instead of 316 and nothing else changed. Its 1.0M step,
chosen before training, in the same 32 bouts per matchup (`runs/wb_eval23.sh`):

| 1.0M step vs | Run 16 (`whole-body-power`) | Run 23 |
| --- | --- | --- |
| run 6 | **19–13**, 232 : 233, knockdowns 6 : 19, 1.96/s, 33 % paused | **0–32**, 101 : 270, 3 : 2, 0.84/s, 77 % paused |
| champion | 31–0–1, 281 : 7, 2 : 0, 18 % paused | 32–0, 286 : 32, 2 : 0, 14 % paused |
| striker | 32–0, 144 : 10, 9 : 20, 60 % paused | 32–0, 285 : 30, 8 : 10, 15 % paused |
| itself (16 distinct bouts) | 29 : 28, 26 knockdowns | 191 : 187, 11 knockdowns |

The win over run 6 did not reproduce. No other step of run 23 comes close
in its gate: 0–16 to 4–11 in the short bouts against run 6, 3–13 at best in
the long ones; all were rejected. What did reproduce is beating the champion
and the striker. Run 23 waits against run 6 but trades punches with itself,
the reverse of run 16. So `whole-body-power` is one good policy, not
evidence that its recipe beats run 6, and with two seeds the size of the
seed effect is unknown. The one-seed comparisons between recipes on this
page carry the same doubt.

Videos: `fights/power_vs_run6_60s.mp4` (seed 0, 123 : 124, run 6 down at
3.7 s) and `fights/power_vs_itself_60s.mp4` (seed 0, 99 : 83, one knockdown).

### Why it falls against itself: the bout clock

`tools/mirror_trace.py` records both boxers every control step. In
`whole-body-power`'s mirror bouts (seeds 0 and 1, 120 s), none of the four
knockdowns involves contact or a punch. The two stand about 0.75 m apart for
a minute and a half. Then one backs away, speeding up from 0.1 to 0.9 m/s
within a second, and falls.

Every policy observes the bout clock, `[share of the bout gone, 1 − that]`
(`tactics_env.observe`). Training episodes last 20 s. A cluster of
knockdowns comes late, at the same share of the bout whatever its length
(6 mirror bouts per length):

| Bout | Knockdowns in the last 26 % | Share of the bout |
| --- | --- | --- |
| 60 s | 44–55 s | 0.74–0.91 |
| 120 s | 90–117 s | 0.75–0.98 |
| 240 s | 178–239 s | 0.74–1.0 |

This fits a habit learned for the end of an episode: back off. Seed 0 falls
at 92.6 s in a 120 s bout and never in 240 s. The clock does not explain
every fall. Others come early, some also with no exchange: at 11.5 s and
16.2 s in the 60 s bouts, and four times between 10 s and 66 s in one 240 s
bout.

`--fixed-clock` (`spar_match`, `native_finetune`, through
`BOXER_FIXED_CLOCK`, `paired_foundation.bout_clock`) holds the clock at one
value for every policy. With the clock held at 0.5 and no retraining,
32 bouts of 120 s under the power rule:

| `whole-body-power` vs | Clock running | Clock held at 0.5 |
| --- | --- | --- |
| itself (16 distinct bouts, counted twice) | 52 knockdowns | 14 knockdowns |
| run 6 | 19–13, knockdowns 6 : 19 | **26–6**, 8 : 28 |
| champion | 31–0–1 | 32–0, 307 : 4 |
| striker | 32–0, knockdowns 9 : 20 | 21–2–9, **15 : 6**, 0.68 clean punches a second |

Over the 16 distinct mirror bouts, holding the clock removes the falls after
88 s (18 to 0) and leaves the earlier ones (6 to 7). It is not better
everywhere: against the striker it wins less and falls more.

Run 6 against itself does not improve (24 knockdowns in 32 bouts), so its
mirror falls have another cause.

Run 19 (`runs/wb_ppo19.sh`): run 16's recipe from `whole-body-power` with
the clock held at 0.5 in training and gates. It fell less (4–10 knockdowns
in 16 long bouts against `whole-body-power`), but neither boxer attacked:
0.0–0.4 clean punches a second, 85–100 % paused, mostly draws. Against run 6
its best step went 9–7 with knockdowns 6 : 5. Rejected.

### A passivity warning (runs 20 and 21, rejected)

`--idle-penalty` (`NativeBout.idle`): the learner loses reward per second
while it stands within 1.2 m of the opponent and none of its punches has
reached the opponent for 2 s. Both runs start from `whole-body-power` with
run 19's recipe, `--idle-penalty 1`, and `whole-body-power` in the pool.

- **Run 20** counted any launched punch as activity. Its 0.625M step stands
  0.77 m from `whole-body-power` the whole bout, just out of reach: in active
  mirror bouts they box at about 0.58 m. It throws at the air and lands
  nothing (`tools/mirror_trace.py`, 60 s, 0 : 0). Rejected.
- **Run 21** counts only punches that reach the opponent: clean, blocked,
  clashed or a near miss. Against `whole-body-power` its long-gate
  candidates still stand off: 0.02–0.33 clean punches a second, 86–99 %
  paused, mostly draws. They lose to run 6 in 120 s bouts (1–15 to 3–13).
  Rejected.

In training, both land about as often as run 19 (23–27 clean punches per
1000 steps). The standoff appears only against `whole-body-power`, which
is one of eight pool opponents, in 20 s episodes where the two seldom
settle into it.

### Training against itself (run 22, not promoted)

Run 22 (`runs/wb_ppo22.sh`): run 21 from `whole-body-power`, with
`whole-body-power` as 4 of the 8 pool entries (about 45 % of bouts),
60 s episodes and 10 % scripted bouts. Its 0.375M step is the first to
pass every long check, the mirror check included. Each 120 s check is 16
bouts:

| 0.375M vs | W–L–D | Clean punches | Knockdowns | Clean punches a second / paused |
| --- | --- | --- | --- | --- |
| itself | 8–4–4 | 104 : 90 | 0 : 2 | |
| `whole-body-power` | 3–6–7 | 23 : 36 | 1 : 4 | 0.19 / 93 % |
| run 6 | 1–15 | 42 : 71 | 2 : 9 | 0.35 / 89 % |
| champion | 16–0 | 227 : 1 | 0 : 0 | 1.89 / 21 % |
| striker | 15–0–1 | 191 : 4 | 2 : 8 | 1.67 / 39 % |
| 48 bouts of 20 s vs `whole-body-power` (confirmation) | 6–11–31 | 2.6 : 3.2 | 8 falls | |

Against itself it boxes and stays up. Against the other whole-body policies
it waits, and it loses to run 6. Later steps fall more: 13 knockdowns in
16 short-gate bouts at 0.875M and 1.0M. It does not beat
`whole-body-power` and was not promoted.

**Left open: the standoff.** Against an opponent like itself, waiting
pays. The rhythm terms make a punch taken cost more than one landed, and
nothing rewards staying active. In nine of the 16 mirror pairings with the
clock held, neither boxer lands a clean punch. That makes the fall test
meaningless, and the bout does not look like boxing.

### A varied pool (run 24, rejected)

Run 24 (`runs/wb_ppo24.sh`, 2026-12-22): run 22 with another pool and seed
324. Run 6, run 23's 1.0M step and `whole-body-power` are two of the eight
entries each, the champion and the striker one each. The gate rejected every
candidate. The 1.0M step, the fallback fixed before training, in bouts of
120 s under the power rule with the clock held (`runs/wb_eval24.sh`):

| 1.0M vs | W–L–D | Clean punches | Knockdowns | Clean punches a second / paused | Seconds turned away (it : opponent) |
| --- | --- | --- | --- | --- | --- |
| run 6 | 31–0–1 | 44 : 39 | 11 : 76 | 0.49 / 82 % | 41 : 29 |
| `whole-body-power` | 7–3–22 | 1.8 : 1.3 | 2 : 8 | 0.01 / 99 % | **110** : 21 |
| run 23 | 22–6–4 | 70 : 29 | 34 : 42 | 0.67 / 75 % | 43 : 2 |
| champion | 32–0 | 267 : 23 | 4 : 1 | 2.23 / 19 % | 2 : 0 |
| striker | 31–1 | 101 : 7 | 19 : 13 | 0.85 / 67 % | 46 : 2 |
| itself (16 bouts) | — | 2.6 : 2.2 | 25 in all | 0.02 / 99 % | 73 : 68 |

It fails the goals set before training: it falls 25 times against itself
(limit 8), lands 2 to 3 clean punches a bout there (goal 50) and falls more
than the striker does. It does not box: against `whole-body-power` it spends
110 of 120 s turned away, and 29 of those 32 bouts have no clean punch at all.

**Falls are not knockdowns.** It beats run 6 because run 6 goes down 76
times, and only 5 of those come within 2 s of a clean punch. Counting both
boxers, 5 of 87 falls in that matchup follow one, and 0 of 76 against run 23.
`whole-body-power`'s bouts with run 6 (original rule, clock running) are the
same: 3 of 25. These boxers mostly lose their balance by themselves, yet the
referee counts each fall, three end the bout, and training pays 5 points
(`REWARD["opponent_fell"]`) whenever the opponent falls. The passivity
warning applies only within 1.2 m, so standing off or turning away avoids it.
Waiting for the other boxer to fall is therefore a paying strategy; that this
is what drives the standoff is likely, not tested.

### Slip rule implemented and measured (2026-12-29)

`--slip-window SECONDS` (`BOXER_SLIP_WINDOW`, `paired_foundation.slip_window`)
was added to `spar_match` and `native_finetune` (tested in
`tests/test_slip_rule.py`, 3/3 passed). A fall counts as a knockdown (points,
TKO count, and `REWARD["opponent_fell"]` in training) only if the opponent
landed a clean punch within the previous `SECONDS`; otherwise it is recorded
as a slip and still triggers a referee restart (or count with `--getup`).

Evaluating already-trained checkpoints without retraining
(`tools/repro/slip_eval.sh`, 120 s ring bouts, `--knockdowns 3
--slip-window 2.0`):

| Matchup | Bouts | Knockdowns | Slips | Slip share | Stoppages | W–L–D | Clean punches / bout |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `whole-body-power` vs run 6 (original rule, clock running) | 16 (seeds 0–7, swap) | 1 (0 : 1) | 14 | 93 % | 0 | 0–16–0 | 274.1 : 321.8 |
| `whole-body-power` vs run 6 (`--punch-impulse 2 --fixed-clock .5`) | 16 (seeds 0–7, swap) | 3 (1 : 2) | 14 | 82 % | 0 | 14–2–0 | 231.5 : 213.7 |
| `whole-body-power` vs itself (`--punch-impulse 2 --fixed-clock .5`) | 16 distinct (seeds 0–15) | 3 (2 : 1) | 4 | 57 % | 0 | 6–1–9 | 74.2 : 67.6 |
| run 6 vs itself (original rule, clock running) | 16 distinct (seeds 0–15) | 2 (0 : 2) | 6 | 75 % | 0 | 12–4–0 | 391.5 : 380.8 |

Across all 64 bouts, **38 of 47 falls (81 %) were slips**, not punch-caused
knockdowns, and there were no TKO stoppages. Re-scoring existing policies
does not change the standoff (`whole-body-power` vs itself still has 9 draws
out of 16); testing whether *training* with `--slip-window 2.0` reduces
standoffs requires retraining.

## What is open

- Mirror bouts: run 6 falls 16 times in 32 bouts (8 in 16 distinct ones) against itself (run 5: 0),
  mostly after a minute. Neither self-play (run 7) nor a smaller bank share
  (run 8) fixed it without losing elsewhere. Run 9 repeated run 6's recipe
  with the mirror bout in the long gate (`--mirror-gate`), but with its
  seed it fell 16–21 times against the champion. Run 10 trained on 60 s
  episodes from run 6 and fell 5–14 times against the champion. Run 11
  started from states just before run 6's own mirror falls, against run 6,
  and fell 56 times against itself. Five attempts have not fixed it;
  the mirror falls are left open.
- A boxing rhythm that also stays up: run 12 boxes at the champion's pace
  but falls 10 times against it in 32 bouts, and loses every bout to run 6.
- Defense that also stays up: run 13 blocks and evades more (92 % of the
  champion's punches defended) but falls 92 times against itself in 32
  bouts; run 14, paying defense only after 1.5 s standing, falls 32 times
  but defends less (78 %). Slips are rare. Clashes are now counted apart
  from blocks; re-scored, `whole-body-style` still defends 83 % of the
  champion's punches (238 blocks and 27 clashes a bout).
- Strong and boxing, and staying up against itself. All of this holds under
  the power rule only: under the original rule `whole-body-power` loses to
  run 6 1–31. This line closed on
  2026-11-16 with `whole-body-power` played with the clock held at 0.5
  (`--punch-impulse 2 --fixed-clock .5`) as the result. It beats run 6 26–6
  and the champion 32–0, at about two clean punches a second and a third of
  the time in pauses against run 6, and it falls 7 times in 16 distinct
  bouts against itself. Still open:
  - a standoff against itself: in 9 of the 16 mirror pairings neither boxer
    lands a clean punch;
  - falls and passivity against the striker with the clock held (15
    knockdowns to 6).

  The passivity warning (runs 20, 21) and training against itself (run 22)
  each fixed one side and broke the other. A varied pool (run 24) brought
  the standoff back.
- Falls without a punch count as knockdowns and pay in training. A slip rule
  (`--slip-window SECONDS`, `BOXER_SLIP_WINDOW`) is now implemented and
  measured on existing checkpoints (38 of 47 falls in 64 bouts were slips;
  above); *training* with it to test whether it fixes the standoff is untried.
- Getting up inside the whole-body policy itself. Now a separate get-up
  policy takes over while the boxer is down ([get-up](getup.md)).
