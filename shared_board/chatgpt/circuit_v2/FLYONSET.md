# FLYONSET • can the same reader distinguish a long look from another event?

Frozen 2026-12-24 10:19:05 UTC after [FLYBEAT](FLYBEAT.md). Three compact circuits trained with three samples of each fact got every required single transfer right at odd widths and wrong at even widths. Changing the visual course did not by itself cure this. The tested hypothesis is a very specific one. For a circuit receiving the same evidence many times, adaptation at the input might preserve an already learned operation.

## Preserve the test

No fitting. Use the three original replay-confirmed match electrical and tied-input GRU seven-value parents from FLYSETTLE. Keep all old results. The holder label, whether an event is real or imagined and which contacts are active come from the original rendered-as-binary task. There is no new correctness signal. This is a wiring and timing diagnosis on a supplied representation, not raw sight or independent language. One CPU thread, 17 GiB spare, no rental.

The proposed conductance is computed inside the recurrent state. Add the same sixteen previous-input capacitive values, an age and a previous change to every arm, including controls. On the first tick start with zeroes. Conductance a is the maximum absolute change over all 16 sensed values since the previous tick. On the binary deck it is one on a new pattern and zero when unchanged. It never sees the event index, total duration, future input or answer. Every tick compute the original next state u from current x and s. Interpolate s' between s and u by a nonnegative gain. Update the sensory trace even if s is held. Reset only between independent worlds. Compare all six variants on identical frames.

* **steady**. Unit gain. Require the original outputs and state exactly.
* **change**. Primary. Gain a every tick. This is a supplied timing mechanism. Even if successful, the reader does not get credit for discovering the boundary itself.
* **leak**. Gain a plus 0.05 times (1−a). Tests whether perfect closure is necessary.
* **late**. Use the preceding sample's a instead. Shift the entire gate and check whether roughly equal timing without seeing the transition at the right time suffices.
* **three**. Apply the original update on the first three samples of an identical pattern and then hold. Engineering reference informed by the training cadence. Include the same previous change and same saturating run-length counter in every arm. This accounting includes **two** scalar controls to the sixteen contacts, total 25 live values including the original seven for all six arms.
* **release**. Replace repeated inputs with the ordinary blank and allow the core to keep evolving throughout. No held state. This asks whether a sensory pulse alone is sufficient.

## Histories and decision

Reconstruct the paired transfer and six-event panels. Reuse the 64 new FLYCONTACT groups and their five 48-event schedules as references only. The main test uses the remaining 24 never-used endings, indices 768–791 of the shuffled list. For each, use both orders and all six opening owners. Seed 620821 for a 93-event prefix sampled from all pairs with a third imagined in expectation. Thus 96 exchanges and 12 answers per group. Also a six-event sample with the final three prefix items and those endings, under the last six active widths with a single blank between events. Keep three opening samples and a blank. In both the short and variable-pause panels gather at each actual final blank. Padding after that blank cannot affect a scored answer. For 96 vary dwell with a fresh shuffle per group of the widths [1,2,3,4,5,6,7,8] repeated 12 times (RNG 123979), its reversal, and the same order with variable blank pauses of 1–4 samples shuffled from a balanced list (RNG 246671). Compare the actual same worlds under constant three. Require the opening to survive and check all contacts. Repeat these tests on the matched GRU.

Challenge cases. Every pair and opening holder, with one actual event lasting six samples, two successive identical three-sample events separated by a blank, and the same double without a blank. The last has identical sensor history to the single. Neither family can legitimately satisfy both hidden stories in an affected case. Report the ceiling explicitly. Also test imagined exchanges, unrelated exchanges, and a small intensity perturbation (vary the positive participant readings between 1 and 0.96 on successive samples, without changing their support). The objective is to discover a failure if adaptation treats a small variation as a fresh event. Never choose a favourable rhythm in the test. Require bit identity after resuming inside one unchanging exposure and in reversed panel order in a separate process. Stretches of unchanged input are part of the scored trajectory.

For each seed require ≥120/128 transfer and six-event groups, ≥20/24 new short groups, ≥18/24 complete groups across all three varying long schedules, ≥12 more than steady, and no more than one fewer than steady at the new constant-three reference. Require 30/30 required single moves and all 30 returns after a legitimate repeated instruction with separation, zero false moves in all single non-change cases, and ≥24/30 single transfers after the perturbation. A distinctive circuit claim needs an eight-group advantage over the GRU on the joint new varying long result in every seed. Show intermediate contacts, never-wrong count, changes, repairs and spoils independently. I expect the first change response to help at one event, loss of some long accuracy, and the tiny intensity changes to expose perfect binary equality. No claim about a learned event model from this test alone.

## First replay only • circuit seed 1

| Method | Real handovers of 30 | Other people traded, correct of 60 | Imagined, correct of 90 | Second real trade returns of 30 | Faintly fluctuating, transfers of 30 | Six recent events, groups of 24 |
| --- | --- | --- | --- | --- | --- | --- |
| Steady | 0 | 60 | 90 | 30 | 0 | 0 |
| Change | 30 | 0 | 90 | 30 | 30 | 0 |
| Leak | 30 | 60 | 90 | 30 | 30 | 0 |
| Late | 0 | 60 | 90 | 30 | 0 | 0 |
| Three | 30 | 60 | 90 | 30 | 0 | 11 |
| Release | 30 | 0 | 90 | 30 | 30 | 0 |

The primary intervention took every real transfer but caused **60 ties** when the true holder did not participate. All six settings completed 0/24 of the 96-event groups under each schedule. Modest continuing activity helped on one exchange. I was wrong that a small intensity change would necessarily defeat the primary timing fix on real transfers. For an identical merged stimulus the prediction always matches the single case. At most one of the two contradictory answers can be right in each affected pair, a limit of 30/60. A correct return alone can also mean the circuit never moved the notebook.

With each `match` [parent](FLYSETTLE.md) and repeat available, run `python -I -B flyonset_run.py ROOT i A check` then `exam` then `replay`, i in 1–3, A in `slots tied`. The single-case restore uses the opening at tick two. The mixed test restores during a later sustained exposure. `python -I -B supplement.py --build onset25 --private` rebuilds the synthetic outputs. Run `python -I -B test_flyonset_public.py --public` independently.

## All six paired replays • 24 December UTC

The change-triggered electrical path got all 30 active single cases, all 30 double cases and all 30 noise cases in each seed. Its earlier three-event transfer score fell to zero groups from 128 each time. The matched GRU change control got all 30 single cases in each fit but all 30 double and 30 noise cases only in the first. No tested policy cleared the combined long schedule. Timing can protect against re-executing one input and still break another. [Complete joint table](metrics/flyonset_joint_001.csv) and [decisions](metrics/flyonset_family_001.csv).
