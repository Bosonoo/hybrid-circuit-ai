# Brief: tighten Trial 1 (tone reader grown around frozen W1)

For the agent that built `grow_tone_trial.py`. Written by Claude Code on 2 Dec 2026, after reviewing Trial 1 at Kayne's request. Paths are relative to the circuit project root (`CIRCUIT_ROOT` in your script).

## The goal

Trial 1 showed that a cluster can be grown around a frozen W1 and steer it from raw tones on one wire. Kayne wants to build on it with a tone keyboard and a second growth stage, so it has to be solid first.

Your job is to turn Trial 1 from a partial pass into one of two things: a clean pass on the marks below, or a clear statement of what this kind of cluster cannot do, with the evidence. Either is a useful result. A better score reached by changing a metric, a mark or a test is not.

## What the review found

Your reported numbers are correct. They match the saved results file, and the saved weights reproduce the clean-condition 86.5%. Four problems were not in the summary.

1. **The tone path fails W1's first test.** That test is `direction`: the right line moves by at least 2% of its range. The summary led with `right_way` (any move above zero). On `direction` the tone path scores 59–97% across the seven conditions. `HANDOFF.md` graded the same pattern in M2 transfer as "Partial".
2. **The cluster made W1's holding worse.** W1 alone drifts 0.66% per 10 s (`runs\w1_final_tests.json`). Run 1 drifted 0.89% and run 2 drifted 1.09%. The 12 write links sit directly on M1 and M2 and never fully close.
3. **A tone does not write a fixed step.** Each 120 ms tone moves the memory node a fixed share of its remaining distance to the rail: about 18% for 18, 40 and 85 Hz, and 5% for 180 Hz. The write also lasts as long as the tone, so the step grows with tone length. Parallel write gates raise the share and the leak together, and the steps stay uneven.
4. **The reader has four wide bands and depends on loudness.** Every tone tried from 8 to 260 Hz wrote to memory, including 50 and 60 Hz. At half loudness the 180 Hz command wrote nothing. The 180 Hz command also changes by 21% when the step is halved.

Points 3 and 4 are measurements on the run-2 weights, on `exact_step` at 1 ms unless stated. The exact setups are in `grow\checks\check_trial1.py` and `grow\checks\check_trial1_state.py`. Each takes one argument: the folder that holds `grow_tone_trial.py` and `grow_tone_trial_weights.npz`.

| Check | Setup | Result |
|---|---|---|
| Clean stream | seed 1001, 24 rows × 4 commands, 120 ms | `direction` 0.865. Mean shift for 00 / 01 / 10 / 11: 106 / 57 / 77 / 30 mV (training targets: 110 / 110 / 140 / 140) |
| Halved step | same, at 0.5 ms and 0.25 ms | `direction` 0.875. The "11" shift becomes 36.5 and 37.1 mV; the others move by under 1 mV |
| Loudness | seed 1001, 16 rows × 4, at ×0.5 / ×0.7 / ×1.4 / ×2.0 | `direction` 0.53 / 0.70 / 0.88 / 0.84. "11" shift 0.1 / 7 / 37 / 40 mV. `independence` stays 1.0 |
| Starting level | one 120 ms burst from M1 = 0.48 / 0.62 / 0.76 and M2 = 0.33 / 0.50 / 0.70 | 18 Hz: −85 / −110 / −136 mV. 40 Hz: +95 / +68 / +42. 85 Hz: −62 / −94 / −132. 180 Hz: +36 / +26 / +15 |
| Tone length | one burst of 50 / 80 / 120 / 180 / 300 ms | 18 Hz: −55 / −98 / −112 / −164 / −276 mV. 180 Hz: +3 / +15 / +43 / +107 / +262 |
| Other tones | one 120 ms burst | On M1: 8 Hz −125, 12 Hz −181, 27 Hz −89, 50 Hz +52 to +111, 60 Hz +38. On M2: 60 Hz −23, 125 Hz −75, 260 Hz +8. 400 Hz: 0 |
| Noise alone | 3 s at σ = 0.10 / 0.25 / 0.50 | 0 / up to 0.5 / 40–141 mV |

Shifts are changes in memory-node voltage. Starting levels differ from row to row, so compare within a row.

## What is fixed

- **W1 stays frozen.** In every saved weights file, the parameters of W1's 14 nodes and 42 links must equal `runs\w1_final.npz` exactly. Check this with an array comparison and report it.
- **Only the existing circuit primitives** in `model\circuit.py`: nodes with capacitance; fixed, learned and gated links with one gate node each; source and ground. No new link types, and no values computed outside the circuit and fed in. The tone enters only as a current on IN.
- **No plain link touches a W1 node.** Read W1 through gates. Write to it only through gated links that are closed at birth.
- **One input wire**, zero-DC tones of equal nominal loudness, and zero input on W and D during tone tests.
- **All marks are measured on `exact_step` at 1 ms.**
- **Leave `model\`, `tasks\`, `tests\` and the existing files in `runs\` unchanged.** Other work depends on them, and the comparison with W1 has to be like for like. New code goes in `grow\`. New results go in `runs\` with a `grow_` prefix.
- **No board work.** The board has no input wire for the tone yet.

## What is yours to decide

The cluster's size and wiring, the four tone frequencies, the training recipe, and how to solve each problem. These are starting ideas from the review. None has been tested.

- Go back to one write gate per command, give it a harder off state (a more negative `b`), and put holding drift in the training loss.
- Write a fixed dose per tone. For example, charge a small node while the tone is present and release it onto memory once, when the tone ends.
- Make the decision compare channels with each other or with E_IN, so loudness cancels. A node pulled up through one gated link and down through another settles at a ratio of the two.
- Sharp bands need resonance. Capacitor-and-conductance stages alone cannot resonate; a gated feedback loop like W1's rings can.
- Keep the top tone at or below about 100 Hz, or show that the halved-step marks pass at a higher one.
- A burst T seconds long cannot separate tones closer than about 1/T Hz (8 Hz at 120 ms). Choose the tones with that and the 50 and 60 Hz mark in mind.

## Pass marks

These were proposed in the review, and Kayne may edit them before you start. Once you start, they do not change. A design passes when every mark passes on all three training seeds.

### A. Old command path (tone wire silent)

Run W1's seven tests on the grown circuit with the settings of `tests\test_w1_waves.py`: seed 7, 32 rows × 6 commands, 4 copies of each repeat sequence, 12 holding rows, and its three step-check sequences. Run 2 used smaller batches. `initial_grown_states` draws W1's starting state first, so with these settings the commands and W1 starting states equal the baseline run's. Any difference from `runs\w1_final_tests.json` is then caused by the cluster.

| Mark | Pass | W1 alone | Run 2 |
|---|---|---|---|
| The seven W1 checks | all pass | 7 of 7 | 6 of 7 |
| Holding drift per 10 s, brightness and rate | each ≤ 0.75% | 0.66%, 0.57% | 1.09%, 0.72% |

### B. Tone path: the same seven tests, driven by tones

Use at least 200 scored commands per condition, and report how many were excluded as at-edge. W1's own marks are 99% for test 1 and 97% for test 6, and its own median moves are 5.3% and 9.4% of range.

| Mark | Pass | Run 2 |
|---|---|---|
| 1. Far enough: `direction` in each of the seven Trial 1 conditions | ≥ 90% each | 59–97%; 2 of 7 pass |
| 2. `independence` | ≥ 95% | 98–100% |
| 3. `peak_within_0.01` | ≥ 95% | 100% |
| 4. `waves_present` | 100% | 100% |
| 5. Holding drift per 10 s after three tone commands | ≤ 0.75% | not measured |
| 6. Repeats and reversals (W1's four sequences, sent as tones): `direction` | ≥ 90% | not measured |
| 7a. Halved step and DOP853 reference: feature change, as in W1's test 7 | ≤ 1% of range | not measured |
| 7b. Halved step: change in mean memory shift per command | ≤ 5% | "11": +21% |
| 8. Step size: median move on each line, clean condition | 3–12% of range | 4.2%, 4.8% |

### C. Tone-specific checks

| Mark | Pass | Run 2 |
|---|---|---|
| 9. Loudness ×0.5, ×0.7, ×1.4, ×2.0 (clean, 120 ms): `direction` | ≥ 90% each | 53%, 70%, 88%, 84% |
| 10. Tone length: mean shift per command at 80 ms and at 300 ms, relative to 120 ms | within ±30% | 0.35–0.88× and 2.0–6.1× |
| 11. Other tones (120 ms, normal loudness): shift on either memory node | ≤ 10 mV | 38–111 mV at 27, 50, 60 and 125 Hz |
| 12. Noise alone for 3 s at σ = 0.10 and 0.25: shift on either memory node | ≤ 2 mV | ≤ 0.5 mV |

For mark 11, test the midpoint between each pair of neighbouring command tones, 50 Hz, 60 Hz, and twice the top tone. Also report half the lowest tone. It has no pass mark, because a 120 ms burst can barely tell it from the lowest tone.

Also report, with no pass mark, each command's shift from three starting memory levels (as in the "Starting level" row above).

## How to work

This follows Kayne's arena discipline: one variable at a time, tune on one seed, report held-out seeds, keep the negative results.

1. **Baseline first, with no training.** Copy the three Trial 1 files from `%USERPROFILE%\.gemini\antigravity\brain\4ac5bb8c-8d07-4cd6-8218-2a460278f867\scratch\` into `grow\` and keep them as the run-2 record. Write one evaluation script that takes a weights file and computes every mark. Run it on the run-2 weights. It should reproduce the reference numbers above. If it doesn't, find out why before training anything.
2. **One change per run.** After each run, run the whole evaluation and save the results and weights under a new name. Never overwrite a results file. Keep the runs that got worse.
3. **Suggested order:** tone set and step size; then the holding leak; then even steps (tone length and memory level); then loudness and other tones. The tone set comes first because everything after it is trained on those tones. Change the order if you have a reason, and say what it was.
4. **Seeds.** Tune on training seed 42 only. When the design is final, train seeds 43 and 44 with no further changes and report all three. Run the final evaluation on seeds that were not used while tuning. Seeds 1001–1007 are already used.
5. **When to stop.** Stop when every mark passes on three seeds, or when a mark still fails after three separate attempts at it. Then report what you tried and why you think it fails. If a mark is impossible in principle, give the argument. Do not change the mark.

By my estimate the full evaluation will take tens of minutes per weights file on CPU.

## What to send back

- One table: every mark for every seed, with its value and pass or fail, next to the W1-alone and run-2 values.
- `direction` as the headline number for the tone path. `right_way` may appear beside it.
- The list of runs in order, the one change each made, and its file names.
- The birth identity check on the closed-at-birth parameters, and the same check on the parameters training actually starts from. In run 2 these differed: training began with the write links at w = 1.0, a = 14, b = −7, and the check was run at w = −30.
- What you measured and what you think explains it, kept separate.
- Anything you did differently from this brief, and why.
