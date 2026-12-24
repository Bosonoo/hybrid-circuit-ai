# FLYSTITCH • can longer practice teach a small circuit to maintain a fact?

Frozen 2026-12-24 16:40:08 UTC after [FLYBALANCE](FLYBALANCE.md). New study using only the same two measured tables and synthetic cases. Across three seeds that map was better than one strong equal-degree, equal-strength rewiring at 24 exchanges. A smooth map was competitive, and the measured map had almost no complete 48-event groups. The old experiment trained three changes at a time. Can the **same event presentations** teach a stable transition when the model lives with their consequences?

## What changes

* Use the old paired course, seeds 1, 2, 3, all 512 steps per fit. At every step the old 32 examples each have one opening and three exchanges. Reproduce the exact earlier input and label receipt. Keep the same 96 exchange cues in the same order. Join successive groups of four examples to give eight histories of 12 exchanges. Only their first openings are visible. A carried electrical state determines later behaviour. The unchanged simulator recalculates the target owner for grading and loss only. No new event pair or extra hint. Hold the loss mass on opening ownership at one quarter. Keep the same Adam learning rate of 0.01 and clip at one. The 12-event course uses 104 supervised positions instead of 128 per update and 416 recurrent steps across lanes instead of 512. It has fewer opening examples, different intermediate owners and more serial work. This comparison isolates the value of carrying through training more closely than an increase in corpus size. It does not equalise all exposures.
* Fresh fits from the original initialisations. **Short** uses the existing verified 512-update checkpoints, trained on three changes at a time. **Linked** learns through all 12 changes. For measured and smooth add **detached**, same joined examples with differentiation stopped after changes 3, 6 and 9 while retaining the state. On unchanged weights verify the same outputs before the first update. This tests learning from varied later states separately from a longer gradient.
* Compare the measured, degree-and-strength preserving balance, smooth, separate islands, six electrical slots, tied GRU, equal-parameter five-state GRU and equal-state 49-state GRU. The first four have 346 coefficients and 49 states. The tied, slot and GRU controls vary in state and cost. Report both. All have the same 16 supplied currents, already aligned by participant and marked as real or hypothetical. Each exchange lasts three ticks and a blank. Each training endpoint has an ownership label. None of the controls has raw words or vision. Each evaluated history starts from zero only once, with a separate evolving state for every batch element. No teacher, forced repair, inverse search, consensus or scoring state in the circuit.

## Test and predictions

* Use paired unseen suffixes 576–703 of the existing fixed shuffle, one previously withheld exchange pair per suffix, reversing the order of the two real changes and preserving the imagined one. Check separation from all earlier suffix decks and practice. Prefix with 93 exchanges from all 15 pairs, imagined independently with probability one third, seed 9181321. Use nested tails for 3, 12, 24, 48 and 96. No seed selection. Require both orders for six initial owners, 12 answers in all. Report exact individual decisions, complete groups out of 128, repairs and spoils relative to short, maintain vs real change vs imagined, and time to first mistake from the original opening. Track whether two different possible starts become numerically identical after a common sequence. This would force a failure for at least one of them. Also count duplicate unique answer choices within each six-start set, excluding near ties (top margin ≤0.000001). A mistaken read alone cannot establish that the underlying states are identical.
* The main teaching result requires ≥96 complete groups at 24 and 48 and ≥12 more than short at both lengths on every seed, with a loss of ≤2 on short transfer. Evaluate each design independently. Claim a benefit of longer differentiation only with ≥8 more linked than detached on both long sets on each seed for that design. An advantage of the measured map requires the teaching result and ≥12 more linked groups than every other linked design on both lengths on every seed. At 96 require ≥96 per seed separately. Test transfer even when a training loss is poor. I expect the longer lessons to improve at least one electrical design at 24 on every seed. I doubt the anatomy advantage and the 96-event threshold. Inspect all failures, including lost short abilities.
* One CPU thread per process, local with no spend, no action or extra downloads. Keep 17 GiB free. Save the 100th-update and final state of new fits outside Git. Restore in a fresh process, replay ten updates and the full evaluation in reverse order. Match histories, logits and circuit-state hashes. If a build defect stops work, record it before resumption. No claims about free language or reasoning in the full companion from a pass here.

## First replay • measured wiring

The same 49-state, 346-coefficient circuit used its practice differently. Each scenario requires all twelve final answers, six opening owners times two orders. Here are the first results matched against the saved earlier fits. All six replays matched. Twelve changes were the longest seen in the longer course.

| Exchanges | Three at a time, complete /128 | Twelve at a time, complete /128 | Individually right after longer course /1,536 |
|---|---|---|---|
| 3 | 128 / 128 / 128 | 128 / 128 / 128 | 1536 / 1536 / 1536 |
| 12 | 121 / 122 / 111 | 128 / 128 / 128 | 1536 / 1536 / 1536 |
| 24 | 69 / 58 / 24 | 128 / 127 / 128 | 1536 / 1535 / 1536 |
| 48 | 6 / 8 / 0 | 126 / 125 / 87 | 1532 / 1531 / 1461 |
| 96 | 0 / 0 / 0 | 128 / 119 / 22 | 1536 / 1518 / 1224 |

All twelve answers survived together in **324 more** of the 384 seed-by-scenario measurements at 48. No previously complete group was lost at either 24 or 48. At 48 the final answers in 4 / 5 / 66 of the 256 six-start sets contained a duplicate, down from 239 / 232 / 253. No two distinct ownership states had become exactly equal. A lost distinction in the answers can occur while the underlying states still differ. At 96 the longer course kept 1,536 / 1,511 / 980 histories right at every position. These are nested test tails with different initial states at their own first exchange. A higher score at 96 than 48 is possible.

**Missed the all-seed threshold.** Seed 3 reached 87 rather than the required 96 at 48, and fell further at 96. The forecasts of a gain at 24 and of a miss at 96 held for this design. The comparison does not assign the gain to measured anatomy. It changes training continuity, opening count, intermediate teaching signals and the gradient together. The inputs already identify the parties and distinguish an imagined exchange. Applying this to text would also require figuring those things out from words.

Replay only the measured comparisons early using `flystitch_run.process(root,pair,head,i,"measured",mode,True)` in reverse fit order with the same single-threaded deterministic setup as the full command. All results here use `metrics/flystitch_panels_001.csv` and `metrics/flystitch_changes_001.csv`. The offline test rebuilds the answers from each sequence.

## Simpler wiring and interrupted gradients

After independent replay the smooth local wiring met the longer-practice test on every seed. At 24 exchanges it went from 49 / 74 / 22 complete groups to 128 / 128 / 128. At 48 it went from 4 / 14 / 1 to **127 / 128 / 100**. Seed 3 fell to 36 at 96 while seeds 1 and 2 still scored 128, so the 96-event claim failed again. This also rules out the proposed advantage for the biological layout at these settings.

When only the learning signal was cut between each three exchanges while all live activity continued, measured scored 0 / 0 / 57 complete groups at 24 and 0 / 0 / 0 at 48. Smooth scored 0 / 0 / 35 and 0 / 0 / 4. Both met the ≥8 advantage of full differentiation on both sets in every seed. A longer experience with the shorter training signal did poorly. This isolates a property of learning under this prescription. It does not imply that any given failure in a writer is caused by truncation.

## All original fits and replays • recorded 2026-12-24 18:22:05 UTC

[All 54](metrics/flystitch_attempts_001.csv) include the weaker comparisons. These are complete twelve-answer groups of 128 after training on 12 changes. Repeated lengths use nested histories. Each triplet is in seed order.

| Layout | 24 | 48 | 96 |
|---|---|---|---|
| Measured connections | 128 / 127 / 128 | 126 / 125 / 87 | 128 / 119 / 22 |
| Smooth map | 128 / 128 / 128 | 127 / 128 / 100 | 128 / 128 / 36 |
| Preserved input and output totals | 128 / 128 / 114 | 128 / 126 / 41 | 126 / 114 / 0 |
| Separate islands | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 |
| Six electrical slots | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 |
| Tied GRU | 128 / 0 / 128 | 128 / 0 / 128 | 128 / 0 / 128 |
| Five-state GRU | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 49-state GRU | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The measured wiring still missed its own mark on seed 3. Two simpler layouts solved the entire longer task on all starts. The six identities arrive on aligned channels and real changes are explicitly flagged. Keep that help in view. This study gives a reason to try supervision over longer uninterrupted sequences, with a cheap layout as a reference. It gives no reason to transplant a biological reasoning centre into a writer.

Full [per-panel counts](metrics/flystitch_panels_001.csv), [decisions](metrics/flystitch_decision_001.csv) and [timing follow-up](STITCHCLOCK.md).
