# FLYBIND • keeping the people while reading the action

Frozen 2026-12-24 12:52:48 UTC. [FLYLINING](FLYLINING.md) found 826 wrong participant pairs in the first interrupted electrical reader. All 826 came from bag events with the swapped phrase first. Fixing only those pairs took the bag result from zero to 24 complete groups. The coats comparison was 24 all along. Other readers’ counts stay in the record regardless of this result.

## One structural question

Would a small group of voltages that can retain names without seeing the rest of the vocabulary help? Test one cell with two input branches for each of the six identities. No measured anatomical data. One stream, one clock. Each tick receives only one existing word symbol or a blank. Every name has an individual current and a generic name current, as in [FLYTALE](FLYTALE.md).

* In `private` the first branch sees five binary currents. Is a word lit, is it a name, is it my name, is it a full stop, is it a question mark? The other branch sees the same 19-way lexical input as before, with generic name and no individual tag. Names and participants come from the first branch. Event type including no event comes from the second. Neither receives a target, clock ID, clause ID or object of interest. This hand assignment is strong prior knowledge. Name signals, full stops, supplied training contacts and the fixed connection to the holder are all aids. The pair of branches is one state and receives one recurrent update and one joint gradient.
* `crossed` uses the same weights at initialisation, inputs, outputs, updates and arithmetic. Rewire the preceding voltages of the odd-numbered channels between the two branches for gate and candidate computation. The charge being integrated stays local. `within` permutes the same odd channels in a cycle within each half as a degree and index control. The GRU retention path is also always local. All three use equal width, parameter count, prior-state reads and permutations. The number of values exchanged between branches is fixed by the design.
* `compact` uses an ordinary fully connected reader of comparable parameter count with the original name and lexical input. It has fewer state values. `full` reuses the larger jointly practised [FLYTALER](FLYTALER.md) reader. The same training data, same 768 updates of 32 accounts, same Adam 0.007, clip 1, same losses, no weight selection. Reproduce the original input, contact, pause and clause hashes at every step. Compare 2 × 12 electrical units per identity to 2 × 9 GRU units and the compact 16 and 12 respectively. Counts 1,278 / 1,302 in the divided readers, 1,286 / 1,302 in compact. Record measured times and sizes. The six identity copies share their weights.

Keep the same previously fitted electrical holder with each reader to isolate reading, and repeat the ordinary GRU readers with their own structured GRU holder. Report the latter separately. Each scored instance has one reader coupled to one 30-value holder in one recurrent state. Hard thresholded contacts. The primary question is whether it is possible to learn both signals, preserve them as pauses change, and use them. On a second diagnostic branch, exchange only the two item-type signals as in FLYLINING to check the spare coat information. It receives examiner selection and is not credit for the model deciding to remember two objects. Also require perfect-input references in each holder. No supplied contacts or answers on ordinary cases.

## Frozen comparison

Seeds 1, 2, 3. First reproduce the 24 fresh and interrupted groups of the old comparison with the borrowed joint reader. Then 32 new paired groups generated with random seed 7193753 and 12 exchanges each. The pairs differ only in the two object words in the last exchange, with the same final two names, all six possible initial people and both trade orders counterbalanced. The last exchange uses only held pairings. No training or earlier held sequence can recur. Use both clause orders with `but` and `swapped`, familiar wording as retention, zero gaps, and the same cases with five pauses per sentence randomly placed including repeated blanks. Test a second unseen clock of nine blanks per sentence. Keep every visible word unchanged. In a hidden control repeat the first account on both sides. The old fresh and broken panels above are the two earlier standards. Score all histories with the same deterministic reader.

Count correct participant pairs, item kinds, complete contacts, missing and extra contacts, final answers and correct throughout. A complete group needs both histories for every starting identity, both branches correct on the two-object diagnostic, including the final question. Count the ceiling under perfect contacts. Do not count a tie as an answer. Save mid-clause numerical state, repeat the suffix in a fresh process and replay in reverse panel order. Require the same choices. Change every later word and perturb hidden labels to check the past and the ordinary trajectory. Ten updates from the step-100 checkpoint must match.

**Prediction**. On the identical electrical holder and the two primary clocks (no gaps and five blanks), my prediction is that separating the branches prevents the specific lost-participant error, gives at least 28 of 32 complete groups on both clocks and improves the worse clock over crossed by at least eight groups on two of three electrical fits. I expect failures mainly in identifying the action, and at least one GRU fit to recover the people too. A capacity claim needs an advantage over compact and full as well.

**Decision**. A useful structural result needs on every electrical fit ≥28/32 groups correct throughout on each primary clock, with ≥31 familiar, no hidden complete group, no more than one group lost to full on familiar wording, ≥8 more groups than crossed and ≥4 more than compact and full on the respective worse clock. Check that within agrees to within four groups of private on the worse clock. If only the signal improves, report that narrower result separately. A specific participant benefit requires at least 100 fewer person errors on the two primary clocks combined than crossed and no increase in item errors or new extra contacts in every seed. Measured benefits shared with the GRU support the assignment, not a unique electrical advantage. The nine-blank clock is diagnostic. No revision without a new entry. CPU only, no spend, ≥17 GiB free. Stop on mismatch, nonfinite learning or budget limits. No downloads, contact with a real device or changes to the writer.

## Reproduction

In this directory run `python -I -B flybind_run.py ROOT 1 check`. Follow with `python -I -B flybind_run.py ROOT 1 fit rc private` and the identical command with `repeat` in place of `fit`. Repeat for `crossed`, `within` and `compact`, both `rc` and `gru` and all three seeds. Refer to the FLYTALER and FLYGAP commands for the frozen parents. `python -I -B flybind_exam.py ROOT 1 private exam` then `replay` scores the indicated readers on the holders. Also use `full` for this pair of commands. The matched comparison of readers crosses each with both holders, with the cross of electrical reader and GRU holder only a diagnostic. Check the exported results with `python -I -B test_flybind_public.py --public`.

## Verification notes

All three starts passed matched parameter counts, fixed routing, identical initial parameters across the divided controls, GRU parity, future changes, cold restart and gradient checks. The two main schedules have 122 and 192 ticks and 96 streams per batch. The long test has 248 ticks. In the public exporter, read the earlier replay record before indexing its digest. Otherwise an isolated invocation lacks that digest. The first public recount also applied the equal-input check for the hidden control to the examiner who gets the true contacts. The corrected assertion applies to both real readers with both holders, including the exchanged branch. Examiner contacts in the hidden case must reproduce the same perfect-input comparison as in the corresponding visible case. The learned policies and criteria remain frozen. [Recount](test_flybind_public.py).

## First split • snapshot 101

Thirteen of 24 new fits and three of 15 suites. Compare the seed-one readers on the same frozen electrical holder. [Public results](metrics/flybind_panels_001.csv). The two item scores here use two orientations of that holder. They do not show that one owner can ask about both items without returning to the starting state.

| Reader | Test | Person pairs | Correct kind | Extra signals | All groups |
| --- | --- | ---: | ---: | ---: | ---: |
| Original RC | Standard | 4,608 | 4,608 | 0 | 32 |
| Split RC | Standard | 4,608 | 3,936 | 0 | 3 |
| Original RC | Spaced | 4,414 | 4,584 | 1,842 | 14 |
| Split RC | Spaced | 4,608 | 3,006 | 48 | 0 |
| Original GRU | Spaced | 4,608 | 3,678 | 24 | 0 |
| Split GRU | Spaced | 0 | 4,584 | 0 | 0 |

Each main schedule has 4,608 events, 32 groups. Extra signals occur at other instants. Splitting the reader protected people on the first electrical fit but cost too many actions. The split GRU missed the person signal on every exchange including familiar wording. Check the other seeds before attributing this to the branch type. [FLYWORD](FLYWORD.md) keeps the timing fixed.

## All three seeds • snapshot 102

With local slots on the spaced panel the split electrical reader got 0 / 32 / 0 complete groups out of 32. Full got 14 / 0 / 20. Crossed got 22 / 0 / 0. Twenty-four fits and nine suites across holders. The isolated success did not repeat across seeds. The stored people and correct operation must be right together.

## All controls • 24 December

All 15 suites, including the contact examiner and both control readers. Taking the lower of standard and spaced, each out of 32 groups with local slots, the private name channels got **0 / 32 / 0** with an electrical reader versus **0 / 0 / 4** with the GRU. For compact the same scores were 16 / 15 / 6 and 16 / 32 / 2. Within-branch scored 5 / 30 / 0 and 0 / 0 / 0. With the tied holder every tested reader had zero. Only the second electrical fit with slots cleared the per-fit comparison. No design passed across three seeds. [Decision table](metrics/flybind_decision_001.csv).
