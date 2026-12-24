# FLYTALER • change the practice, keep the circuit

Frozen 2026-12-24 11:38:39 UTC. A single revision of the word curriculum in [FLYTALE](FLYTALE.md). The electrical reader in each of the first two seeds produced every familiar event correctly. It reported the participants on every reworded event and only 2,664 of 6,912 correct complete events per fit. Both gave 110 of 576 right answers, zero complete groups. The crossed GRU reader, on the same frozen electrical state transition, recovered every reworded event. Neither handled the interrupted word stream. The second comparison was available on the electrical holder before registration. All portions of the original contract remain on record.

## One two-factor intervention

Hold the number of people, locally supplied name contacts, timings of all full stops, contact labels, weights at initialisation, batches, steps, loss, clipping, stream order, names and actual events fixed. Reuse the original readers for baseline, then compare **clause practice**, **pause practice** and **both** with the same contact supervision. No architectural change.

- Clause practice. With probability one half among two-clause events, use “Ada and Leo kept coats and traded bags” in place of “Ada and Leo traded bags but kept coats”, with the same nouns moved into the appropriate positions. Counterbalance which item moves. The extra “and” is already in the vocabulary. Still hold out the version using “but” after the retained object and the long-form use of “swapped”. This is a near transfer test because the general order is now practised.
- Pause practice. Move the existing 0–2 blank ticks before each statement or question to randomly chosen positions **inside** that same sentence. Do not change the length, statement boundaries at stops, spelling, number of blank samples, content, feedback or target at any time. Draw the two factors independently and identically across arms. The old reader was never taught pauses inside words' surrounding clauses. The original test adds five blank ticks within long statements, including three in one gap.
- Use the exact old 768 updates of 32 three-trade accounts per seed per reader. Check the exposure every update. CPU, one thread per process. Seeds 1–3, both 2,310-parameter electrical and 2,274-parameter GRU readers as before. Score each with its corresponding frozen 30-value store/pair holder. Cross the readers with the other holder for attribution. The diagnostic crossed scores have only one reader and one holder in each run. Do not treat the earlier matched GRU as a separate reasoning stage. Deploy hard levels in all four settings. Retain the old perfect and soft comparisons in the original tables. Check the step-100 restart, the next ten updates, future perturbation, mid-sentence restore and reverse-order replay. No fitting to the held task, no cost, no real device. Stop on a nonfinite result, exposure mismatch or unreproduced parent. Keep the 17 GiB floor.

## Decision

Repeat all eight old panels, including the original held clauses, five intra-sentence blanks, 96 events, last-event opposites and their order-blind control. Same group score, 40/48 or better on **each** of the first five panels, no more than two lost groups to pauses, ≥32/48 long, ≥20/24 paired and ≥16 more than order-blind, ≥99% exact event signals and ≥95% histories with no spurious signals on each of the first five. Require no loss greater than two familiar or contrast groups relative to the old reader. Compare against the old hard and crossed rows for wording and pause effects on the same histories. Require +16 groups in each intended contrast against both single-factor alternatives missing that experience (order on combined wording, pause on pause). Report any ceiling effect as such.

A new set of 24 groups with 12 events, six starts and both possible last outcomes (288 answers) uses fresh histories. Test both clause orders interleaved, the alternate verb in the long wording, the held question, same histories with blanks and a canonical last-bag control. Force a held participant pair at the last change. Insert five pauses on every statement of the interrupted set, before different words than in the original panel, up to three in a row, also pause the question. At least 20/24 whole groups on each genuine paired condition and ≥16 more than the corresponding blinded condition, ≤2 groups lost to pauses. Keep the practice-only gate and the new transfer gate separate. Count holders with incorrect intermediate states even when the final owner is right. Every seed must pass independently before adoption. No credit for improved fluency, open questions, measured neuroanatomy or independent discovery of the event labels.

Prediction. Practising clause order will recover at least 32 combined groups for the electrical reader on each seed. Practising pauses alone will help the old pause panel by at least 16. I expect the two together to beat each alone on its missing type in the electrical reader, yet still miss at least one fresh paused gate. The GRU already reading some of the order cases may leave little incremental gain. A frozen holder failing with perfect contacts limits any end-to-end score. Keep [FLYFIRST](FLYFIRST.md) as a timing diagnosis on those same holders. A good score alone cannot show that a repeated clock or the two-part node is necessary.

## Reproduction

Use the single-thread CPU setup in [FLYTALE](FLYTALE.md) with all six parent reader fits. From the V2 directory run `python -I -B flytaler_run.py ROOT i check` and `python -I -B flytaler_exam.py ROOT i check` for i in 1–3. Use `python -I -B flytaler_run.py ROOT i R C fit` then `repeat` for R in `rc gru`, C in `order gaps joint`. Use `python -I -B flytaler_exam.py ROOT i A C exam` then `replay` for each A in `slots tied`, C in `plain order gaps joint` after the same parent holder has completed FLYTALE. Read public source rows in FLYTALE before `python -I -B flytaler_scores.py`. `python -I -B test_flytaler_public.py --public` checks the eventual published results. Existing `plain` rows on the eight unchanged panels are reused with `earlier=1`. No baseline credit for refitting the reader. New courses and new panels always run forward and replay.

For the fresh tests each account uses both "swapped ... but kept ..." and "kept ... but swapped ...". On the final exchange, the two opposite versions differ in exactly two tokens. For each opening assignment, `blind` and `hidden` make both versions identical by using the same last sentence in each twin. `fresh` and `blind` keep ordinary timing while `broken` and `hidden` introduce three gaps per sentence including the question. There are five extra blank samples per sentence, 70 per account. The reader never sees an event label. `order`, `gaps`, `duo` and `delay` in effects report order vs original, gaps vs original, joint vs gaps and joint vs order. `factor` requires all four improvements of ≥16. `relative` checks the joint improvement against the original and against the single-factor course where that practice is absent. These diagnose the two factors separately from the behavioural tests. Checks passed for all seeds, including exact matching of the untouched first training step.

## Terminology and scope at registration

The lead's 2,664/6,912 and 110/576 refer specifically to the **combined** rewording with “swapped”. On the order-only test (`reword`), the first two readers gave 5,210 and 2,664 exact signals, then 230 and 110 answers respectively. Neither completed a group on either. Only the combined panel and original pause panel enter the two factor improvement tests. All others keep the original criteria. The words for the six people are fixed across training and test, with identities cycling at test. This is functional routing in a small controlled grammar. No personal names from chats enter the experiment.

## First training receipts • snapshot 99

[Exposure](metrics/flytaler_exposure_001.csv). All three new first-seed electrical readers received 1,149,056 samples with the same direct targets. The order-only and combined courses changed 12,349 clauses. The pause-only and combined courses moved 123,065 blanks. All three restored update 100 and repeated the next ten exactly. This counts training opportunities only. No scored comparison in this snapshot.

## First two electrical readers • snapshot 100

[Decisions](metrics/flytaler_decision_001.csv) and [first comparisons of practice factors](metrics/flytaler_effects_001.csv). All 18 new training sessions replayed the ten updates after 100. Fourteen of the 24 holder/course exams had full reverse-order replay at this cutoff. The two electrical fits with both changes each completed all 48 familiar groups, 47 of 48 long groups and 24 of 24 opposed groups.

| Electrical reader and holder, complete groups | Combined wording of 48 | Internal gaps of 48 | Fresh of 24 | Fresh with gaps of 24 |
| --- | ---: | ---: | ---: | ---: |
| 1, original | 0 | 0 | 0 | 0 |
| 1, order alone | 0 | 0 | 5 | 24 |
| 1, gaps alone | 0 | 48 | 0 | 24 |
| 1, both | 48 | 17 | 24 | 0 |
| 2, original | 0 | 0 | 0 | 0 |
| 2, order alone | 0 | 0 | 0 | 0 |
| 2, gaps alone | 0 | 48 | 0 | 0 |
| 2, both | 0 | 48 | 0 | 24 |

My prediction about clause practice alone was wrong on both. The apparent success of the joint intervention in seed one reversed in two. On the fresh delayed deck the second joint fit got every final answer and every earlier person check right yet only 2,928 of 3,456 complete event contacts. The first got all event kinds, 2,630 person pairs, 133 of 288 final answers and 108 right throughout. The factors interact with word order. The original isolated scores and the counterbalanced cases remain failures. [FLYORIGIN](FLYORIGIN.md) counts changed owners, [FLYGAP](FLYGAP.md) tests waiting, and [FLYLINING](FLYLINING.md) tests why incorrect contacts can be compatible with correct answers.

## All courses • snapshot 101

All 24 suites have both exam and reverse-order replay. None passed the entire rule. In the third seed, the electrical holder and reader with both changes got 48/48 familiar, 48/48 contrast, 17/48 reworded, 17/48 combined, 17/48 paused, 45/48 long, 24/24 last-event opposites, 0/24 canonical order, 18/24 fresh and 13/24 fresh with interruptions. On combined wording every one of the 6,912 event kinds was right, with 248 misses on who did it, and 330/576 correct final answers. The three corresponding fresh results are 24 / 0 / 18 and the interrupted ones 0 / 24 / 13. Perfect kind can coincide with failure to place the update. See [decisions](metrics/flytaler_decision_001.csv), [word-level comparisons](FLYLINING.md) and the [separated reader](FLYBIND.md).
