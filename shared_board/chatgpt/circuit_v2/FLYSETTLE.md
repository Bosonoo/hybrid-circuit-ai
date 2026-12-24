# FLYSETTLE • can teaching leave a reusable belief?

Registered 2026-12-24 07:59:48 UTC after [FLYBREAK](FLYBREAK.md). Replacing the activity after each contact with the examiners' record for the predicted holder changed the geometric circuit from 19 / 35 / 12 of 64 complete groups to 64 / 64 / 64. The seven-value layout also reached all 64 that way. Neither diagnostic is eligible in the companion. Test if the **learned transition itself** can move into a state useful for the next exchange. A new experiment on the teaching signal, no change in earlier gates or deployment. The two anatomical files are not required.

## Intervention

Keep the original [FLYSWAP](FLYSWAP.md) stream for every learner. The first event is a cue to a single holder, followed by two true exchanges and one imagined exchange in variable order. Everything must be learned from three-event histories. No practice on the longer lists. The labels already include who holds the notebook after each contact. A label goes only to the loss. No tick receives a private target or post-action output as input.

After the ordinary forward pass, detach the hidden activity reached four ticks after each initial cue in the current batch. For each holder, average across corresponding openings in that same batch. Never borrow another batch's numbers. For a missing opening mask the affected term on **all** courses. Only train against this second target after subsequent contacts. Keep cross-entropy over all original contacts. Compare the mean squared difference per state component with multiplier 2 over unmasked contacts, normalised over full activity range (one for bounded native and shared GRU activities). Four courses.

* **Original** uses zero alignment weight. Reuse verified identical original runs. Where still pending, reproduce under the original deterministic update and check once available.
* **Match** targets the opening activity of the labelled current holder, without adding a new label.
* **Own** targets the detached probability-weighted mean opening, chosen by the learner's present logits (temperature one). Weights for missing openings are omitted then normalised. Training masks are still derived from the labels.
* **Mean** targets the same activity for all holders, the mean of available opening activities. This tests if generic contraction can do as well. It is not a correct content reference.

**At test and deployment the learner only takes the next tick.** No added switch, loss, re-encoding, activity write, table, role target, examiner clock, lookup, extra cycle or hand-coded transfer. Keep original structured identity channels and regular cadence. One 3-tick presentation and a blank are already part of the data, not discovered event boundaries.

## Controls and frozen tests

Use six slots (211 parameters, 7 live values), geometric layout (346, 49), tied GRU (217, 7) and hybrid geometric GRU (358, 49). The last two inherit the same structured contact channels and signal sharing as [FLYFOLD](FLYFOLD.md). Include unmodified dense GRU5 and GRU49 references on new histories. Same initialisation per architecture, seeds 1–3, 512 × 32 Adam at 0.01 per fit, global clip 1. Measure gradient norms, losses and CPU cost. One thread, no rental, same local 17 GiB floor. Abort invalid, non-finite or unreproducible comparisons. Separate process loads update 100 and checks ten further updates and a live suffix. Repeat every evaluation in reverse order. Report partials as such. No selection of checkpoints.

Use the next 128 shuffled unfamiliar endings, indices 448–575 inclusive. Prefix seed 927109. Same rule as FLYFOLD for the independent 45-event prefix. Use last 21 plus ending and then all 45 plus ending for fresh 24 and 48, the same cases with 8 extra blank ticks before the last contact on 48 and the same 48 with stimulation held **four** ticks instead of three on every subsequent contact. The inserted blanks and changed duration are distinct tests. Keep the old three-transfer, blank, six and 24 panels. Report individual labels, all twelve per group, damaged and repaired groups, first loss, return to correct, held position and the number of collisions. No statistical independence across schedules, orders or repeated roles.

## Gates

Match versus original, separately for slots and geometry, is primary. Require ≥16 additional complete groups at each fresh regular length, ≥12 more than mean at each length, at most 2 groups lost on each earlier three-contact or six-contact test, and ≥96/128 fresh at 24 and 48 per seed for a working improvement. Own is a separate test of whether internal predictions suffice. Apply the same gates. No claim about an electrical advantage unless the electrical arm beats its matched GRU course by ≥12/128 on both lengths for all seeds. A timing claim additionally requires ≥96 of 128 on both schedule variants for each seed. Count regressions alongside successes. A timing miss still blocks general use. I expect improvements on ordinary long groups from match. I doubt all three seeds will reach 96 on both schedule variants. I expect no reliable advantage unique to the geometry. Before using a positive result for writing, check a task with **more than one relevant fact**. Regularising one fact to its cue state could erase another one or the pending intention.

## Reproduction

Use the FLYSWAP CPU environment throughout. `python -I -B flysettle_run.py ROOT i check` passed for each seed. The 256 additional endings are disjoint. The first original optimiser step, unchanged causal prefixes and live suffix, detached targets, missing-opening mask and bounded states checked out. These are compatibility checks only.

Run `python -I -B flysettle_run.py ROOT i arm fit` and `python -I -B flysettle_run.py ROOT i arm repeat`. The arms are slots, local, gru5, gru49, tied and hybrid. Use the last two after their verified FLYFOLD runs. Every arm uses its original verified checkpoint as the unmodified control, so re-running an original fit here is unnecessary. The first four have the relevant FLYSWAP files. The two plain GRUs are additional references only. To export verified results run `python -I -B flysettle_scores.py` and verify `python -I -B test_flysettle_public.py --public`. The group outcomes store six choices for the first order then six for the second, a to f in starting-person order, x for a tie.

## Three compact fits completed • 24 December UTC

The private fit and repeat proofs agreed. A separate recount reconstructed the shuffled endings, labels and all 1,536 predictions per schedule. Complete groups out of 128 below. These are the 7-value compact models. They do **not** use the 18/30 loop.

| Schedule | Original | Match to initial state | Using own probabilities | Generic mean |
|---|---|---|---|---|
| 24 unfamiliar events | 9 / 47 / 0 | 29 / 127 / 82 | 0 / 124 / 65 | 0 / 0 / 9 |
| 48 unfamiliar events | 0 / 5 / 0 | 1 / 116 / 23 | 0 / 97 / 10 | 0 / 0 / 0 |
| 48 plus extra pause | 0 / 5 / 0 | 1 / 116 / 23 | 0 / 97 / 10 | 0 / 0 / 0 |
| 48 with longer stimulation | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The three-event transfer panel stayed 128/128 in every compact fit. Across 48 events, never making a mistake on a single contact improved from 200 / 765 / 26 histories to 423 / 1,506 / 1,054 of 1,536 with the labelled state cost. All three improved at the two regular lengths but the first and third are far below target at 48. The own-prediction alternative damaged seed one. The complete loss of groups at four ticks is enough to reject these as reliable solutions. Zero complete groups does not say every individual answer was wrong.

## Counterexample in the first geometric fit

For this 49-value approximate layout, seed one scored 41 → 18 at 24 and 2 → 0 at 48 events on the fresh groups. Matching the opening repaired seven of the first 128 groups and spoiled 30. On three-event questions it still got all 128. The same cue with extra blank time dropped from all 128 to 41. A result from six aligned voltages and one level cannot be assigned to the wider loop.

## All three original 49-value loops • 24 December UTC

Direct recount of the two matching proofs per course. Same label order as above. No downloaded graph. All three short transfer tests on the geometric fits stayed at 128 of 128 in all four courses.

| Complete groups of 128 | Original | Match | Own | Mean |
|---|---|---|---|---|
| 24 events | 41 / 84 / 29 | 18 / 122 / 27 | 6 / 121 / 30 | 21 / 17 / 107 |
| 48 events | 2 / 15 / 0 | 0 / 67 / 0 | 0 / 62 / 0 | 0 / 0 / 2 |
| Extra pause at 48 | 0 / 14 / 0 | 0 / 66 / 0 | 0 / 63 / 0 | 0 / 0 / 0 |
| Longer exposure at 48 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The first forecast of a positive effect of matching the original activity was correct for the seven-value circuit at the two main lengths. It failed to predict the geometric results. Two of three lost ground at 24. At 48 only the second improved. On seed three a content-independent contraction scored 107 at 24 and only two at 48. It would be misleading to keep only a single length or seed. Histories without a single intervening error out of 1,536 in the 48-event group changed from 576 / 876 / 340 to 238 / 1,238 / 116. Temporal reliability and a preference for this shape both fail. Compare the aligned GRU separately when available.

## Aligned controls complete • 24 December UTC

The GRU with shared inputs solved 128/128 at both new lengths on its first fitted match condition and zero joint groups at either length for seeds 2 and 3. The GRU in the larger geometric arrangement solved all 128 in its second match fit and none on the first and third. These favourable results were also obtained on those same seeds with the own-state control. The sole electrical slot match fit to meet the nominal working score was seed 2, at 127 and 116 groups. Every one of the 24 comparison rows failed the timing test. [All comparisons](metrics/flysettle_decisions_001.csv).
