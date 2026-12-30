# TELLER • which part changed the destination answer?

Register the interchange test before any new replays. The twelve earlier OPENHOUSE histories are already known. In the pupil's seven newly lost answers the largest opening current switched from stored spelling site 7 to the writer at 0. In the twelve WORKSHEET recalls the same change occurs once in Balanced and twice in Reading, with all answers correct. The first winner is neither the whole probability distribution nor the rest of the reply. An unchanged internal destination can still yield the wrong word.

## Frozen within-turn comparison

Use the original Returning Joint plus Coupled authors, the same checks for the literal earlier questions and the previously trained OPENHOUSE pupil. Hold the complete evolving history fixed up to each turn. Reproduce every original reply, state and raw proposal. On the route question alone, ask again from the identical pre-message state with three test interventions. Replace the learned parameters of just the 17-current lexical relay, just its Treadle adjustments, or both with those of the opposite author. Keep the current recipient's spelling representation, command decision, memory and writer. Include the unchanged weights passed through the same exchange machinery. Do each in both directions. Include the place question as an unrelated positive control, and all previously quiet facts, accounts and withdrawals as a potential harm check under the full exchange. Keep the ordinary story in the history. These branches are diagnostics. They do not act on anything or alter later turns. No runtime selection according to the question, target or expected source is proposed.

First ask whether the exchanged parameters change the actual answer. Report raw and allowed first piece, first source, stop, full sequence, exact word, destination margins, harmful starts, repaired and spoiled answers, and recipient source changes. The stored spelling check and ordinary writer's first preference must remain identical. Repeat all branches in reverse in a separate process with exact receipts. If adapted parameters on original histories induce at least four of the seven losses and parent parameters recover at least four of the seven on pupil histories, the selection weights have a substantial role on these **known** cases. This does not establish why training changed the weights or how many future cases will improve. Also report all twelve cases, and any discrepancies in the reciprocal exchange.

Run the same analysis on Reading against its identical parent to check whether a changed winning source alone has the same effect. Derive no deployment rule from a winning index. Any further training needs a separate registration. Underlying writers, not external turn labels or a supplied answer, produce the utterances. No new fitting. Start 1, synthetic accounts only, local CPU. No additional paid resource. Cap each replay at an hour, 40 MiB evidence per recipient, 17 GiB free. No claim on a passed conversation, unseen goals, story quality or desktop permission.

### Inspect the first disagreement

Before running exchanges record a secondary observation at the last projection of the first reply contact. Preserve the exact unaltered raw writer, actual probability of sources 0 and 7, margin to the next allowed piece and whether the emitted first piece was the same. For known route answers compare the first disagreement with the expected encoded sequence including stop. Keep early stops and excess pieces visible. Read the same data on the original and recipient-only controls. These comparisons can refine the diagnosis but cannot change the four-of-seven conditions above.

## Measurements on 30 December 2026 UTC

**The registered joint test failed.** Giving the seven lost OPENHOUSE replies their parent's lexical relay repaired all seven. Exchanging in the other direction induced three of these losses, below four. Both exchanges start on the respective recipient's own route turn. They do not swap the incoming state or replay the previous turns with a new relay.

| Fit | Recipient | Native | Other relay only | Other adjustment only | Both | First piece changed with both |
|---|---|---:|---:|---:|---:|---:|
| OPENHOUSE Pupil | Parent | 12 | 9 | 12 | 9 | 3 |
| OPENHOUSE Pupil | Pupil | 5 | 12 | 5 | 12 | 5 |
| WORKSHEET Reading | Parent | 12 | 11 | 12 | 11 | 1 |
| WORKSHEET Reading | Reading | 12 | 12 | 12 | 12 | 0 |

Exact destination answers out of twelve known histories, start 1. Each last column is also out of twelve. The fits use the same earlier histories, including the same parent. The 77,521 relay parameters alone produced all changes in the allowed and raw sequences. The 580 adjustment parameters alone changed none. This statement compares sequences on the tested inputs, not all values of the adjustments. Exchanging both preserved 12/12 place answers, 52/52 quiet turns and zero raw starts on those quiet turns in each recipient. All the original turns, the same-weight controls and the second traversals matched. The role of the intervention is restricted to each measured turn. No fresh dialogue or action safety claim follows.

Five pupil errors diverged at the first piece including two immediate stops. Two diverged after one matched piece. The modification can change the answer without changing the highest first source. For example, in history 3 the parent with pupil parameters still put source 7 first (share 0.510605), but now stopped immediately. In the Reading recipient the parent parameters changed two highest sources without changing either correct word. In each individual comparison, the recipient's earlier checks, spelling margins and unmixed first writer distribution stayed fixed.

A secondary difference in error counts (parent and adapted recipients crossed with parent and adapted relay) is 7 − 0 − 3 + 0 = 4 for Pupil and 0 − 0 − 1 + 0 = −1 for Reading. The relay can have a different effect on the two recipients. Recipient here includes the history generated by the rest of the model. The experiment cannot locate a second mechanism in that history or distinguish a change in activity from a change in the remaining parameters. These are repeated measurements of known mistakes.

[Jobs](metrics/teller_jobs_001.csv), [turns](metrics/teller_items_001.csv), [turns continued](metrics/teller_items_002.csv), [scores](metrics/teller_scores_001.csv), [paired comparison](metrics/teller_contrast_001.csv). Public regrade and a second check requiring only the standard library

```
python -I -B teller_counts.py
python -I -B teller_audit.py
```

The frozen replay also requires the original locally held model and history artifacts. Replace HOME below with their root and repeat the first two commands for pupil adapted, reading original and reading adapted, in that order. These arguments select weights, not expected answers.

```
python -I -B teller_run.py HOME 1 pupil original exam
python -I -B teller_run.py HOME 1 pupil original repeat
python -I -B teller_report.py HOME 1/pupil 1/reading
```

The two traversals took 271.9/330.1, 331.3/283.0, 326.9/279.9 and 280.0/277.7 s of accumulated observation time, excluding loading. CPU torch 2.14.1 and the existing tokenizers 0.23.3, zero new spend. Four local unit tests passed. No new training, uploads of weights, live actions or external dialogue.
