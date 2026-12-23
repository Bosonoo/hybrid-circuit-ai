# WISHBONE • should the writer keep an unfinished plan?

[Prediction and decision rules](LEDGER.md) · [Course](wishbone_cases.py) · [New transition](wishbone_cell.py) · [Input verification](wishbone_data.py) · [Fitting](wishbone_fit.py) · [Branches](wishbone_visit.py)

The author once wrote an action before consulting the fact that should have informed that action. Giving it earlier access helped with practised phrasing in [CUEBOOKR](CUEBOOKR.md). Does anticipating a coherent event also help if somebody interrupts, corrects or cancels the request? The first experiment measures how the writer organises evidence and decides whether to respond. It gives **no credit for writing prose or using the screen**. This is work in progress.

## Paired state and computation

Start with the small [BOOKSTAND](BOOKSTAND.md) author's own fixed input contacts, including its 131-term lexicon, existing clause boundaries and three learned distributions. Keep the learned evidence paths frozen. A fresh 32-value sequence of currents reads the message pieces in order. Only the human examiner knows which turn is an actual correction. For every turn the model distributes weight between holding, admitting and clearing. A bank of 393 values mixes the previous bank and current evidence. An active level mixes the same way. Nothing clears a fact simply because time passed or somebody asked a question.

From these values, a 128-value electrical intention proposes an event. Its candidate voltage combines the current local signal, the preceding intention and the evidence. A learned conductance controls how much the intention can change. It influences the three forecasts of job, workable object and effect through a zero-start projection. A separate output on local activity, intention and active level picks quiet, ordinary reply or story. This remains one recurrent computation at each message. Three role labels, the revision decision, response type, and interleaved rehearsal all provide extra help during fitting. An active flag and the three supplied role channels are explicit structure. The preparation code reuses identical sensory computations for efficiency. No case index, target term, cue label or earlier transcript is available to the policy.

* `carry` returns the earlier proposed state on the next message. `renew` replaces that single path with the same-width projection of the previously retained evidence. Both compute the projection, both have the same state allocation and initial weights. This is the principal comparison. A parameter with no effect on the loss can still be charged to the forward budget.
* `bag` sorts the **local** word pieces. The frozen factual reader still sees the original sequence. `gru` uses a size-matched GRU for the local message, with the same evidence, planning mechanism and exposed data. This comparison does not replace the whole writer with a GRU.
* After an unrelated question, fork the exact same state into story, job, device and signal requests. Separately erase, copy without change, or exchange only the proposed intention with another history. Compare the regenerated state with a file restored in a new process. A change matching an opposing donor requires distinct original and donor targets. The donor can differ in interruption wording. Treat this as a necessity or sensitivity check, not evidence that an implicit plan is required.

## Denominators

Use all 24 earlier withheld worlds × 4 assignments × 2 account phrasings × 4 editorial conditions for each of three editorial vocabularies. The four-way group requires a genuine replacement, keeping the original through a hypothetical, ignoring a different story, and withdrawing. No valid answers, role or response cues are injected at test time. Hold all 2,304 histories including errors at initial deposit. Branches and repeated worlds are correlated. Report active and quiet tests separately against [PENRESTR](PENRESTR.md). Exact scoring conventions are in the registration. The ultimate causal test is whether the intended action, tool and later consequence change together during free writing. That is a separate experiment.

## Reproduction from matching private parents

Use the same isolated CPU environment as the earlier writer and set `CIRCUIT_V2_HOME` to the private root. Prior standalone small package and PENRESTR receipts are required. Replace ROOT by that root. Each run writes only under its own seed directory. No private weights or live state are published.

```text
python -I -B wishbone_data.py ROOT 1 sample
python -I -B wishbone_data.py ROOT 1 deck
python -I -B wishbone_fit.py ROOT 1 sample
python -I -B wishbone_fit.py ROOT 1 fit
python -I -B wishbone_fit.py ROOT 1 replay
python -I -B wishbone_visit.py ROOT 1 probe
python -I -B wishbone_visit.py ROOT 1 exam
python -I -B wishbone_visit.py ROOT 1 again
```

Run independently for 2 and 3. Adam 0.004 with global norm clip one, 1,024 updates × 32 four-turn histories and a further 32 single-message rehearsals per update. Delay is measured in incoming messages. This first study has neither elapsed clock time nor the writer's outgoing words feeding back during the interruption.

## First replayed result

There were 384 histories per panel. A group requires all four variants of a history including a correction, a hypothetical, an unrelated report and withdrawal. The three sets of revision phrases are crossed with two forms of the initial account. The newest set also changes the follow-up questions. The six panels reuse 24 worlds with four assignments each.

| First fit, all four revisions right out of 96 | Practised revision | Earlier challenge | New revision and questions |
|---|---:|---:|---:|
| Kept intention, usual account | 85 | 9 | 3 |
| Recomputed intention, usual account | 87 | 10 | 0 |
| Kept intention, reworded account | 0 | 0 | 0 |
| Recomputed intention, reworded account | 0 | 0 | 0 |

That is **97/576 either way**. Sorting the local contacts got 70, and the small GRU control got 10. The first clean success already includes hand-coded clause boundaries, explicit channels and several auxiliary teaching targets. It does not earn credit for a typed sentence.

The first failure on the hardest wording came well before the interruption. The complete first-turn score for the persistent treatment fell from 384 to zero on each reworded panel. This criterion includes how to update and whether to speak as well as the facts. With familiar initial wording, the same reader passed 374, 230 and 256 of 384 revision turns. After a cancellation, it proposed at least one unwanted reply to the four requests 0, 32 and 2 times out of 96 respectively. Count raw replies even when an earlier decision already failed.

Earlier tasks regressed too. On active three-turn trials the reader fell from 1,673 to 1,432 of 2,592. It made 152 previously correct quiet trials wrong on the same task despite 209 repairs. All four treatments failed the earlier-skill and quiet checks. The overall numbers provide no basis for replacing the old controller. This is the **first** fit.

[Seed decisions](metrics/wishbone_decision_01.csv) · [Cases by panel and intervention](metrics/wishbone_panels_01.csv) · [Prior skills](metrics/wishbone_earlier_01.csv) · [Comparison](metrics/wishbone_difference_01.csv). Use `python -I -B wishbone_scores.py` with the local evidence and `python -I -B test_wishbone_public.py --public` with only these public files.

## Second seed

The same order of treatments got 91/90/55/196 complete groups of 576. The recurrent control improved from last place to first. It completed 332/384 opening turns with unfamiliar accounts and familiar revision frames. The persistent circuit got 44, with all three role predictions right in 172. This separates a wrong action on the first turn from missing content. Every second fit failed both prior-skill tests. Results remain preliminary until the third independent training and replay.

## Three seeds complete

Out of 576 groups each, retaining a proposal got **97/91/126**, recomputing got 97/90/89, sorting the contacts got 70/55/66 and the small recurrent control got 10/196/113. The benefit of 34 groups in the last seed on unfamiliar opening language with familiar revisions did not repeat. On harder revisions the persistent path got only 12/0/0 of 384 groups. Every one of the twelve fits failed both the earlier-skill and safety requirements. Exact training restart, output replay and all 27,648 intervention histories are included in the public test. Do not add the intervention histories to the number of independent problems.
