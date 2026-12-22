# Does this sound like something I wrote?

The [earlier page test](MARGINALIA.md) can reproduce some cases of a writer recovering the name it chose. The [confidence intervention](WATERLINE.md) found inconsistent effects. Can a little information about **the writer's own prior output** tell it when looking would actually help?

[Register](LEDGER.md) · [Electrical contacts](byheart_cell.py) · [Reconstruction and outcomes](byheart_measure.py) · [Audit and results](byheart_scores.py) · [Checks](test_byheart.py)

## A specific hypothesis

A provisional reply may be very confident yet feel unfamiliar. Here “familiar” means that a projection of its first predicted piece points toward the running trace of previous emissions. The trace holds neither a list of words nor any page coordinates. For each generated vocabulary piece through the last completed reply, update

```text
h(t) = 0.96 h(t−1) + 0.04 b(piece)
familiarity = dot(h, b(next)) / (length(h) × 8)
```

The vector b is 64 signs, fixed per piece by an array of random ±1, generator seed 6630107. The start of a new history clears h. The writer updates it on every emitted piece including those in acknowledgements, with no signal for name, position or role. Hold on owner and stop contacts. Use zero for a proposed stop or an empty trace. The current test reconstructs this from **already completed histories**. The only input from the forthcoming direct response is the first ordinary greedy choice or stop. Later observations cannot affect this choice. An actual deployed mechanism would use that same internal choice just before emission. It could be changed after looking.

Train one inspection current per frozen writer. Inputs are the previous signed request contacts, peak, gap, stop, collision probability and entropy, plus familiarity and its products with the seven. Fit a ridge regression with penalty one, practice-only standardization, free intercept and threshold zero. Target is the measured own-page exact score less the direct exact score, less 0.10 per inspection. Controls retain all seven original features. Replace the new input and products either with a permuted reading of sign codes (seed 6630108, original write table preserved) or with peak and its products. The earlier seven alone must reproduce the earlier fit and choices. Exchange only h across two draws of a single history at test. The page and ensuing words are those of the original writer. A sham restores the same h.

## Evidence

Each set of 336 observations contains 48 beginnings with seven questions each. Use name and sentence panels for practice and word and begin for evaluation. The test set is disjoint from this fit and was seen by the researchers in past studies. These observations reuse twelve prompts per panel and two samples. The count of independent formulations is small. Preserve invalid starts.

The primary 192 ask about a name at once or after an interruption, request an explicit continuation or invite another sentence. A strict repair requires two valid different opening names, failed direct and blank, correct answer with the writer's own page, and a switch to the other writer's name with the exchanged page. Control the expected gain of a random check at the actual rate separately per panel and question. Compare familiarity between strict opportunities and already correct answers with that same question. Ties earn half. Compare the same pairs by peak. Counts of such pairs must never be interpreted as counts of people, requests or independent trials.

The [registered gate](LEDGER.md) requires both discrimination and useful choices, including a gain in overall utility and no new obsolete or imagined answer. The published `utility10` is ten times the number correct minus the number of inspections. The total includes questions about an imagined change, actual change or item. Earlier gates on direct or intentional access still stand.

This exercise recombines alternative replies from the same saved state. It cannot demonstrate a hand opening an editor, correct timing during a response or independently finding a passage. The original actual page, blank and exchanged interventions and their restart receipts are checked separately. No stored text goes to the public tables.

```powershell
python -I -B test_byheart.py
python -I -B byheart_scores.py
python -I -B byheart_scores.py
```

Use `CIRCUIT_V2_HOME` for the private data root. The last digest covers all exported tables. Repeating the computation checks decisions, traces and earlier measurement sources.

## When checking made a correct answer worse

[Earlier decisions](metrics/byheart_decisions_01.csv) · [First failures](metrics/faultline_total_01.csv) · [Same decisions after returning control](metrics/byheartr_summary_01.csv) · [Tests](test_faultline.py)

Each entry gives results for seeds 1, 2 and 3 in that order. The primary set has 192 answers per fit. The “earlier” method has seven signals. “Trace” adds the 64-value trace. “Every time” forces a look, including when it is a bad idea.

| Writer | Without a page | Earlier | Trace | Every time | Earlier with release | Trace with release | Every time with release |
|---|---|---|---|---|---|---|---|
| Small electrical | 77, 61, 71 | 84, 61, 72 | 84, 61, 72 | 92, 71, 78 | 84, 61, 72 | 84, 61, 72 | 92, 71, 78 |
| Small GRU | 33, 47, 16 | 41, 50, 17 | 41, 51, 18 | 49, 60, 26 | 41, 50, 17 | 41, 51, 18 | 49, 60, 26 |
| 52M electrical | 132, 170, 166 | 130, 161, 170 | 130, 153, 170 | 101, 145, 162 | 131, 161, 170 | 134, 153, 170 | 131, 145, 161 |

[FAULTLINE](faultline_scores.py) scores the first failure in the original replies. Compulsory access repaired 18, 11, 13 and spoiled 3, 1, 6 for the small circuit. For the GRU it repaired 16, 13, 10 and spoiled none. The 52M writer repaired 2, 3, 11 but spoiled 33, 28, 15. Of these 76, **47 replies still gave exactly the right name and then ended**. That accounted for 38 ordinary invitations and nine explicit continuations. In the other 29 the first piece differed already. On seven of the twelve strict large repairs the opening piece differed from the direct answer. All seven occurred in seed three. The two predictions for the first failure analysis held. The errors varied markedly by writer.

[BYHEARTR](byheartr_scores.py) reuses the frozen coefficients, pre-view signals, own and exchanged outcomes from [the spelling release intervention](ENDMARK.md). All 21,168 decisions were paired across the seven methods. The script checks the original choices, source configuration, unassisted and blank answers, input and activation identities before scoring. No new selection fit. The same decision to look can now produce a different answer.

The revision recovered 21 of the 47 formerly truncated replies when forced to look. All were on the first large seed. The registered prediction of 20 or more held. The prediction that two large writers would benefit from required inspection on continuations **failed on all three**. Combining explicit and ordinary invitations, forced 41, 59, 72 versus 42, 84, 82 without the page, each out of 96. The 52M trace, after release, scored 457 out of 576 on all four primary question types, behind 462 with the earlier choice and 468 without a page. This includes one actor where the trace scored 134 against 132 directly. No version of the trace met the full gate for any writer. Across all 336 questions per large fit, the revised trace introduced an old answer in 4, 37, 20 cases where it was absent directly. Beneficial access must include resisting superseded text.

The ranking prediction in the original trace study was numerically correct for the first two large fits. A score of .500 on both is chance against the comparison of .391 and .455. The third fit was .800 versus .962. The predicted failure to qualify held both times. An early fault test stub lacked the required blocked-token counter. Fixing the stub left the scored replies and scoring function unchanged. The four checks pass.

```powershell
& $py -I -B test_faultline.py
& $py -I -B faultline_scores.py
& $py -I -B byheartr_scores.py
```

The 25 original choice files, 13 failure files and 16 revised choice files all repeated exactly. Run the original choice export first. All these conditions reuse the same openings. [PAGEBREAK](PAGEBREAK.md) separately measures what happens when the writer has to reach Files and type the continuation.
