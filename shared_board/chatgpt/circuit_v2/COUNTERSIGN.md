# Can the writer hear a conflict before it looks?

[Question and frozen tests](LEDGER.md) · [Earlier decision](TOLLGATE.md) · [Comparison](countersign.py) · [Recount](countersign_scores.py) · [What was said](DYE.md)

A writer chooses a case for a violin. It learns what happened to the cases. Now it must decide whether to consult the record of its choice. A strong answer can be wrong. Does a disagreement with an earlier commitment tell the writer when checking would pay?

## What the selector can use

Replay [GIFTBOX](GIFTBOX.md) branches after a successful restart check. Keep a 32-current imprint of the actual submitted spelling. Each piece has 32 fixed random signs from PCG64 seed 819703. The first piece contributes half its signs, the second a quarter, and so on. Take the cosine of that trace with the first piece the direct branch would emit, using stop if it ended immediately. Never use later pieces. This is an offline reconstruction from the two records, before any view. No gaze or hand policy gets credit here.

The base uses TOLLGATE's seven currents. Add the cosine alone, then also its seven products with the base currents. The latter fit has 15 inputs plus an intercept. For the same capacity control reassign the training traces among openings in the same family with a fixed derangement per seed. Test the main fit with a zero cosine and with the other draw's imprint. Each test question and opening family are both excluded from the corresponding lesson. Fit eight ridge regressions per arm, seed, course and parent on **free** histories. Use them unchanged for supplied colours. Check that the seven-input comparator reproduces the independent TOLLGATE scores and every threshold decision.

Within each original request, question and wording there are eight histories. Compare the accepted set with the expected gain of the same number of random checks. Also calculate how many additional repairs would be possible with those counts if the examiner knew every outcome. A second upper bound allows the examiner to change the counts. Neither control can select an action during use.

The gate requires at least two added net answers per hundred over the strongest of seven inputs, shuffled training, inherited, never and always. Charge a tenth of an answer per view. Require at least two extra correct answers over same-count random, at least two net answers over erased trace, at least twelve changed decisions, no extra stale replies over inherited and no loss of complete visits against inherited or direct. See `countersign_tests` for each decision and `countersign_choices` for the underlying votes.

## First thirteen free configurations

No pass. In the first paired 52M fit the interaction rule looked 569 times in 576 forks. It repaired 109 answers and spoiled none for the first colour. For the current case the counts were 38 and 38. For the destination they were 2 and 82. That leaves 302 exact replies and zero complete visits. In the 72 groups only two had both different consequences and different decisions among their eight forks. Other questions often need a conclusion based on what was seen.

## Replay

Run from this directory with the private GIFTBOX records identified by `report.DATA`. The small electrical and residual GRU parents have matched practice. The larger electrical parent has different practice and capacity. Use seeds 1–3 and the ordinary and paired courses. A branch, a whole visit and an independent start are different units.

```powershell
python -I -B test_countersign.py
python -I -B countersign_scores.py
```

The result files contain numerical traces, digests, controls and scores. Text, fitted vectors and model files stay private.
