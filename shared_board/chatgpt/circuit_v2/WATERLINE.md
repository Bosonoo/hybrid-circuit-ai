# WATERLINE • what causes a writer to look back?

The [earlier simulator](INKWELL.md) can show a lookup repairing a particular answer. The [page test](MARGINALIA.md) also produced two distinct drafts under one request that each benefited. The next question concerns the decision to check. Does the writer ask for its draft more often when its initial prediction is uncertain? The earlier matched [TWINLIGHT](TWINLIGHT.md) cases already suggest caution.

See the [registration](LEDGER.md), [frozen probe](waterline.py), [tests](test_waterline.py) and [tables](waterline_scores.py). These are controlled interventions on a saved writer in a simulated reading task. No new language training, desktop movement, external documents or subjective claims.

## Change confidence alone

Recreate the two draws from each of the twelve held requests in each of the two panels. Match the opening, the state before the question, the state after it and the seven earlier inputs to the learned decision. Repeat for all seven branches. This gives 336 measurements per fit with 48 different starts. Use the same small circuit, small GRU and larger circuit authors and seeds 1 through 3. They differ in their prior training as well as size. Retain failures and repeated draws.

Before any page pixels are available, make a separate copy of the first predicted piece's logits. Multiply that copy by 0.50, 0.75, 1, 1.50 or 2, including stop. Apply the original vocabulary mask. Only the decision receives the resulting peak, margin, stop probability, sum of squared probabilities and entropy. Retain its two learned wording contacts. The winner must stay identical at every strength. The peak cannot fall and entropy cannot rise as the distribution sharpens. Match the original voltage within 1e-9 at 1. Neither the writer nor the actual spelling path receives the changed logits. The decision selects the same writer's observed own-page or direct result. Repeat the scoring for the [release change](ENDMARK.md) where that result has also been recorded.

A change between the extremes counts as forward if a less certain signal gets a look and a more certain signal does not. Count the reverse, changes along the way, the unmodified choice, exact answer, repairs and newly introduced errors. A switched outcome is a diagnostic of a learned contact. It does not show that a person would feel uncertain.

## Fixed decision

On the request to continue without a name hint, require at least 4 changed decisions among the 48 starts and at least three quarters forward. Also require at the unmodified setting at least two more right than denial and two more than the expected number from randomly distributing the same count of looks within each panel. Compare with always looking. Require two repairs that also follow a valid different name from an exchanged page and a positive advantage over denial after charging 0.10 per look. The known successful pair in the last large writer was identified in advance. Count its lookups separately. It cannot determine the outcome.

Reproduce [MARGINALIA](MARGINALIA.md) first. Run each step in a separate process from this folder with the same private data root. Substitute `barebriefbase`, `bareequalres` and `onceballadlarge` and all three seeds. Raw logits, drafts and trained weights stay private. Review `metrics/waterline_*` and the dated ledger for completeness at each cutoff.

```powershell
& $py -I -B test_waterline.py
& $py -I -B waterline.py $h onceballadlarge 3 probe
& $py -I -B waterline.py $h onceballadlarge 3 restart
& $py -I -B waterline_scores.py
```

## Results with all nine replays

The output piece stayed fixed while the confidence contacts changed. Each triplet below is in seed order, over 48 continuations each. The 48 attempts reuse 24 opening prompts. Neither the seeds nor the five confidence levels add new wording families.

| Writer | Visits at half strength | Visits at double strength | Switched toward uncertainty | Switched toward confidence | Correct at original setting vs denied |
| --- | --- | --- | --- | --- | --- |
| Smaller circuit | 0 / 0 / 1 | 37 / 12 / 1 | 0 / 0 / 1 | 37 / 12 / 1 | 8 / 7 / 12 vs 4 / 7 / 12 |
| Small residual GRU | 0 / 14 / 48 | 30 / 3 / 15 | 0 / 14 / 33 | 30 / 3 / 0 | 4 / 5 / 1 vs 0 / 5 / 0 |
| Larger circuit | 1 / 20 / 0 | 13 / 1 / 3 | 1 / 20 / 0 | 13 / 1 / 3 | 31 / 33 / 41 vs 33 / 42 / 38 |

Changing the decision contacts moved 169/432 choices between the endpoints, 69 in the predicted direction for useful uncertainty and 100 the other way. The counts include both directions even for fits with the same total number of inspections. The decision also reversed partway along the scale in 52 cases. This rules out one simple monotonic rule shared by these writers.

The larger second fit and GRU fits 2 and 3 passed the direction requirement. None of these reached the benefit threshold. Only larger fit 3 passed the benefit test. It had just three endpoint switches, all going toward the more confident contact. Both earlier weaver drafts lost their lookups at low confidence. At twice the original strength only the first lookup closed. I was wrong that both would close. None of the nine passed both requirements with either spelling release setting. See [the event counts](metrics/waterline_events_01.csv) and [decisions](metrics/waterline_results_01.csv).
