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
