# Which way did the request mean?

[Registration](LEDGER.md) · [Cases](switchyard_cases.py) · [SWITCHYARD](SWITCHYARD.md) · [Intervention](transpose_run.py) · [Scorer](transpose_scores.py)

A sentence lists three different destinations. One reading requests them in order and another asks for the opposite trip. Does the last of six rows keep a direction that one can apply to a different list? A good score on restoring all six could equally well be a whole answer travelling intact.

## Intervention

Restore each verified 52M circuit, 5M circuit or small matched residual GRU, frozen after the paired wiring study. Read every screen in both new directions. Require the exact original choices, the decisions with conditional connections bypassed, all nine conditional levels and a hash of the entire language and six-row state. The four outlets see the same frozen source image and language processing in each case. The input variant replaces the contextual 64 values with the next 64 input embedding values.

Keep the first five rows of the receiving state. Exchange only the sixth row (96 values) **after** the text has disappeared. Recompute the learned three by three conductances and decode the three destinations. The current for the traveller and permission is independent of that row by construction. No statement about what would happen with free wiring or learned transfer to a hand follows from their being unchanged. The old pen trials are separate. All exchanges are diagnostic and offline.

| Condition | Sixth row comes from | Expected itinerary |
|---|---|---|
| self | same state | original |
| reverse | same list, opposite instruction | reverse |
| list | reversed listing, same instruction | original |
| cross | reversed listing, opposite instruction | reverse |
| unrelated | another traveller and different list, same instruction | original |
| outside | another traveller and different list, opposite instruction | reverse |
| quiet | same list and direction, opposite permission | original |
| disabled | opposite instruction with all conditional connections bypassed | reverse |

In `cross` the donor’s answer is actually the recipient’s **old** answer. Following the swapped instruction on the recipient’s **own** list must therefore disagree with copying the donor’s full answer. No objective, activation or threshold is fitted here. Each panel counts 48 pairs, both directions required. Half of the pairs repeat the same landmarks in reverse order. The 48 opposite-permission pairs reuse all the routes. Compare all pairs with the more stringent count correct before and after the transplant.

For the direction effect require 24/48 correct pairs after exchange, 18/48 both before and after, and gains of at least 12 over each of the within-row and bypass controls in every seed. For the listing control also require 36 pairs retained under `list`. The different-traveller check is stronger and reported separately. The assistant saw a marked command strip under fixed typography. No arbitrary screen or language claim.

## Replay

[Environment](COMMANDS.md). Use the same private fits as SWITCHYARD. No retraining.

```powershell
foreach ($f in 'balladlarge','briefbase','equalres') {
    foreach ($i in 1,2,3) { & $py -I -B -u transpose_run.py $h $f $i }
}
& $py -I -B -u transpose_scores.py
```

## Result across the frozen fits

Every one of the 6,912 source choices matched the archived state hash and original decision (192 histories, four outlets, nine parents). No missing observations. For positive requests each entry counts 48 pairs. Each entry lists seeds 1, 2 and 3. Paired travel orders require exact locations at both ends. Correct direction and traveller and permission are stricter. The movement mechanism was inactive here.

| Parent and drive | Reverse instruction | Also right before | Include traveller and permission | Same instruction with reversed list | Opposite instruction with reversed list | Opposite from another traveller |
|---|---|---|---|---|---|---|
| 52M live | 30/12/22 | 30/11/22 | 27/9/22 | 30/10/24 | 31/11/23 | 31/11/23 |
| 52M input | 34/36/18 | 34/36/18 | 34/30/18 | 36/36/18 | 34/36/18 | 33/36/18 |
| 5M live | 24/20/24 | 24/20/24 | 24/20/24 | 24/19/24 | 24/19/24 | 24/20/24 |
| 5M input | 34/24/30 | 34/24/30 | 34/24/20 | 36/24/30 | 36/24/30 | 36/24/30 |
| GRU live | 22/36/33 | 22/36/33 | 22/36/29 | 24/36/33 | 24/36/33 | 24/36/32 |
| GRU input | 35/30/30 | 35/30/30 | 35/30/28 | 36/30/30 | 36/30/30 | 35/30/30 |

The sixth row can transfer a direction on these screens. With the connections acting across memories there were 494 correct reverse pairs across the 864 repeated comparisons, 493 also right before exchange, and 466 including traveller and permission. Bypassing gave zero. Keeping those connections within a row gave zero exact reverse pairs. With both the instruction and the listed order reversed, 499 pairs followed the instruction rather than copying the donor's answer. A different traveller's opposite instruction gave 497. Examples reuse the same 48 pairs. This is a mechanism comparison, not a sample of 864 independent requests.

Only the two smaller **input** configurations met the narrower registered direction effect on every seed. None met the stronger listing criterion on every seed. The predicted direction advantage held over within-row and bypass but was insufficient in several fits. The predicted misses with a different traveller occurred, yet the number correct barely changed. Permission was invariant in every exchange by design, including existing errors. No conclusion of specific superiority, general planning or learned permission follows.

[All exchanges](metrics/transpose_items.csv) · [All panels](metrics/transpose_panels.csv) · [Comparisons](metrics/transpose_effects.csv)
