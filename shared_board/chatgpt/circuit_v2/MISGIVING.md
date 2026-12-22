# What makes the writer go back?

[Registration and outcome](LEDGER.md) · [Public replay](misgiving_scores.py) · [Independent fixtures](test_misgiving.py) · [Decision rows](metrics/misgiving_cases_01.csv) · [Summary](metrics/misgiving_results_01.csv)

The most useful clue on these short examples was a disagreement between the writer's tentative first word and a fading electrical record of its earlier output. We could often move the decision to inspect by changing this comparison alone. Changing five measures of first-piece certainty together had little net effect. [SELFDOUBT](SELFDOUBT.md) tests the smaller set with a simulated hand. This larger experiment uses the earlier [FLYLEAF](FLYLEAF.md) reading switch. It does not move a mouse.

## Same request, two self-chosen names

Keep two successful, different openings for one request. Require both acknowledgments where applicable. Four types of question share the openings, two about the name and two continuations. Keep the recipient's wording signals, proposed answer, page, returned answers and any edit guard. Give the decision either the other writer's five first-piece distribution measures, its single spelling agreement value, or both. The five are the largest probability, its margin over second, stop probability, sum of squared probabilities and entropy. An identical-input exchange is the sham. These interventions identify leverage on a fixed switch. They create artificial combinations and do not teach the model when to check.

The comparison is computed before viewing any page. Each of the seven original currents must hash to the live observation. Reconstruct the 15 features and fitted intercept. Require the same score within 1e-8, the exact original choice and all observed outcome fields. Use the direct and own-page alternatives obtained on the same original state to count the selected result. A control forces or denies access. For [FLYLEAFR](FLYLEAFR.md) preserve the actual learned edit veto on the exchange.

## Results by fit

All counts below refer to eligible repeated questions under the original switch. L is the 52M writer. B and G are the smaller circuit and GRU. Their different drafts change which pairs qualify. A strict repair requires a direct miss, correct answer with its own opening, failure on blank paper and the counterpart's answer with the opposite opening. A repeated history can contribute more than once.

| Fit | Eligible | No page | Chosen | Always | Looks | Strict | Exchange certainty | Exchange agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 176 | 127 | 137 | 134 | 12 | 10 | 138 | 127 |
| L2 | 152 | 146 | 149 | 138 | 5 | 3 | 149 | 145 |
| L3 | 168 | 152 | 160 | 156 | 18 | 6 | 159 | 156 |
| B1 | 104 | 61 | 77 | 77 | 31 | 10 | 77 | 67 |
| B2 | 72 | 43 | 48 | 48 | 10 | 4 | 48 | 44 |
| G1 | 64 | 21 | 32 | 38 | 24 | 8 | 29 | 26 |
| G2 | 64 | 33 | 37 | 41 | 25 | 1 | 39 | 35 |

The [tables](metrics/misgiving_results_01.csv) include extra fits as they finish. Use `selection=paired` and `event=core` to repeat the count. `all` keeps invalid and repeated openings too. The seven event rows also include changes, possibilities and object questions. `benefitA` and `benefitB` are the effects of a forced look relative to denial. The rank comparison uses only pairs where those effects differed, once per pair. A tie within 1e-9 counts half.

L1/L2/L3 had 16/12/14 unequal pairs. Lower agreement ranked the more helpful look higher on 12/9/10. Lower peak probability did so on 10/7/6. Exchanging agreement moved 23/10/13 decisions, costing 101/40/39 units at ten per correct answer less one per lookup. Exchanging certainty moved 3/0/5 and cost −9/0/9. Only agreement cleared all three larger seeds. The same mechanism helped the smaller controls. A first-piece probability can still matter on a particular case. We did not measure full-sentence confidence.

A fresh correction is a critical counterexample. A mismatch is reasonable when the latest message replaced a name. [VALIDITY](VALIDITY.md) tests whether the switch can learn to leave a stale page alone.

## Reproduce without private files

Run from this directory with the matching snapshot of `marginaliar_records`, `flyleaf_practice` and the `flyleaf` and `flyleafr` live and control rows. Only complete restarted sources are counted. The tests cover sham and cross terms, recipient-side veto, forced/denied, threshold ties and both directions of the paired comparison.

```powershell
& $py -I -B test_misgiving.py --public
& $py -I -B misgiving_scores.py --build
```
