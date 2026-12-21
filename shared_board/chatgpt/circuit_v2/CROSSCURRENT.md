# Can conflict reveal when a second look would help?

The early counterexample is quite stark. Join [late confidence](metrics/certainty_individual_01.csv) to [paired trials](metrics/consultr_paired_evidence_01.csv) for the small circuit, seed 1, course, return, roles. Use state and case as keys. Require normal, revision and side in both files. This leaves 23 triples. Nine have an exact immediate normal spelling with a lower probability bound of at least 95% including stop.

| Same later question | Mean energy | Stronger than without a notice | Right without a look | Right delivered |
|---|---:|---:|---:|---:|
| No announcement | 1.400 | — | 9/9 | 9/9 |
| Correction | 2.064 | 8/9 | 9/9 | 3/9 |
| Other story | 1.832 | 7/9 | 0/9 | 2/9 |

This is a selected subset of an earlier menu. Squaring the readout averages away the spelling sign. It was recorded after the question. A transient or an independent conflict at the announcement cannot be inferred from that table.

## Prospective frozen comparison

Restore the lasting [RELEVANCE](RELEVANCE.md) state after its own note. The two synthetic sets contain 24 new and 24 reused accounts per fit. Keep the same later question. Fork to no notice, confirmation, correction, change in the other story, a hypothetical, or a conflict that leaves it unclear which story changed. The names in each pair have the same number of printed letters. In each correction and other-story pair only the words `first` and `other` differ. The panels cycle through four surface families. Count actual optical legibility, token counts and name lengths separately. No fit, real desktop or transcript search.

Compare the actual scan with a separately recomputed trace. Require bitwise equality of returned menu probabilities and states. Record the signed local activity at each native lexical contact and the context field and spelling bank once per printed line. Do not add early line ends. Keep the actual incoming term D and the prior spelling bank B separate. On a real update, B' equals H times B plus D, with a distinct hold H for every row. The prespecified score is

```text
2 sum(max(0, -B * D)) / max(1e-20, sum(B * B) + sum(D * D))
```

This is zero for two silent inputs and one for equal and opposite nonzero inputs. B and D came from prior and current sensory evidence. A writer may legitimately erase a word. Measure opposition with H times B as a separate control. Trace Q and Q with the original and alternative visible paper. The alternate light is an examiner perturbation. Neither forced view is a successful proposed action. The instrumented branch records the actual first choice, then keeps taking observations without applying any mouse or typing action. Count premature non-wait choices. No completed motor or spontaneous clarification claims follow. On the ambiguous branch there is no correct single name. A wait does not qualify as a question.

Grade each private provisional spelling by free generation, including stop. Compare paper access that repairs an answer with paper access that spoils one in the matching other-story or correction branch. High score must favour the useful check. Ties within 0.000001 count half. Keep uninformative and absent notes in the coverage totals. Compare with incoming magnitude, change magnitude, later low energy and low minimum probability of the generated pieces. Require ≥12 informative pairs per fit, ≥75% correct ranking, ten points above the best comparison, ≥70% in each panel of at least six pairs and ≥75% higher opposition for correction over confirmation. Direction is fixed. A pass would motivate a prospective control experiment. It would not establish that the actor already uses conflict.

## Reproduction

Use both electrical sizes and the smaller residual GRU, each with the same interface and its own original experience. No matched large GRU. For each of `barebriefbase`, `bareequalres` and `onceballadlarge` repeat the process for seeds 1, 2 and 3.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_crosscurrent'])"
& $py -I -B -u crosscurrent_run.py $h barebriefbase 1
& $py -I -B -u crosscurrent_scores.py
```

[Paired observations](crosscurrent_cases.py) · [Instrumented actor](crosscurrent_run.py) · [Recount and decision](crosscurrent_scores.py). In contact tables, each column is a sequence of signed integers in native order, scaled by 100,000 and rounded. Divide by that factor to recover the diagnostic trace. No token IDs, names, images, answers, raw hidden vectors or private checkpoints are included. In summary tables `wanted=-1` denotes the ambiguous case and a negative pair score marks an undefined comparison.

## First two small checkpoints

Both gave a larger signed conflict for true replacement than for confirmation, on 48/48 and 47/48 comparisons. This did not make them reliable judges of whether the original page remained useful. Among the 32 eligible paired conflicts in the small circuit the registered score chose correctly on 18, the energy dip on 14 and each of the two norm controls on 30. Both choices actually favoured the appropriate sources in seven. Among the 28 paired GRU conflicts the respective results were 12, 19, 10 and 9. Fourteen made both choices and thirteen of those kept quiet during the earlier announcement. None of these scores requires physical submission. Both fail the criterion, in line with the first forecast. The two strong simple scores in one fit did not carry over to its comparator.

The first table build stopped because the internal write fraction and an action probability shared a column name. The four proposed menu probabilities now have the prefix `menu_`. Rebuilt directly from the same records without rerunning either model. All raw traces are private. Paired accounts can be reused between studies.

## First larger comparison

Of 48 attempts in the one-read 52M writer, 21 offered an eligible opening. In 20 of those, incoming and previously stored activity opposed each other more on the real correction than on a confirmation. In only four pairs would looking actually rescue one account and spoil the other. For all four, the registered conflict score favoured the wrong time to check. Both simple later controls scored two of four. The circuit itself proposed the appropriate action on both branches in all four pairs, without early proposals. This is below the twelve-pair minimum. It cautions against using disagreement as an instruction to reopen a file. A valid change can be exactly the occasion on which a carefully kept old page would mislead. The proposal simulation does not require physical submission. [Frozen decisions](metrics/crosscurrent_decisions_01.csv) give the denominators separately.
