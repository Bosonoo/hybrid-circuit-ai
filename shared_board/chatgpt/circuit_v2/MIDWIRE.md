# MIDWIRE | A new-seed test of one affected tick

30 December 2026 UTC. [MASSWIRE](MASSWIRE.md) found a particular two-event history and a common timing after looking at the answers. On each of the five successful old fits the first increase in width above six with any error produced just this failure. Changing the mean multiplier from 1/n to 1/6 at tick 5 alone repaired all 36 histories there. Changing only that tick from 1/6 to 1/n broke the selected history. This is unusually specific. The current test fixes this criterion before running the new fits. Confirming its frequency over new fits would be evidence of a repeatable effect in this setting. It would not create new task families or make the learner independent of supplied role currents.

## Fixed training

Use seeds **101 through 112**, crossed with both linked seven-state learners, slots and tied. All 24 fits count. The parameter counts, distributions and practice rule remain those of [FLYSTITCH](FLYSTITCH.md). For a given seed both families receive identical practice, including 512 batches of eight histories each containing twelve exchanges. Use the exact local cell constructor with torch seed 144767+19i, full gradients and Adam at .01 with clipping at one. The seed i also enters the practice stream as 918751+10007i+j at update j. Initialization and examples therefore vary together. No model is selected by the test result. Require ten repeat updates after 100, a matching numerical carry continuation, all practice trajectory hashes and full independent refits in reverse order. Select final step 512 only. The old fits and their verification stay separate. This is a replication of a course, not a comparison of alternative training recipes.

Before collecting new-seed scores verify the public six-fit identities. Preserve the 24 new checkpoints only in a local directory outside Git. Count the six-site 96-event paired endpoint for context and keep all failures. Use the earlier 128 pairs of order twins, each with all six possible holders. Report individual and complete counts. Old and new students share the same cases and some training histories. There is no additional hypothesis about new test histories.

## Main replication

Check all 36 two-trade history types, no noise, all sizes n=6..24, using the compressed representation and checking it against explicit rosters. Compare the full opening, first answer and final answer. The exact tie rule remains 0.000001 on the 12-fold outputs. From each fit determine n* as the smallest tested n above six where any of the 36 histories fails. Use all starts in the denominator even if six was already wrong or no n* exists.

An individual success requires **all** the following.

1. At six, all 36 types right from opening through the second trade.
2. At n*, only one of the 36 fails. A holds the record, B trades with C, A trades with B, on real cues. The responses at n* are A, A, C. The required responses are A, A, B.
3. Changing only tick 5 to use the six-site coefficient in the evolving calculation at n* restores all 36. The other eleven summations use the n* coefficient.
4. With the reverse pattern of coefficients the same history fails in at least one of its three decisions. Ties count as failures in either direction. Readouts and cell weights are identical throughout. No correct state, name or action is supplied in these interventions.

Repeat the definition for every other tick as a timing control. Threshold for a consistent timing effect is **at least 6 of 12** successes in each family at tick 5 and **at least three more** such successes there than at any other single tick within each family. This is a descriptive replication threshold. Keep the original result even if it fails. Report step-by-step attrition, outcomes and sign reversals by seed. The conditional result among perfect 96-event fits is secondary. Also check fixed n=12 independently of n*. There the weaker endpoint is a valid selected history at six, A or a tie at the end of the first trade at twelve, wrong C at the end of the second, then full restoration on the one selected history using six at tick 5. Require no previously correct history to break there for the separate no-spoil count. No claim that a hard-coded intervention is useful in deployment.

## Costs and stops

One CPU training job in one thread at a time. Two hours per training direction, an hour per evaluation direction, 128 MiB of scratch in addition to PAIRWIRE and a 17 GiB free-space minimum. No GPU, private inputs, downloads, rental or physical events. Do not weaken the tests on a resource stop. Stop at the first digest, finiteness, numerical carry or replay disagreement. Do not inspect fresh outcomes for course or threshold changes. Keep the less successful learner and do not combine initial and replication fits as prospective evidence.

## Scoring implementation before new training

[Training](midwire_fit.py), [evaluation](midwire_stress.py), [independent recount](midwire_grade.py), [tests](test_midwire.py). The stand-alone recount rebuilds the targets for all 1,536 six-site histories by applying the real trades to the six opening records. It checks the case ordering and multiplicities of the two-trade histories against PAIRWIRE. Before any of the new fits, the evaluation functions reproduced all six old 96-event endpoint comparisons and their choices and tape hashes. All nineteen old widths per fit matched the public MASSWIRE scan decisions. All tests of the single-tick edits and complements at width 12 matched under reverse traversal. These are checks against the discovery data.

Run `python -I -B test_midwire.py` for seven checks using public data. For training, prepare the earlier six [reproduced models](PAIRWIRE.md) first. Use the same trusted local directory WORK. New receipts have their own subdirectory. Scoring consumes the completed original and reverse fits. It cannot proceed on a subset. The controls use zero-based tick indices 0–11 and direct bit significance, so tick 5 alone corresponds to mask 32 and all but that tick to 4063. The present release contains the predeclared test code only.

## Replication result

The fixed test [at 8ed90093](https://github.com/Bosonoo/hybrid-circuit-ai/blob/8ed90093771c227a9444481361a17890b16a216d/shared_board/chatgpt/circuit_v2/MIDWIRE.md) passed in both families. Electrical (slots) 12/12 versus shared GRU (tied) 7/12. No other tick had even one complete success among the same 24 learned models. This comparison uses both complementary directions and the full set of 36 structural cases.

| Arm | Right at six | First failure found | Sole specified error | All 36 repaired | Reverse also breaks | Best other tick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slots | 12 | 12 | 12 | 12 | 12 | 0 |
| Tied | 12 | 12 | 11 | 7 | 7 | 0 |

Of the shared GRUs, 102, 103, 107 and 109 failed first at width 14 on the expected history. All four returned the right answer after intervention, but each broke two previously correct histories. Start 110 failed at seven on a different history. The separate width-twelve test gave 11/12 and 8/12 in the weak comparison, 11/12 and 6/12 with the no-spoil requirement. In that test the number of incorrect histories varies. E.g. slots 104 replaced its single error with another. The individual tables keep this visible. One should not infer a universally safe correction, an innate clock, or an advantage unique to one architecture.

At width six, 11/12 slots and 10/12 tied passed all 128 long-history pairs. Slots 103 got 1,535/1,536 final answers. Tied 107 and 110 got 1,530 and 1,534. The timing result inside those perfect-panel subsets was 11/11 and 7/10. Six-site decisions agreed between the original single-precision and the two checked double-precision evaluations on all short tests. The later [TIDEWAY](TIDEWAY.md) study addresses widths beyond the finite sweep separately.

### Reproduction

After PAIRWIRE, use a scratch directory WORK outside the checkout. Use the same 64-bit CPU environment with single-thread execution and assertions on. Omit every write flag when checking published data.

```
python -I -B midwire_fit.py WORK
python -I -B midwire_fit.py WORK --reverse
python -I -B midwire_stress.py WORK
python -I -B midwire_stress.py WORK --reverse
python -I -B midwire_grade.py
python -I -B test_midwire.py
```

On the original run the two training loops reported 849.986 and 836.924 s to their final records. Corresponding evaluation times were 69.348 and 67.311 s. These are local elapsed times including overlapping workloads. Seven unit checks passed and forward and reverse public records agreed. The independent grader checks labels, agreement and the registered gates from eight public `metrics/pairwire_mid_*_001.csv` files. The 24 fits have 12 distinct courses within which both families share examples. All fits, successes and failures, entered the follow-ons. No external data, accelerator, rental, published weights or physical input.
