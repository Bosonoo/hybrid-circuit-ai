# Can a request for a story still support three different facts?

[KNOTWORK](KNOTWORK.md) · [Writer benchmark](RIVERMARK.md) · [Examiner](footlight_run.py) · [Recount](footlight_scores.py)

The village needs a warning. Two people have different devices. One device is broken. At three different points in a story it could be useful to remember **who can help**, **what still works** and **what the village will notice**. Before training an author to do that for itself, ask which of those answers can be recovered from the same stored request. This is a test of the small associative mechanism. The 52M author and the hand play no part here.

## What the examiner supplies

Each owner message leaves contacts between words that occurred in the same clause. The trained reader has sixteen ways of propagating that information. Under ordinary use, the words of a question also affect how those sixteen signals are mixed. For each training seed, measure that mixture on 720 familiar practice questions of each type and take the average. With a story in memory, the examiner chooses the appropriate one of those three averaged mixtures. Read the result through the existing spelling contacts. There is no teacher spelling at test. We give the reader a large advantage by telling it which mixture to use.

| Form | No question | Mean for the right question | Without second pass | Add familiar question | Substitute familiar question | Substitute, GRU |
|---|---|---|---|---|---|---|
| Familiar / 288 | 84, 96, 92 | 216, 286, 188 | 118, 110, 93 | 262, 288, 275 | 286, 288, 284 | 189, 207, 211 |
| Reworded / 288 | 94, 88, 94 | 195, 264, 193 | 98, 97, 99 | 269, 267, 260 | 284, 275, 262 | 181, 192, 208 |
| Extra / 96 | 32, 32, 30 | 61, 82, 62 | 36, 28, 30 | 87, 96, 94 | 90, 95, 95 | 63, 64, 69 |

Counts are exact spellings including stop without ties, seeds 1, 2 and 3. Familiar and reworded use the same 24 scenarios in four opposing worlds. Extra uses eight of the scenarios with different descriptions. Each world has three questions. No question repeats one prediction against three different targets, so at most one can be right. Substituting a question replaces the request for a story. Appending the question changes the stored state as well as the query. The GRU has no equivalent sixteen-way read port. The record includes its ordinary and appended controls too.

**The fixed means miss the primary screen.** The 80% familiar prediction was wrong on seeds one and three. All three clear the 65% reworded mark individually. Only 1, 11 and 0 out of 24 reworded groups get all twelve answers right. I expected fewer than 65% on the extra challenge. Seed two exceeded that prediction. The cyclic wrong mix and average across all tasks are in [the summary](metrics/footlight_summary_01.csv). On the opposite-device memory the same probe follows that donor as often as it was right originally. Because the opposing worlds exchange places in a balanced panel, those totals are necessarily equal. The public test also checks the individual exchanges. The swap supplies no independent replication.

[Source receipts](metrics/footlight_sources_01.csv) · [Controls](metrics/footlight_controls_01.csv) · [Independent checks](test_footlight_public.py). All 315 panels and 70,560 repeated individual probes were replayed and checked. No image, keyboard, desktop, autonomous question, free story or human rating is assessed. Local CPU, USD 0.

## Reproduction

Use the KNOTWORK environment and keep the original private cache. Start each phase in a fresh process. The test at the end reads public CSVs only.

```sh
python -I -B -u footlight_run.py "$H" record 1 2 3
python -I -B -u footlight_run.py "$H" replay 1 2 3
python -I -B footlight_scores.py
python -I -B test_footlight_public.py --public
```

## FOOTLIGHTR • teaching the mixtures on examples

All three seeds passed this **examiner-assisted information test**. There are enough separate signals to justify testing whether a writer can select them as needed. That last choice is still made by the examiner here.

We replaced averages with three learned sets of sixteen proportions, 48 numbers. The three practice requests correspond to the occupation, the working device and its signal. For the same 2,160 practice cases per seed we substitute the instruction to tell a story, supply the request class from the original short question and optimise cross entropy over all 131 words using the correct practice word. Adam at 0.1, 180 batches of 36, clip 1, no change to the underlying memory. Same exposures with a shuffled class provide a control. The other interventions, previous GRU and familiar question controls are unchanged. The GRU does not expose sixteen query currents. This result makes no comparison of relative architectural merit.

| Seed | Familiar /288 | Reworded /288 | Extra /96 | Complete groups familiar, reworded, extra /24, 24, 8 | Reworded occupation, device, consequence /96 each | Reworded shuffled fit /288 |
|---|---:|---:|---:|---|---|---:|
| 1 | 264 | 249 | 68 | 14, 9, 1 | 94, 79, 76 | 80 |
| 2 | 284 | 267 | 86 | 22, 10, 4 | 85, 90, 92 | 116 |
| 3 | 244 | 192 | 66 | 7, 0, 0 | 94, 81, 17 | 108 |

The original prediction held for the privileged test and each seed still had incomplete groups. Against the plain and wrong mixtures we cleared the registered margins. Compared to the earlier averages on reworded problems the revision repaired 64, 8 and 28 mistakes while spoiling 10, 5 and 29 right answers. Seed three got worse by one. A pass on the primary information test can coexist with very poor use of consequences. Counting 192/288 on that seed hides 17/96 correct signals and **zero** complete groups. All these problems were reused across interventions. Challenge scores are descriptive.

An attempt to precompute the weighted sum in another order exceeded the arithmetic tolerance for two of 6,288 checks. Four fits started and no grade survived. The [stopped record](metrics/footlightr_stopped_01.csv) retains the configuration hash. The [original version](footlightr_run.py) is preserved. The [successful implementation](footlightr_order.py) applies the same sequence of operations as the original reader. All 18 fits repeated in a new process, reversing family order, with matching outputs and step records. The test independently checks 270 panels representing 60,480 repeated probes. No lesson or threshold changed. CPU, USD 0.

[Controls](metrics/footlightr_controls_01.csv) · [Fits](metrics/footlightr_fits_01.csv) · [Summary](metrics/footlightr_summary_01.csv) · [Learned proportions](metrics/footlightr_query_01.csv)

```sh
python -I -B -u footlightr_order.py "$H" fit 1 2 3
python -I -B -u footlightr_order.py "$H" replay 1 2 3
python -I -B footlightr_scores.py
python -I -B test_footlightr_public.py --public
```
