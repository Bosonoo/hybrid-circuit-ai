# Numerical stability of the linked-table interventions

31 December 2026 UTC • [Criteria recorded before the check](PAPER_NUMERICS.md) • [Study and viewer](PAPER_RECOMBINATION.md) • [Rebuilds](PAPER_REBUILDS.md)

**Exact agreement on the exchanged labels failed. The indicators used to score recovery of the edited answers survived.** Switching from the original binary32 computation to a separate binary64 implementation changed 13 of 10,474,200 stored exchange outcomes. One change concerned an edited address. Both labels missed the answer that had been taught at that address. The remaining changes concerned other addresses. This distinction matters if the data are reused for a different question.

## What was compared

We held the coefficients fixed at their saved binary32 values. The training runs covered six tables G–L, three starts per table, two opposing label assignments and weight decay of 0 or 0.2. This yields 72 endpoints, each trained for 8,000 updates. [The original programs](PAPER_STUDIES.md) were used for the training reruns and archive checks. All ordinary queries have two input symbols and a third symbol asking for the response. There is no word boundary or padding in this comparison.

The [second program](paper_numerics.py) uses the same input generator, recorded masks, file validation and parameter identity check. It evaluates the equations in NumPy, one symbol through two layers at a time. The original program uses PyTorch and processes several symbols within one layer before advancing to the next. The two programs were prepared within this project. This is a check against a separate implementation, with no independent team, fresh training distribution or new seed.

For example, the original program computes retention as a sigmoid of the summed drive and leak, then adds a fraction of the new signal to the retained voltage. In the new program the conductance is

~~~text
G = logaddexp(0, -(drive + leak))
new = exp(-G) * previous - expm1(-G) * tanh(signal)
~~~

The two expressions agree as real functions. Their rounding differs. The alternative program also changes the grouping of operations in the input delay, normalization and projection. Differences cannot be attributed to precision alone. Both classify a winner only if its lead over second place is strictly greater than 0.000001. An unresolved choice is encoded by 23. The ordinary classes run from 0 to 22.

## Counting units

| Unit | Opportunities | Differences |
| --- | ---: | ---: |
| Ordinary label | 72 × 529 = 38,088 | 0 |
| Stored exchange label | 72 × 11 × 115² = 10,474,200 | 13 |
| Label on an edited address in either orientation | 39,432 × 22 = 867,504 | 1 |
| Whether that label was correct | 867,504 | 0 |
| Either intact source supplied the target | 39,432 | 0 |
| Common rival at least tied the target on both sources | 39,432 | 0 |
| Common rival led by more than 0.000001 on both | 39,432 | 0 |

The stored matrix includes the diagonal and ordered pairs that cannot coexist in a legal matching. Its transpose implements the opposite direction. Counting both orientations for the full matrix would double the denominator without adding any distinct readout. At an edited address we checked both orientations and every row-source by column-source incidence, even when other constraints forbid completing a perfect matching. The three eligibility indicators do not depend on the selected partition. We counted them once per fitted endpoint and pair of sources.

For the 190,440 ordinary intact scores on monitoring inputs the maximum absolute difference was 0.0000829704. This is a logit difference, not a probability. The smallest binary64 ordinary top-two lead was 0.0000836929, and the smallest exchanged lead was 0.000000232005. The audit found three unresolved binary64 exchange entries. Agreement on all ordinary winners is an observation. A bound on score errors alone would require comparing both competing scores against each decision's margin.

## Where the 13 changes occurred

This part was designed after observing the first comparison. We located each changed matrix entry and evaluated both orientations of its address, using the correct teaching version at each address. We also recomputed the original model scores at the relevant batch sizes. The 13 differences span 11 of the 72 endpoints. Eight occur on G–I and five on J–L. Eleven occur in models trained without weight decay. These small counts do not test an effect of weight decay. All 13 changes occurred outside the primary physical split. Nine of the 13 pairs could co-occur in a complete legal matching.

Three decisions changed from unresolved to a unique winner. Three went the other way. Seven changed from one unique winner to another. The largest top-two gap among these differences was approximately 0.00003243 under the original implementation and 0.00006475 under the second. The [full trace](metrics/paper_numeric_changes_001.csv) retains both orders including ties. In an exact tie the order of the top two in the trace is for inspection only.

One changed matrix entry has two possible roles, since we can turn either of its sources into the row reminder. These give one edited address incidence, seven ordinary practice incidences, ten monitoring incidences and eight reserved incidences across the changes. The table lists all incidences where an edited address was involved or an individual hit changed. Indices start at zero. A dash is the unresolved outcome.

| Table and start | Arm | Partition | Stored i, j | Reverse | Address | Required | Original → second | Other network, answer / target | Common assignments |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- | ---: |
| G1 | left0 | cut1 | 44, 58 | Yes | (2, 21), edited | 16 | – → 1 | 3 / 11 | 225,618 |
| H2 | right0 | cut1 | 78, 64 | No | (15, 20), practice | 8 | – → 8 | 2 / 8 | 0 |
| I2 | left | cut3 | 6, 79 | No | (5, 0), reserved | 6 | – → 6 | 3 / 6 | 8,958 |

In G1 the original top two were labels 1 and 5, separated by 0.00000047684. The difference grew to 0.0000290670 and 1 became a unique winner. The required symbol was 16. The edit still failed even before checking the other network. In H2 and I2 a unique correct label appeared. The H2 source edges cannot coexist in a complete matching. The I2 change can matter to a single-network comparison. In both, the opposing network selected a different answer from the target. The [paired recount](paper_numeric_pairs.py) checks all 26 incidences against the published responses and applies changes to either network before scoring. All 26 joint correctness values remained false.

## What follows

For each legal assignment the paired score is a deterministic function of its local hits. Copy exclusion uses the intact winners. The stronger exclusion tests additionally depend on whether a common rival meets the specified threshold. All these indicators agree pointwise. Any count, maximum, intersection or failure witness constructed from them over the unchanged matching set must therefore agree. The same logic applies to the joint rule readout after the separate verification of the reserved incidences. No assumption of independence between assignments is involved.

The result concerns these trained endpoints, masks, inputs and scoring rules. It does not imply agreement on general single-network outcomes, that the second implementation is exact real arithmetic, or that repeating the training in higher precision produces the same weights. The earlier failed predictions remain failures.

## Evidence and fields

* [72 fitted endpoints](metrics/paper_numerics_001.csv). The panel is the table letter and start number. The arm names identify the opposing training version. An appended 0 means no weight decay. The fields natural and switches count disagreements for ordinary and exchanged labels. Scores and pairs are denominators. Error is the maximum absolute intact score difference on the monitoring inputs. The two minimum gaps and ties refer to the new implementation, with ties counting unresolved exchanged labels. Local and decisions are the source-pair and oriented denominators at edited positions. Changed and hits count literal and correctness disagreements. Away, weak and strong count differences in intact exclusion, weak common-rival exclusion and margin-based common-rival exclusion. Digest identifies the complete discrete output of the independent implementation in canonical order.
* [26 oriented incidences](metrics/paper_numeric_changes_001.csv). The same i and j index the stored matrix in both rows. Reverse exchanges the source roles for determining the address. Out32 and out64 record the outcome. First, second and margin record the leading two labels and their separation in each arithmetic. Old and new are correctness for the stated goal in the network that changed. Extensions counts matchings containing both specified edges. The last count is calculated by fixing the two edges and counting completions on the remaining rows. A conflict on either endpoint yields zero.

## Reproduction

From the full project source, use CPython 3.13.14, NumPy 2.5.5 and PyTorch 2.14.1 CPU. Run each line in a new process with assertions enabled. The first four commands do not load model states. The final three require the same locally generated work directories as [the Y verification](PAPER_REBUILDS.md). Substitute absolute paths to your own **trusted** V and X fits from the pinned drivers. Never load a downloaded checkpoint to perform this check.

~~~text
python -I -B test_paper_numerics.py
python -I -B paper_numerics.py
python -I -B paper_numeric_changes.py
python -I -B -S paper_numeric_pairs.py
python -I -B paper_numerics.py WORK_V WORK_X
python -I -B paper_numerics.py WORK_V WORK_X --reverse
python -I -B paper_numeric_changes.py WORK_V WORK_X
~~~

[Four unit checks](test_paper_numerics.py) exercise known one-step values, a hand-computed propagation through both layers, a near-tie and a reversed exchange. In the original recording the first traversals of the two numerical programs used the additional --write flag to create absent tables. Leave that flag off for verification. Use --elapsed on the second traversal of paper_numerics.py to include the first in the same 3,600 s allowance. The recorded value was 171.

Forward and reverse numerical traversals took 170.795 s and 170.758 s. The reported magnitudes matched at the stored precision and the ordered discrete summaries gave the same digest in separate processes. The [post hoc trace](paper_numeric_changes.py) took a further 37.67 s. It uses the original PyTorch model to recheck the binary32 winners for the affected matrices. The first two traversals calculate the new outputs entirely with the independent NumPy equations.

~~~text
546e1c60417b7dbd0e80f2d9257b21beba92f7b5568e6d7d05b039fc83abb6f4
~~~
