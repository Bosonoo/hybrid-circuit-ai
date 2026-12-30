# RULEPATCH | Recombining a rule and two opposed sets of exceptions

Protocol fixed on 30 December 2026 UTC, before any RULEPATCH forward passes or fits. The full results of [FACTORTABLE](FACTORTABLE_RESULTS.md), [TRANSVERSAL](TRANSVERSAL.md) and their sensitivities are known. A direct repeat of their final source check is in progress, with distinct paths. These are **new training treatments on three previously studied designs**, paired to the same three initializations. They do not provide three new data distributions. No earlier gate changes.

## Question

A fixed partition can support retrieval of practice answers even after the training labels were permuted. Other fits extend an intact rule. Can one and the same partition of a given trained network do both, when the teaching set requires both? More stringently, can a common set of input prefixes support two opposing exception assignments at once, using each network's own numerical states? The assignment comparison prevents an incidental bias for the same answer on both versions from counting as recovery.

This test is narrower than coexistence of memorization and generalization under noisy labels. See [Doshi et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/105fdc31cc9eb927cc5a0110f4031287-Abstract-Conference.html), [Swaroop, preprint](https://arxiv.org/abs/2603.23784v2) and [Liu and Lu, preprint](https://arxiv.org/abs/2605.18022v1). We use intact weights, no frequency reconstruction and no supervised alignment. Correct on an exception means recovering the arbitrary answer actually taught. Correct on an untouched held input means applying the original rule. No claim that all memorization is algorithmic or that a successful exchange identifies the unique natural computation.

## Design and freeze

Use [the original 529-cell problems](factortable_cases.py). Table seeds 193051, 507667, 820993 cross model seeds 72011, 82013, 92033. On the first 300 cells of each randomly ordered table solve the following exact cover. Each selected cell consumes one of each kind of constraint, its row, its column and its original output. Require each of the 69 constraints to be covered exactly once. Use the first feasible choice via minimum remaining branching, ties by axis and value, children in panel order. This deterministic choice need not be uniform. The numbered training examples are simultaneous in a full batch.

Order the 23 selected indices. From Python Random(table seed + 146100), take independent pairs of permutations of 0 through 22 until both new outputs and the old output are distinct at every selected cell. Accept or reject the entire pair. Stop after 10,000 attempts if none. Call the assignments Left and Right. The perturbation is 23/300 per fit. Each row and column contains one exception. Each original label is replaced once and used once under each assignment. Total target frequencies are thus unchanged. The conditional histograms given row or column can change. No assumption that exceptions are independent, no inference about changing a single label in isolation. The other 277 taught cells, the 115 monitoring inputs and the 114 reserved targets are identical. The labels of monitored and reserved inputs never supply gradients.

The [generator](rulepatch_cases.py) and [four invariant tests](test_rulepatch.py) fix the complete panels. The first accepted pairs were draws 21, 30, 21 respectively. The SHA-256 digests below use the original compact JSON convention on the four arms in order Left with decay, Right with decay, Left at zero, Right at zero, each with all three panels.

| Table | Digest of the design |
| --- | --- |
| 193051 | c7719cb61103a134e885c15deeca0aba4174f4b6cb456034fcd9033c52bfe63a |
| 507667 | e9ccba1260b36693943ce9ea52ee1a406d5424d3d30f8c92c9a13bbde7a770c4 |
| 820993 | d548803681417191de021c5144c41d123ac219a3979cf4ab6bea875c7fab4b03 |

Train all 36 arms with [the existing training and restart code](factortable_train.py), instantiated in an isolated namespace by [this wrapper](rulepatch_train.py). The circuit has 22,144 trainable coefficients and a two-layer 128-value live state. Use the original three symbols, width 32, tied output, AdamW learning rate .003, decay .2 or 0, full-batch cross entropy and gradient norm cap 1. No fitting on counterfactuals. Keep every start. Save at updates 0, 100, 2,000, 4,000, 6,000, 8,000, 12,000, 16,000, 20,000, 24,000, 28,000 and 32,000. Verify ten optimizer steps from 100. All fits through 8,000 before extending all of them to 32,000. Keep curves every 25 updates. Do not inspect new outcomes to choose a fit or stop. Open new reserved predictions and perform exchanges only after the entire cohort has finished.

## Measurements

For each of the 115 monitoring inputs record the state immediately before the third token. Enumerate **every** perfect matching of those row-column edges. A matching supplies the integrated coordinates for each row and the delayed coordinates for each column, according to the [TRANSVERSAL definition](TRANSVERSAL.md). Use those choices on all scored targets. No selected source can be a target. The inputs selected must also be identical between the Left and Right fits. Numerical states, queries and readouts always belong to their own fit. A second intervention substitutes the fixed 64/64 coordinate mask of FACTORTABLE (seed 840163), common across all conditions. Do not pass a key, fitted probe, answer, teacher or intervention to ordinary test cases. A logit gap at most 0.000001 between the top two classes is a miss.

For any matching M score each target as 1 only if **both** Left and Right answer their own versions correctly. On the exceptions the two correct outputs are different by design. On a reserved case the two correct outputs coincide. Write X(M) for the sum on the 23 exceptions and Y(M) for the sum on the 114 reserved cases. Define X0 and Y0 by applying the same joint scoring to ordinary, uninterrupted answers. Score the unchanged 277 taught answers separately. Never count two disjoint sets of successes as success together.

The three matching counts, known from graph geometry, are 242,448, 187,235 and 9,610,140. Each has unit weight within its table. Compute the full joint histogram of X and Y. The matching sets overlap heavily and are not independent repetitions. Neither are cells or the Left and Right treatments. Report all nine table/start pairs for each main contrast. No population significance test.

### Primary, 32,000 updates

Predict simultaneous access under decay through the original integrated/delayed partition. For each table/start pair compute p, the fraction of matchings with X at least 18 of 23 **and** Y at least 103 of 114. Set g equal to p if X0 is at least 18 and Y0 at least 103, otherwise zero. Require the median g over the three starts to reach one half **in each of the three tables**. Thus at least two of three starts on each draw must clear the ordinary and recombined conditions together. Thresholds are engineering choices, near four fifths exception recall and nine tenths rule transfer. Do not change them after observing fits.

For a claim specific to the partition or training treatment, additionally require the median within-start advantage in **p**, computed separately against the fixed random partition with decay and against the integrated/delayed partition without decay, to be at least 30 percentage points for each comparator in each table. Report each contrast even if the primary fails. Only call the full prediction supported if all these requirements hold. No percentage can establish a circuit advantage over other architectures.

### Prespecified secondary analyses

* Repeat at 8,000 steps. Compare earlier versus later ordinary and recombined hits, including losses. Report both assignments separately, the joint count, and whether ordinary outcomes fail before recombination. Use the old all-correct and fully permuted results only as reference arms. They are separate fits.
* Report the pooled rate for target and matching incidences where neither source's uninterrupted prediction equals the target in either fit. Require this separately for each version using its own label. Report eligible targets, incidences and successes. Also count such direct-copy opportunities pessimistically as failures, without dropping any targets. This rules out simple selection of an already emitted answer on the retained subset, not all donor shortcuts.
* For the exceptional cases count the original cyclic response, the alternative assignment's label, the correct label, ties and other answers. For the remaining cases count whether the two outputs agree and are correct. Test whether one common matching can meet the thresholds on all three starts in each table, and report the weaker separate Left and Right histograms. Keep these distinct from the primary.
* Freeze all ordered 115 by 115 donor predictions, ordinary answers and state commitments at the two named endpoints. Validate with a new process in reverse order. Recompute the distributions from the emitted symbols starting on the opposite axis. Verify the first moments with marginal edge-pair multiplicities and compare the reducer to direct enumeration on small artificial problems. Cross-check all receipt chains, curves, optimizer continuation and fixed input hashes. Publish symbolic tables and code, excluding weights and private scratch data. A disagreement is a stop for diagnosis.

## Costs and invocation

One local CPU worker at below-normal priority, no rentals or transfers of private data. Stop if free disk reaches 17 GiB. Budget 10 hours for training, two for measurement and enumeration, 400 MiB new scratch for training and 250 MiB for measurement. Log completed work at a cutoff without an implied pass. Setup and archive verification outside the timing should be reported separately. Only CPU, Python 3.13, PyTorch 2.14.1 and NumPy 2.5.5 are needed. Launch from this directory using an absolute path to a private, trusted, fresh scratch parent outside any checkout. The last command also resumes a valid partial chain, refusing orphaned saves.

```text
python -I -B rulepatch_cases.py
python -I -B test_rulepatch.py
python -I -B -u rulepatch_train.py WORK
```
