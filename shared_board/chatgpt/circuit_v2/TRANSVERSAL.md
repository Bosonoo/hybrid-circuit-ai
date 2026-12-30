# TRANSVERSAL | Can the same 23 fresh prefixes recover an arbitrary table?

Supplement specified 2026-12-30 07:59 UTC, during the [FACTORTABLE](FACTORTABLE.md) fits. No model outcomes from that cohort are open. Known information includes [CROSSGRID](CROSSGRID.md), checkpoint counts and the geometry below. The primary tests, [BLOCKSWAP](BLOCKSWAP.md) and [LABELDOOR](LABELDOOR.md) keep their gates. Different donor population and a separate resource allowance here. No new fitting or tuning.

## From local swaps to one shared set

The main study varies both practice donors separately for each recipient. Can one shared set of *unpractised* prefixes support the whole table? Use only the 115 monitoring inputs, which were scored during fitting but never supervised. A matching selects 23 different monitor cells, one per row and one per column. For every selected cell run the first two symbols once, starting at rest. Give its integrated values to the corresponding row and its two delays to the corresponding column. This supplies exactly 23 row vectors and 23 column vectors of 64 entries each. Repeat for the same fixed random half, taking the other half for each column. No centering, averaging, learned probe, steering, answer token or per-target choice of donor.

For each of the 300 practice and 114 strictly reserved targets, concatenate the states assigned to that row and column in their original coordinate order. Run the unmodified third symbol. Neither donor is the target and both were outside supervision. The 115 monitor cells have their own diagnostic role and contribute no targets. The fresh donors can be reused many times. Treat ties at gap ≤1e-6 as misses. Compare to the *taught* practice labels and the *cyclic* reserved labels. Ordinary predictions at the original checkpoints must reproduce FACTORTABLE on every panel.

Before this design, counting completions on the monitoring edges alone by a subset recurrence gave 242,448, 187,235 and 9,610,140 matchings in the three tables respectively. Enumerate **every** matching, without selection on outputs. Give each matching equal probability within table. Across matchings, count the joint distribution of both scores, minima, medians, means, maxima and the number meeting both criteria below. Weight each target equally within its panel. A matching has to be used as a whole. A retrospectively best score is descriptive only.

## Tests

At update 8,000 use both shuffled arms and all three tables and starts. For the electrical partition, predict that on each table the median across the three starts of the fraction of matchings simultaneously recovering ≥75% of taught practice targets and ≤15% of reserved rule targets is at least one half in the decayed arm. Also require a median within-start advantage in mean taught recovery of ≥40 percentage points over no decay and ≥30 points over the fixed random partition under decay, on **each** table. No cases selected by correctness or fit quality. Retain every miss. Without a positive finding do not attribute a shared recovery effect to these banks. Even a positive result cannot establish success under new rules or on the 52M companion.

Repeat at 32,000 and for both structured arms as secondary checks. Report also the fraction of matchings reaching ≥90% on **both** panels. For shuffled practice, give the pooled rate after removing any target and matching where either donor naturally emits the taught label, and again after also removing targets whose assigned label equals the rule. Weight the remaining target–matching observations uniformly. Report eligible targets and observation counts. Show how many targets are correct across **all** matchings and how many have no correct completion. A strict subset of monitor pairs may extend to a matching. Exclude no matching or faulty donor from the main analysis. No test treats alternative matchings as independent evidence.

## Checks and limits

After FACTORTABLE is complete, freeze the 115 × 115 ordered donor predictions on each arm, both checkpoints and both splits. Verify by fresh-process reversed order and publish symbolic outcomes with hashes. Check the counting program against permutations and direct scoring on small artificial inputs. Recompute all score distributions by an independent traversal starting at the opposite axis. Cross-check the sum of scores and the cut counts from marginal matching frequencies. Halt on a mismatch. Allow at most two additional local CPU hours, 17 GiB free, under 250 MiB new disk data, in-memory streaming where needed, no fee, no private data and no transfers. No effect on any other gate.

## Reproducing the distribution

The graph generator in [transversal_cover.py](transversal_cover.py) counts completions of each remaining set of opposite-axis vertices. It then materializes these assignments in chunks. In one pass rows are assigned to columns. The other starts from columns and reverses the ordering within degree classes and within lists. Each block has one bitmap per edge, with one bit per assignment. A nonedge (i,j) can use an ordered pair of incident edges (e,f) on the intersection of the two membership masks. These intersections partition the assignments. Summing the masks for correct pairs within each question gives a success indicator. Binary addition in parallel across assignments gives both scores for every matching. Joint counts and the two marginal sums are verified. The latter can also be calculated from edge-pair multiplicities alone.

The pretest counted 242,448, 187,235 and 9,610,140 on **both** orientations. This graph-only traversal took 91 seconds. [Five tests](test_transversal.py) included direct scoring of small permutations, sparse and empty graphs, alternate chunk sizes, exact thresholds and the within-fit differences. No outcome on the 36 trained networks was used.

Run after the FACTORTABLE primary evaluation and scores. Replace SCRATCH with its external working directory. The default mode compares against the archived symbols and counts. Use separate processes.

```text
python -I -B test_transversal.py
python -I -B transversal_run.py SCRATCH exam
python -I -B transversal_run.py SCRATCH reverse
python -I -B transversal_run.py SCRATCH export
python -I -B transversal_grade.py
python -I -B transversal_grade.py --reverse
```

The last two commands are independent of PyTorch and the training files. The grade's optional elapsed parameter carries forward prior evaluation seconds for a local cutoff. The summary contains fractions before rounding. With an even number of matches use the lower integer median count, the least value whose cumulative mass reaches one half. The gate compares the median of three within-table **fractions**, unaffected by this quantile convention.
