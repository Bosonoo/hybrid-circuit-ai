# FACTORTABLE • Access to memorized answers and transfer of a rule

[Original protocol](https://github.com/Bosonoo/hybrid-circuit-ai/blob/9463092cf1033200c67ef4ac68804d171a93b476/shared_board/chatgpt/circuit_v2/FACTORTABLE.md) · [Pre-inspection clarifications](FACTORTABLE.md) · [Main comparisons](metrics/factortable_paired_001.csv) · [Supplementary controls](BLOCKSWAP.md) · [Restricted competitors](LABELDOOR.md) · [Shared donor sets](TRANSVERSAL.md)

**Scope.** All 36 fits use a two-layer recurrent circuit with 22,144 parameters. This tests what a two-donor intervention establishes in a specified small system. No inference about a larger companion, general language or the superiority of this architecture follows. The three new table draws and three reused initializations are crossed. Repeated rectangles and matchings are dependent.

## Main outcome

The examiner supplied two states from different practice questions. For untaught U it used the two integrated blocks of A and the delayed signals of B. For opposite V it used the exact reverse. All four training conditions at every start gave all 300 practice answers correctly at step 8,000, so the same label condition has identical donor exclusions across decay treatments. There were no tied natural outputs. The 229 untaught cells include 115 evaluation-only monitors and 114 reserved until the end of the cohort. Exclude direct answer copying opportunities for the main V score. Weight each surviving target equally, averaging over admitted completions within that target.

Table rows below are medians of three initialization results per new draw under permuted training labels at 8,000. Report percentages and within-start differences in percentage points. Recovery refers to the permuted label, forward refers to the cyclic rule.

|Draw|V with AdamW decay|Advantage over no decay|Advantage over random partition|U cyclic|Eligible V in each fit|
|---|---:|---:|---:|---:|---:|
|193051|88.31|73.41|74.76|4.05|300|
|507667|86.68|74.72|73.43|2.25|300|
|820993|88.90|77.17|77.66|4.29|300|

All three draws passed the [primary and partition criteria](metrics/factortable_gates_001.csv). The same decisions held using only U in the 114 reserved cases. Natural accuracy on practice cannot by itself explain these differences. The calibrated variance mask equaled the integrated/delay partition in every decayed fit at both endpoints, and in none without decay. That last comparison is descriptive. It says nothing about purity of individual components or whether swapped states could arise in normal use.

At step 32,000 the three draws again met the median criteria but clean recovery on the first draw and second start fell to 74.75%. On the second draw and first start, natural permuted practice responses fell to 299/300. On the second draw and third start only, the ordinary error repeat rate exceeded 60%, also leading the random partition by at least 20 points. This leaves the [old joint failure](CROSSGRID.md) in place. The new prediction that fewer than nine would reach 60% held. [Full panel grading](metrics/factortable_panels_001.csv) continues in [part 2](metrics/factortable_panels_002.csv). See also [comparison errors on the same axes](metrics/factortable_specificity_001.csv).

**Actual transfer.** At 8,000 none of the regularized cyclic fits met the double-untaught rectangle criterion. At 32,000 eight of nine exceeded 90%, exactly meeting the registered requirement. [Ordinary learning curves](metrics/factortable_course_001.csv) classified those same eight as delayed. At table 820993 and initialization 82013, the transient monitor pass was lost and final reserved accuracy was 88/114. Only 50.59% of the distinct double-untaught rectangles had both answers correct. In all nine fits practice accuracy dipped below 297 after mastery. None passed the stricter continuity test. None of the other 27 fits achieved the final delayed classification. [Stability](metrics/factortable_stability_001.csv) · [Decisions](metrics/factortable_decisions_001.csv).

## Supplements designed before test access

* **One block.** At 32,000 on the same clean reverse cases in the permuted decayed condition, the median advantage over the best single block in each fit was 43.74, 50.28 and 46.08 points by table. Median paired reductions in energy outside the designated input across the three nontrivial blocks were 39.40, 42.13 and 43.18 points relative to no decay. Both [predictions](metrics/factortable_blockgates_001.csv) passed. A single-block replacement sufficed in some structured fits. For instance, the second integrated block alone recovered all 20,184 taught completions in the first cyclic decayed fit. See [geometry](metrics/factortable_blockenergy_001.csv) and [all individual replacements](metrics/factortable_blockdetail_001.csv).
* **Competing explanations.** At 8,000 the same permuted decayed condition exceeded even the better retrospective decoder given one specific donor identity and the other donor's ordinary decision. Clean median gaps were 37.28, 34.76 and 36.11 points. With all cases they were 40.75, 38.01 and 40.17 points. [Both predictions](metrics/factortable_labelgates_001.csv) passed. Even the stronger descriptive competitor, choosing which identity to inspect as a function of both decisions, trailed every such fit. The sample-specific upper bound allows an arbitrary lookup trained on every evaluation answer under the stated input restriction. It does not cover complete logits or other paired features. [Exact-weight scores and collision counts](metrics/factortable_labeldetail_001.csv).
* **One shared set of prefixes.** At 8,000 every feasible matching on each table, at all three starts, met both numerical requirements for the permuted decayed arm. Using only 23 unsupervised prefixes gave at least 247/300 learned labels and at most 13/114 reserved rule answers. The respective median advantages in average learned recovery were 76.31, 77.92 and 77.31 points over no decay and 69.66, 72.00 and 73.04 over the fixed random split. All [primary and later median criteria](metrics/factortable_trans_summary_001.csv) passed. At 32,000 the minimum across those shuffled fits fell to 211/300 and only seven of nine retained the result on every matching. At the same endpoint eight of nine regularized structured fits reached ≥90% correct on both panels under *every* matching. [All fits and cuts](metrics/factortable_trans_scores_001.csv) · [Joint histograms, part 1 of 9](metrics/factortable_trans_hist_001.csv). This is recombination of states by an examiner, with no independent instruction-following test.

**Subsequent limits.** [FREEDONOR](FREEDONOR.md) uses the same monitor grid and permits independent donor selection. Five of nine regularized permuted fits have attained counterexamples to the stronger claim at 8,000. The earlier matching statement stands. [Table and plot reconstruction](factortable_exhibits.py) reads only the public tables.

## Reproduce

Run in this directory. Use an assertions-enabled CPython with a writable empty scratch directory WORK outside the repository for all fitting and neural replay. Replace WORK with that path. Use only checkpoints you trust. No private weights or data are needed. The reference system used 64-bit Windows 11 build 26300, CPython 3.13.14, NumPy 2.5.5, PyTorch 2.14.1+cpu and single-threaded kernels. Numerical and state hashes are strict same-stack checks. The first block needs no training.

```text
python -I -B -c "import sys,os,unittest; sys.path.insert(0,os.getcwd()); unittest.main(module=None)" test_crossgrid test_factortable test_blockswap test_labeldoor test_transversal
python -I -B crossgrid.py
python -I -B factortable_grade.py
python -I -B blockswap_grade.py
python -I -B labeldoor.py
python -I -B labeldoor.py --reverse
python -I -B transversal_grade.py
python -I -B transversal_grade.py --reverse
```

Run each entry below in its own fresh process. The default exporters compare against the archived evidence, leaving the reference files intact. Regrade afterwards. These results include 46,116 trajectory samples and 108 new checkpoints under test. All 36 training runs included a deterministic ten-step restart check from update 100.

```text
python -I -B -u factortable_train.py WORK
python -I -B factortable_exam.py WORK exam
python -I -B factortable_exam.py WORK reverse
python -I -B factortable_exam.py WORK export
python -I -B blockswap_run.py WORK exam
python -I -B blockswap_run.py WORK reverse
python -I -B blockswap_run.py WORK export
python -I -B transversal_run.py WORK exam
python -I -B transversal_run.py WORK reverse
python -I -B transversal_run.py WORK export
```

The new cohort used 1,152,000 updates excluding replay. Total fit process time 18,865 s, per-fit times summed 18,787 s. Main exam, reverse and export took 214, 195 and 25 s. The fitting and exam directory used 186,779,894 bytes. Both traversals together reproduced 58,069 occupied joint bins in the matching study. Supplementary compute stayed inside the separate limits. Incremental billed cost USD 0. A Windows priority handle error stopped an initial invocation before fitting as [documented](FACTORTABLE.md). No fit was removed.

For the 15 older [GROVER](GROVER.md) models use a separate root, replacing I/ARM with each of 1, 2 and 3 crossed with rc, raw, gru, plain and shuffled. Finish all fits and checks before comparing. The public comparison ignores volatile file hashes and timings, verifying numerical digests and choices. Verification on the stored archive passed for 19,215 trajectory rows, 255 snapshots, 342 mask instances and 17,324,163 symbols in 216 s. A preliminary comparison used a nonexistent column name for the restart digest. Correcting the field to `restart` permitted the full check without changing the source record.

```text
python -I -B -u grover_run.py WORK fit I/ARM
python -I -B grover_run.py WORK check I/ARM
python -I -B factortable_legacy.py WORK
python -I -B crossgrid_replay.py WORK --refit
```
