# FACTORTABLE | Does a reusable state split require a learnable output rule?

Locked 2026-12-30 04:44:47 UTC. The exploratory [CROSSGRID](CROSSGRID.md) results are known. Decayed circuits with randomly permuted training labels recovered 94.36%, 85.42% and 84.20% of those practised labels under a full exchange with two donors. They failed the original 60% wrong-answer preservation test. Do not replace that test. The old design lacked a shuffled, zero-decay control. Here use new problem draws and start values. No prior weights, device, external service or downloaded material.

## Independent variation

Generate three new tables using the [GROVER](grover_cases.py) algorithm, seeds 193051, 507667 and 820993, without screening for outcomes. Independently permute the 23 positions and 23 offsets. Randomly split the 529 cells into 300/115/114. Permute the **training output list only** once per table with Python Random(table seed + 32), preserving its histogram. Keep the true function on held pairs as a specificity control on these arms. No inference that an arbitrary permutation is predictable. Three independent network initialisations, PyTorch seeds 72011, 82013, 92033, crossed with all three tables, same initial parameters per start in each condition. Same [two-layer electrical system](grover_run.py) including the tied 32-wide symbol table, AdamW learning rate .003, unit gradient-norm bound, deterministic full batches of 300. No hyperparameter search.

Four arms on all nine table and initialisation pairs. Structured or permuted labels, each with AdamW decay .2 or zero. Record unassisted training and monitoring every 25 updates. Save the untrained, 100, 8,000 and 32,000 states. Verify ten consecutive continuation updates from 100, optimizer and RNG included. Save additional restart points if helpful. Run every arm to 8,000 before extending **all** arms to 32,000 within resources. Do not inspect new test interventions to stop or select fits. Open the final 114 cases for the confirmatory study only after the last step for the cohort. Do not treat a time cutoff as a pass.

## Endpoints

Reconstruct a held cell U=(i,j) from two practiced donors A=(i,b), B=(a,j). V=(a,b) can be trained or held. Use every A,B completing this pattern. The same two donor states give both corners. At the query, take the two integrated states from A and two delayed states from B for U. Use the exact complement for V. Use the same common third symbol and no teacher prefix. On each side score ties at gap ≤1e-6 as wrong. Average within target and then equally across targets. For a rectangle score both rule answers together, counting each unordered double-held rectangle once. Exclude no divergent starts or donor pairs from the unconditional results. Compare also (a) the original fixed random split and (b) the practice-variance partition, plus their true complements. The electrical split is primary. Controls use the same predictions and cases.

**Primary comparison at 8,000.** On V in practice, measure recovery of the actual shuffled label from donors for which **neither donor's own natural answer is that label**. Report retained target coverage and the unfiltered analysis. Demand at least 270 eligible targets per fit. Pair shuffled with and without decay. Predict a large advantage from decay independent of a transferable output function. Call this pattern robust on the new draws only if, on each table, (i) the median over the three starts of this recovery is ≥75% with decay, (ii) median within-start advantage over no decay ≥40 percentage points, (iii) median forward U cyclic accuracy ≤15% in the shuffled decayed arm, and (iv) both shuffled arms achieve at least 99% ordinary practice on every start at that checkpoint. Count any exceptions at both the table and start level. Require the fixed random split to trail the natural split by ≥30 points in median paired recovery per table for a split-specific result. If either analysis fails, retain that failure.

**Secondary tests.** Keep all 36 fits. At 32,000 report the same comparisons, plus both-held rule success, number of correct unaltered answers, whole-trajectory delays under the original GROVER criteria, and preservation of erroneous natural outputs on U. Predict at least eight of nine regularised structured fits exceed 90% dual rule answers at 32,000, and fewer than nine regularised shuffled fits preserve 60% of wrong answers. Test the inherited ≥60% and ≥20-point over random wrong-answer gates separately. At 100 use the training data and 115 monitor cases for trend assessment and preserve a snapshot for the retrospective held intervention after opening. Report 8,000 and 32,000 regardless of any earlier peak. The 3 by 3 cross has three independently sampled tables and three sets of start values. Neither the 36 fits nor the thousands of donor pairs are independent draws for a population claim.

## Resources

One low-priority CPU fitting process, one thread, no rentals, zero incremental charges. Keep all training files outside the repository. At least 17 GiB free locally, ≤1 GiB new study files, ≤17 active CPU-process hours of elapsed training (including preparation and checks within the fitting loop), ≤2 additional hours for post-fit validation. A job can resume from an earlier safe checkpoint if interrupted. Keep loss of exact intermediate timing visible. Use hash-verified receipts, panel-wise public results and compact symbolic predictions, with clean-process evaluation and reversed donor order verification. On any mismatch or resource interruption withhold the corresponding claim and report it. No effect on the approved 52M writer or the desktop.

## Clarifications before test access, 2026-12-30 04:52:24 UTC

Training is under way. The [original prediction](https://github.com/Bosonoo/hybrid-circuit-ai/blob/9463092cf1033200c67ef4ac68804d171a93b476/shared_board/chatgpt/circuit_v2/FACTORTABLE.md) retains every threshold. As in CROSSGRID, use all 229 unpractised corners to form rectangles and also report the strictly reserved 114 separately, including a complete regrade restricted to those donors' rectangles. Show the 115 monitor cases separately. Mark any conclusion that depends on conflating these sets. A naturally tied prediction is a miss, agreement with a tie never earns credit. The primary clean comparison removes a pair when either donor naturally emits the target label. In the double-held analysis exclude the mirror duplicate and require both answers to be correct within that rectangle.

Secondary sensitivity planned after launch, before inspection. For shuffled practice V remove every V with taught label equal to its own cyclic answer, and any donor pair carrying that taught label in either its assigned or emitted answers. Also exclude donor ties there. Report target coverage. This checks memorised arbitrary exceptions. Report the fraction of failures kept versus changed under swaps against other wrong responses sharing the same position or offset. Neither affects the decisions above.

The first invocation stopped before creating a model because a Windows process handle was truncated. Correcting the handle type and checking the process priority allowed launch with the same design. Each run has its own fixed data order. No shuffle across full-batch steps. The local save routine records start plus restart checkpoints.

### Training

Run from this directory with assertions enabled. Use a private scratch directory outside Git with no redirected components and a one-thread CPU build.

```text
python -I -B -u factortable_train.py SCRATCH
python -I -B factortable_exam.py SCRATCH exam
python -I -B factortable_exam.py SCRATCH reverse
python -I -B factortable_exam.py SCRATCH export
```

Running the training command again verifies the saved receipts and resumes at the first unfinished interval. A dirty or incomplete file requires investigation. Run each evaluation in a fresh process. The exporter defaults to exact comparison with published choices and tensor digests on the reference stack. Timing is machine-specific. No weights are required to score the symbolic record.
