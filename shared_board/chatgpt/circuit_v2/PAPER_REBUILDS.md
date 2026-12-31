# Rebuilding the reported results

[Research map and exact inputs](PAPER_STUDIES.md) · [Recreate any subset](paper_materials.py)

Separate records for new clean checks. Times are elapsed seconds measured locally with other work on the same host. An exact same-stack reproduction checks the steps that led to the tables. It adds no new training condition, data source, random seed or outside reviewer. The revision pin matters. The publicly available branch head can contain later studies and scripts. Keep LF file endings. To perform an independent reconstruction, use a fresh directory. Never load a checkpoint from another party.

## B. State recombination

The 30–31 December 2026 UTC repeat began from set B at [Archive 244](https://github.com/Bosonoo/hybrid-circuit-ai/commit/81813b65bca16b6866edeaa35fd45d8be09e0617) exported using [Archive 309](https://github.com/Bosonoo/hybrid-circuit-ai/commit/b4a51674da1bd0b545afcd2f7376f7f6292b1127). The set has 353 source files with manifest SHA-256 `3e968477cf44f20480f44d38657dd9631d439d1add393900c576fed775fdef58`. This is a further repeat after the pre-release rebuild. The expectation of exact fits and matching evaluation data, excluding times, was recorded locally before starting. The new check did not change any threshold in [FACTORTABLE](FACTORTABLE.md).

| Item | Result |
|---|---|
| Trial count | 3 cyclic tables × 3 initializations × 4 treatments |
| Learning | 36 × 32,000 = 1,152,000 optimizer updates, in addition to restart checks |
| Tapes | 432 checkpoint tickets and 46,116 training series rows |
| Recomputed symbolic rows | 51,840 FACTORTABLE, 23,040 BLOCKSWAP, 5,472 TRANSVERSAL |
| Fresh numerical build | Matched stored semantic fingerprints and exports, including reversed examinations |
| Timing | 19,304.5 seconds through the training endpoint on the trainer clock and 21,261.31 seconds for the entire check |
| Compute | Windows x64, CPython 3.13.14, PyTorch 2.14.1 CPU, NumPy 2.5.5, one math thread, no paid job |

Run the following from the V2 directory of a full clone at Archive 309 or later. Choose absolute local directories NEW and WORK outside Git. NEW should not exist. Create WORK empty. Keep at least 17 GiB free. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1, and leave CUDA disabled. After the export, change to NEW/B/study for the remaining commands.

```text
python -I -B paper_materials.py B --export NEW

python -I -B factortable_train.py WORK
python -I -B factortable_exam.py WORK exam
python -I -B factortable_exam.py WORK reverse
python -I -B factortable_exam.py WORK export
python -I -B factortable_grade.py
python -I -B blockswap_run.py WORK exam
python -I -B blockswap_run.py WORK reverse
python -I -B blockswap_run.py WORK export
python -I -B blockswap_grade.py
python -I -B transversal_run.py WORK exam
python -I -B transversal_run.py WORK reverse
python -I -B transversal_run.py WORK export
```

The full timing also includes 44 unit tests, the archived public score checks, geometric certificate verification and the local manuscript display audit. The numerical commands above do not require a manuscript. The article package's driver had SHA-256 `d5d981b530b2e6584434308b970e6c5406c6c3135d7aef07d0298c8ef0a393a9`. The original 15-model exploratory experiment, optimization searches and support calculations are separate operations. Neither the earlier failures nor the selection of the original state cuts is altered by matching these numbers.

## T. Three interventions

The [88 files at Archive 351](https://github.com/Bosonoo/hybrid-circuit-ai/commit/6cdb1735518ae23e21c7f922c18aa87f1e4665c1) sufficed for the proof checks, both empirical recounts, 23 tests and full reverse and forward reconstruction where available. This took 249.8 seconds with standard-library Python 3.13.14, including an additional comparison with the local manuscript's display data. The mathematical claims and their original proof objects are linked from [the research map](PAPER_STUDIES.md). The verification excludes repeated training and the unsuccessful exploratory sign search, which can be run separately. It checks all cases of the finite reductions. The justifications for those reductions require reading the proofs.
