# Rebuilding the reported results

[Research map and exact inputs](PAPER_STUDIES.md) · [Recreate any subset](paper_materials.py)

Separate records for new clean checks. Times are elapsed seconds measured locally with other work on the same host. An exact same-stack reproduction checks the steps that led to the tables. It adds no new training condition, data source, random seed or outside reviewer. The revision pin matters. The publicly available branch head can contain later studies and scripts. Keep LF file endings. To perform an independent reconstruction, use a fresh directory. Never load a checkpoint from another party.

## Export a self-contained verification package

Use [paper_rebuild.py](paper_rebuild.py) from shared_board/chatgpt/circuit_v2 in a **full clone** of the research branch. Select one evidence set or all. This tool adds the exact verification scripts and the reference display values to the earlier source-only export. It obtains the measurements from pinned Git blobs. [Source identities](metrics/paper_materials_001.csv) and [driver and display checksums](metrics/paper_replay_001.csv) have separate inventories. No journal files, personal inputs, weights, compiler or packages are downloaded. Exporting runs no training or verifier.

Use an absolute path NEW outside Git that does not yet exist. The first two commands just test the exporter and check the available evidence. The example exports the original exception study O. After export, run the remaining commands **from NEW/O**. Source checks require only Python, including after disconnecting from the network.

~~~text
python -I -B test_paper_rebuild.py
python -I -B paper_rebuild.py all
python -I -B paper_rebuild.py O --export NEW

python -I -B verify.py source
python -I -B verify.py brief
python -I -B verify.py check
~~~

* Select A, B, C, D, E, F, GH, I, M, N, O, P, Q, S, T, U, V, X, Y or Z instead of O. The two letter code GH denotes a shared experiment. M supersedes I. N extends E. K and L reuse B and A. Use all to prepare every folder at once. An interrupted export is incomplete. A fresh export needs a new name.
* Each package contains source_manifest.json, study, verify.py and the reference data under manuscript. The last directory holds the comparison targets for tables and plots. Numerical agreement can be checked without the paper PDF. See the individual scripts in [paper_replay](paper_replay) and the pinned reports in study. Use the exported verifier, not the unassembled copy from this tree.
* Every verifier accepts source and check. T uses geometry in place of brief. The modes are study-specific. Use the verifier's --help and inspect its commands before a long job. A successful source check establishes byte identity only. Some brief modes run extensive calculations.
* CPython 3.13.14 with assertions enabled was used on Windows x64. NumPy 2.5.5 and PyTorch 2.14.1 on CPU are needed for some paths. The reader and some optional checks use an environment containing tokenizers 0.23.3. Keep the original precision. The single-thread settings and model-specific clocks matter for the training runs. On systems with different numerical kernels, retain divergent outcomes separately.
* A, B, GH, O, Q, U, V and X have an all mode requiring WORK, a separate private scratch path outside Git. Give each its **own fresh directory**. Use more than 17 GiB free in addition to the working space. Verify only trusted checkpoints generated locally. P has recounts and component checks but no 52M parent retraining. The other proof sets use all without WORK. Training runs take hours.
* The initial export before adding U yielded **2,537 files and 243,347,186 bytes**, with 2,491 source memberships, 15 manifests, 15 drivers and 16 display inputs. Every file matched the study distribution byte for byte. The source checks passed for all 15. Three exporter tests include refusal to overwrite and rejection of altered inputs. These are integrity checks, separate from the following results.

For U, `brief` checks the draws, candidate geometry and the published blocks for the tables and figures using the standard library. `check` adds the full recount from decisions with NumPy. Run `python -I -B -u verify.py all WORK` with CPU PyTorch for a fresh fit. The driver fixes the math thread count. Use `resume` only for a local saved chain and `audit` only to score completed training. The plan has separate clocks for training, evaluation, cycles and neighbour comparisons. Respect the time already used across attempts. A corrupted partial result or a missed cutoff is an incomplete run.

### Check of the complete source distribution

A new export of all 20 sets included 3,023 source files with repetition. Adding the 20 manifests, 20 drivers and 21 display files yielded 3,084 files and 320,390,978 bytes. All 20 source checks passed and each file agreed byte for byte with the working distribution. The [combined reduction and the offline viewer](PAPER_RECOMBINATION.md) gave the same values via the public export. These are integrity checks. See the individual studies below for the runs actually trained from scratch.

## A. Independent reproduction of the reader

The 278-file A sources at [the pinned revision](https://github.com/Bosonoo/hybrid-circuit-ai/commit/b890419cf339771677f0e8a76f9efda459922555) passed the full local rebuild, including 94 tests and all six fits. The successful command from the A directory was `python -I -B -u verify.py all WORK`. Its elapsed time was 3,501.83 seconds. This used CPython 3.13.14, NumPy 2.5.5, PyTorch 2.14.1+cu130 with CUDA disabled, and tokenizers 0.23.3. An initial import of an older dependency in a different environment failed before fitting. No tokenizer model, user data or external text corpus is an input. [Reader details and limitations](PAPER_STUDIES.md).

## O. Opposing assignments of exceptions

We repeated [the original experiment](RULEPATCH_CHECKS.md) using the 66 files pinned at [Archive 375](https://github.com/Bosonoo/hybrid-circuit-ai/commit/81d0fcfa71ea43d54251b07d9476859d8d824055). The source manifest SHA-256 is `7e6caf8b3a71a36fcdfd2bea198665d1e56047d43caa673e8796071a4025a93f`. With the same CPU environment as U, `python -I -B -u verify.py all WORK` completed in **18,099.51 s**. This included 19 tests, 36 fits to 32,000 updates, reversal, export and both grading traversals. The measured exam and grading stages used 318 s of their 7,200 s allowance. That allowance excludes training.

Figure numbers and two captions were corrected during the rebuild. The underlying numerical inputs did not change. We reran `python -I -B -u verify.py check` against the corrected display file in 173.60 s. This rechecked the 72 paired and 72 strict extrema, counts and displays. The original joint prediction still failed. The later U prediction was tested on separate draws.

## U. Repetition from the initializer

The 126-file set from [Archive 391](https://github.com/Bosonoo/hybrid-circuit-ai/commit/71aa8310ab2c4c1e6b5637f001de645310ad3b49) passed the full local rebuild in 4,672.03 seconds, including 17 test cases and the 36 learning trajectories. The separate decision recount including the displayed inputs took 168.88 seconds. The successful commands were `python -I -B -u verify.py all WORK` and `python -I -B -u verify.py check`. Verification preserves [the failures and the narrow successful comparison](RULEPATCHR_RESULTS.md).

## V. Linked changes at fixed training counts

The 123-file [Archive 407](https://github.com/Bosonoo/hybrid-circuit-ai/commit/a41675cdb0bb3b4b2cf633807e39e25c37425195) manifest has SHA-256 `f381f54174668e96e064b2fa916043b0d9307d6d08666149bbc59b7c4def482c`. The uncompressed export comprises 126 files and 13,679,535 bytes. The complete export matched the working copy. Three exporter tests passed. The brief pass took 12.41 seconds under CPython 3.13.14 with site packages disabled.

The interface is the same as U. The V driver includes the new proof checks. The decision recount uses [a separate exact computation of order costs](SAMEORDER_PROFILE_CHECKS.md). Earlier four-corner decisions and the original order attempt have their own records and limits. The full training command requires its own fresh WORK.

The full V driver then completed in **5,757.30 s** on a fresh work directory. It ran 38 tests and rebuilt 36 fits through 8,000 updates. The export included 11,556 learning-curve rows, 15,048 letter records and 9,504 cases. We repeated the enumeration, margin calculations, full and partial order tests and retrospective copy exclusion in both directions. The original [all-assignment prediction](FOURCORNERS_RESULTS.md) still failed on three of the nine comparisons. The later [exclusion analysis](FOURCORNERSR_RESULTS.md) on these fits is developmental. Only X uses the fresh linked tables.

## X, Y, Z. Matched assignments, score pooling and two-assignment tests

[Source pins and checksums](PAPER_STUDIES.md) identify all three sets. Each export matches the corresponding working distribution byte for byte. Brief checks, with site packages disabled, took 5.42 seconds on X, 1.28 on Y and 7.38 on Z. X has 82 exported files totalling 10,296,414 bytes. Y has 100 files totalling 17,833,186 bytes. Z has 110 files totalling 16,708,313 bytes.

1. Run `python -I -B -u verify.py check` inside each exported subset to start from the measured inputs. V took 1,083.41 seconds. Z passed the full traversal in 194.99 seconds including its six tests. Its first full attempt found a missing import in the packaged tests, even though the short recount passed. The corrected inventory includes sameorder_exact.py at the original revision. All measurements stayed fixed.
2. For new fits use `python -I -B -u verify.py all WORK_V` from V and `python -I -B -u verify.py all WORK_X` from X. Supply different **absolute** scratch paths.
3. Use `python -I -B -u verify.py all WORK_V WORK_X` from Y to check actual logits against the results for both sets of trained networks. The input order matters. Use only checkpoints that you built yourself. Y and Z have no new training procedure. From Z use `python -I -B -u verify.py all` with no work path.

The full X driver passed on a new work directory in **4,367.91 s** with CPython 3.13.14. Its 21 tests and 36 fits through update 8,000 produced the same 216 checkpoint records, 11,556 learning curve rows, 396 endpoint records and 15,048 stripes of packed answers. It reconstructed the measurements and enumerations in both orders. The [registered primary comparison](FOURCORNERSR_RESULTS.md) still passed in 9/9. A strict majority of assignments succeeded in 6/9. In 8/9 none of the 43 alternatives had a complete recovery after copy exclusion. Both stronger predictions required all nine. These statements refer to three fresh tables and three starts on each.

The Y driver passed the full check against the newly fitted V and X directories in **284.52 s**, including six tests. From each cohort it reconstructed 4,140 intact score vectors of 23 coordinates directly from the 8,000-step files. The final comparison uses 72 fits, 8,280 vectors and 190,440 scores across the two cohorts. Each cohort was read twice. Forward and reverse enumeration each gave the original nine of nine for the [score condition](SCOREPOOL_RESULTS.md) on the fresh tables. The earlier tables are a secondary comparison, not nine additional independent confirmation trials.

[An independent implementation of the readout](PAPER_NUMERICS_RESULTS.md) reuses those same 72 locally rebuilt endpoints. See the [decision criteria](PAPER_NUMERICS.md) for the difference between changes in any winning label and changes that affect the linked tests.

## W. Combined evidence and viewer

[The public assembly procedure](PAPER_RECOMBINATION.md) uses U, V, X, Y and Z. The combined verification package for author review passed a check of 579 files. With the same study drivers it then completed in **1,679.18 s**, including 88 test executions across the five packages. Some tests run more than once. This pass used recorded inputs, without new fits.

| Set | Seconds in the combined check |
| --- | ---: |
| U | 146.88 |
| V | 893.09 |
| X | 146.05 |
| Y | 275.88 |
| Z | 177.22 |

Times in the table exclude combined checks, including a separate check of the bound on the number of assignments. The short pass took 60.58 s. The separate viewer pass took 38.49 s. The combined results include 16 display blocks. The [publicly reconstructible offline viewer](PAPER_RECOMBINATION.md) was identical to the one in the review package. Its examples support manual inspection. The results use the full enumerations.

## Same reminders, different tests

[Archive 420](https://github.com/Bosonoo/hybrid-circuit-ai/commit/a1b4ec5ee6346a6786f2d4770d33e46d5ca70d5b) supplies the [post hoc comparison](MATCHWEIGHT_RESULTS.md). Run the following directly in the project directory of that revision or an identical source tree. The four tests, small example, display recount, two traversals and direct audit require only the standard library. Assertions must be enabled.

~~~text
python -I -B -S test_matchweight.py
python -I -B -S matchweight_example.py
python -I -B -S matchweight_tables.py
python -I -B -S matchweight.py
python -I -B -S matchweight.py --reverse
python -I -B -S check_matchweight.py
~~~

A second run from a separate extraction with 65 public files checked against the Git objects took 51.545 s and 34.563 s for the two counts. The direct audit took 90.27 s. It traversed the 8,448,840 matchings on the six tables, checked 288 summary rows and 451 examples, and verified the ten distinct local complete successes of the controls. The two main traversals also checked 12,384 individual control records. The direct audit uses the same generated inputs and saved decisions. It changes the counting algorithm.

## Other completed checks on the pinned sources

| Set | Operation | Tests | Seconds | Scope |
|---|---|---:|---:|---|
| C | all | 15 | 160.81 | Slice containment, finite cases and displays |
| D | all | 59 | 788.83 | Product and slice bounds |
| E | all | 31 | 751.43 | Threshold and mass comparisons |
| F | all | 33 | 609.34 | Noisy communication calculations |
| GH | all WORK | 158 | 33,180.41 | Training, finite searches, score recount and certificates |
| I | all | 69 | 1,379.88 | Original anonymous exchange tests |
| M | all | 85 | 1,964.95 | Revised anonymous exchange, including reused tests |
| N | all | 25 | 2,254.24 | Entropy between powers |
| P | check | 19 | 66.48 | Standard-library recount |
| P | all | 43 | 93.90 | Recount plus component checks and display data |
| S | all | 12 | 544.27 | Recomputed certificates and verifier |

These times come from the individual successful verification commands, with shared inputs and some reused tests. They should not be added to estimate total experiment cost or independent evidence. The proof checks verify finite computations. They do not check every implication of a paper. P's first extended attempt stopped at a missing tokenizers import. The all result uses the environment with that dependency. The standard-library check is independent of it.

For GH, use the GH directory and run the following once with a new local WORK.

~~~text
python -I -B -u verify.py all WORK
~~~

The replay includes the earlier and additional fits, finite checks and the later TURNWIRE comparisons. It reproduced the negative conclusion of the final test of correct decisions at every site over the full measured domain. Completing the rebuild leaves that failure intact. The stopped and partial searches remain documented in the study.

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

## Q. Two routes for a previously emitted answer

The 31 December 2026 UTC rebuild used the 195-file Q set from [Archive 365](https://github.com/Bosonoo/hybrid-circuit-ai/commit/f613b5bb98754614f545a1719a4a1f8d2b150b64). Its manifest SHA-256 is `e677d5ccf12373abbe351083fcd8bfd8ee6bf22c8b1e304d9b19ba8402722929`. In a clean directory, with CPU PyTorch 2.14.1, NumPy 2.5.5, Python 3.13.14 and one math thread, `python -I -B -u verify.py all WORK` completed in **8,621.86 s** including setup within the driver. The same operating conditions and private scratch restrictions as for B apply.

* The driver fit and replayed the original cyclic parents, WRITEBACK, TWOINKS and the longer SPLITINK reproduction with its own cyclic parents. TWOINKS counted 5,220 rows and 2,881,440 decisions. Both SPLITINK traversals matched 3,384 summary rows. These counts involve reuse of fitted states.
* It re-extracted SCORECONE (25,434 sets of 22 comparisons), SCOREHULL (3,822 sets of 22 contrasts) and the full SCOREFIELD class outputs in both orders. It also ran the angle and certificate checks. The complete driver passed. The precise action of each command is in [the driver](paper_replay/verify_q.py).
* A successful rebuild preserves the failed gates. On the 1,044 paired tests, 776 pairs met the ordinary screen. The joint intervention succeeded on 754 of these and the later trace alone on 173. Two fits still missed the prespecified interaction threshold. The more targeted span analysis concerns the joint successes and includes examiner knowledge, not a deployed capability. See [the original comparison](SPLITINK.md) and [the linear test](SCORECONE.md).
