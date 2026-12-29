# Historical record recovery

Updated 29 December 2026 UTC for Archive 184. This is an inventory of one affected group of early experiments. The denominator is **805 files in 134 study folders**. It does not count models, seeds or all V2 experiments. The separate local catalogue includes the current training studies.

**398 files match their original size and SHA-256**. The first pass verified 333. Two later passes recovered 28 and 37 more. The 65 reconstructions account for 1,754,012 bytes. In total, 300,375,089 of 1,081,167,419 bytes match. All 122 recorded settings files are accounted for. Of the 134 folders, 24 have every recorded file and 110 have some of them.

| Study | Folders | Files | Earlier matches | Rebuilt exactly | Still missing | Missing bytes |
|---|---:|---:|---:|---:|---:|---:|
| AUTHORSHIP | 15 | 69 | 33 | 6 | 30 | 83,556,536 |
| CROSSORDER | 2 | 30 | 0 | 22 | 8 | 17,570,210 |
| FOOTHOLD | 9 | 27 | 18 | 0 | 9 | 68,110,365 |
| PROOFWORD | 9 | 99 | 32 | 3 | 64 | 51,565,510 |
| SIDELIGHT and SIDELIGHTR | 9 | 99 | 43 | 7 | 49 | 41,672,780 |
| PENPAL | 6 | 30 | 0 | 12 | 18 | 43,205,062 |
| Other earlier studies | 84 | 451 | 207 | 15 | 229 | 475,111,867 |
| **Total** | **134** | **805** | **333** | **65** | **407** | **780,792,330** |

## Which results can be checked?

Use a checkout of this revision in `shared_board/chatgpt/circuit_v2` and a standard Python 3 interpreter. The historical source hashes are part of the test. A later change to those sources can legitimately fail the check.

```sh
python -I -B recovery_audit.py
python -B -m unittest -v test_recovery_audit
```

[The verifier](recovery_audit.py) reads the public tables and the source files as data. It constructs 28 records in memory and writes nothing. It needs no checkpoints, private logs, machine learning libraries or downloads.

* **CROSSORDER** covered two courses on the first 52M start. The 22 records (140,036 bytes) comprise two settings files and four stages with five files each. The stages have start and finish receipts, a result, a step and gradient log, and a ten-step restart proof. See [configurations](metrics/crossorder_training_01.csv), [deck](metrics/crossorder_decks_01.csv), [attempts](metrics/crossorder_attempts_01.csv), [updates](metrics/crossorder_updates_01.csv), [steps](metrics/crossorder_steps_01.csv), [gradients](metrics/crossorder_gradients_01.csv) and [parent records](metrics/scriptorium_runs_01.csv).
* **AUTHORSHIP** covered the owner and writer variants on three 52M starts. All six fit logs (47,728 bytes) record updates 101–1,024, with a restart check at 110. See [runs](metrics/authorship_runs_01.csv), [step summaries](metrics/authorship_steps_01.csv) and [gradient checks](metrics/authorship_flow_01.csv). The earlier stages are separate. Their individual restart losses cannot be inferred from averages.
* The remaining 37 matches used additional local information. Ten are probe restart records, twelve are PENPAL settings or headers and fifteen are settings for other earlier controls. They remain in the private recovery register.

The verifier checks original per-record digests and, for each group, hashes the sorted lowercase SHA-256 strings of the original records concatenated without separators. It retains duplicate digests. It reproduces the trainers' Windows line endings even on Unix. [Six tests](test_recovery_audit.py) cover successful reconstruction and rejection of a missing step, a changed gradient, mixed seeds, a newline change and a duplicated record. This checks the historical records. It does not repeat training, run a model, reproduce a new score or establish that a checkpoint can resume.

## What remains unavailable?

The 407 missing files break down into 279 measurements, 45 states, 36 generated outputs, 16 training saves, 9 evaluation archives, 12 receipts and 10 learning records. Earlier extension-based counts combined the saves and evaluation archives into one group of 25. Checking the producing code and the recorded hashes separated them.

| Kind | Quantity | How to identify it |
|---|---:|---|
| AUTHORSHIP training saves | 12 | Six step-100 and six step-1,024 deltas and optimiser states, each dependent on a base. See [checkpoint column](metrics/authorship_runs_01.csv). |
| CROSSORDER training saves | 4 | Two step-60 and two step-240 goal and optimiser saves. See [file column](metrics/crossorder_updates_01.csv). |
| FOOTHOLD evaluation archives | 9 | Diagnostic arrays written by the [examiner](foothold_run.py). See [trace column](metrics/foothold_receipts.csv). |

Of the missing paths, 276 have entries in the original measurement index. For at least 106 more, a corresponding study table records the expected digest. Those 106 paths cover 92 distinct digests and include the 25 above, four sampling logs, three INTERLUDER replays, six LASTSAY exam or replay files, 38 states and 30 outputs. The other 25 belong to PROOFWORD reading seed 3. The checked reading tables here have seeds 1 and 2. No recovery credit is awarded for a digest without the bytes.

Private records, model states, original paths and generated text stay outside the repository. The local catalogue distinguishes enumerated folders, individually checked files and missing records. Retain prior receipts and snapshots when adding matches. Verify a proposed copy in full against its original size and hash before marking it recovered. For the public archive and its inventory, see [Find and verify a study](PUBLICATION.md#find-and-verify-a-study).
