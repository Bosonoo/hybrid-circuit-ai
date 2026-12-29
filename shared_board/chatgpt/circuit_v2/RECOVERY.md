# Historical record recovery

Updated 29 December 2026 UTC for Archive 190. This is an inventory of one affected group of early experiments. The denominator is **805 files in 134 study folders**. It does not count models, seeds or all V2 experiments. The separate local catalogue includes the current training studies.

**408 files match their original size and SHA-256.** The first pass verified 333. Later passes recovered 28, 37 and 10 more. The 75 reconstructions account for 2,370,934 bytes. In total, 300,992,011 of 1,081,167,419 bytes match. All 122 recorded settings files are accounted for. Of the 134 folders, 24 have every recorded file and 110 have some of them.

| Study | Folders | Files | Earlier matches | Rebuilt exactly | Still missing | Missing bytes |
|---|---:|---:|---:|---:|---:|---:|
| AUTHORSHIP | 15 | 69 | 33 | 6 | 30 | 83,556,536 |
| CROSSORDER | 2 | 30 | 0 | 22 | 8 | 17,570,210 |
| FOOTHOLD | 9 | 27 | 18 | 0 | 9 | 68,110,365 |
| PROOFWORD | 9 | 99 | 32 | 3 | 64 | 51,565,510 |
| SIDELIGHT and SIDELIGHTR | 9 | 99 | 43 | 7 | 49 | 41,672,780 |
| PENPAL | 6 | 30 | 0 | 12 | 18 | 43,205,062 |
| TURNKEY | 6 | 24 | 5 | 7 | 12 | 56,535,857 |
| Two early sensor comparisons | 2 | 18 | 0 | 6 | 12 | 15,937,090 |
| Other earlier studies | 76 | 409 | 202 | 12 | 195 | 402,021,998 |
| **Total** | **134** | **805** | **333** | **75** | **397** | **780,175,408** |

## Which results can be checked?

Use a checkout of this revision in `shared_board/chatgpt/circuit_v2` and a standard Python 3 interpreter. The historical source hashes are part of the test. A later change to those sources can legitimately fail the check.

```sh
python -I -B recovery_audit.py
python -B -m unittest -v test_recovery_audit
```

[The verifier](recovery_audit.py) reads the public tables and the source files as data. It constructs 34 records in memory and writes nothing. It needs no checkpoints, private logs, machine learning libraries or downloads.

* **CROSSORDER** covered two courses on the first 52M start. The 22 records (140,036 bytes) comprise two settings files and four stages with five files each. The stages have start and finish receipts, a result, a step and gradient log, and a ten-step restart proof. See [configurations](metrics/crossorder_training_01.csv), [deck](metrics/crossorder_decks_01.csv), [attempts](metrics/crossorder_attempts_01.csv), [updates](metrics/crossorder_updates_01.csv), [steps](metrics/crossorder_steps_01.csv), [gradients](metrics/crossorder_gradients_01.csv) and [parent records](metrics/scriptorium_runs_01.csv).
* **AUTHORSHIP** covered the owner and writer variants on three 52M starts. All six fit logs (47,728 bytes) record updates 101–1,024, with a restart check at 110. See [runs](metrics/authorship_runs_01.csv), [step summaries](metrics/authorship_steps_01.csv) and [gradient checks](metrics/authorship_flow_01.csv). The earlier stages are separate. Their individual restart losses cannot be inferred from averages.
* **TURNKEY** recovers six run summaries (8,488 bytes) for the Greet and Relax comparisons on starts 1–3. It uses the [synthetic screen hashes](metrics/turnkey_batches_01.csv), [recorded times](metrics/turnkey.csv) and [original file hashes](metrics/source_digests_20.json). Locally, the synthetic glyph atlas and [screen procedure](paper_window.py) supplied the thirteen batches of 52 images. Direct division by 255 failed all six original digest checks. Multiplying by a rounded float32 reciprocal reproduced all six. The public check starts with the screen hashes. It cannot recreate the detailed contact traces. The two recorded Greet start 3 errors remain.
* **41 matches require private inputs.** Ten are probe restart records, twelve are PENPAL settings or headers and fifteen are settings for other earlier controls. The latest four (608,434 bytes) are two [short retention](metrics/retention.csv) and two [paired visit](metrics/paired.csv) records. We combined verified settings with common synthetic trial data from earlier runs, preserving the [original field order](sense_case.py). One candidate with matching aggregate visit scores failed both file checks. Another reproduced both target files exactly. Only the complete size and digest matches count.

The verifier checks original per-record digests and, for each group, hashes the sorted lowercase SHA-256 strings of the original records concatenated without separators. It retains duplicate digests and reproduces the original Windows line endings even on Unix. [Nine tests](test_recovery_audit.py) include missing steps, altered gradients, mixed seeds, newline changes, duplicate records and missing or mismatched screen batches. This check cannot establish that a checkpoint can resume. No training or model evaluation was repeated.

## What remains unavailable?

The 397 missing files break down into 269 measurements, 45 states, 36 generated outputs, 16 training saves, 9 evaluation archives, 12 receipts and 10 learning records. Earlier extension-based counts combined the saves and evaluation archives into one group of 25. Checking the producing code and the recorded hashes separated them. The 397 paths correspond to 367 distinct expected digests. Preserve the separate path records even when their expected bytes agree.

| Kind | Quantity | How to identify it |
|---|---:|---|
| AUTHORSHIP training saves | 12 | Six step-100 and six step-1,024 deltas and optimiser states, each dependent on a base. See [checkpoint column](metrics/authorship_runs_01.csv). |
| CROSSORDER training saves | 4 | Two step-60 and two step-240 goal and optimiser saves. See [file column](metrics/crossorder_updates_01.csv). |
| FOOTHOLD evaluation archives | 9 | Diagnostic arrays written by the [examiner](foothold_run.py). See [trace column](metrics/foothold_receipts.csv). |

Of the missing paths, 266 have entries in the original measurement index. For at least 106 more, a corresponding study table records the expected digest. Those 106 paths cover 92 distinct digests and include the 25 above, four sampling logs, three INTERLUDER replays, six LASTSAY exam or replay files, 38 states and 30 outputs. The other 25 belong to PROOFWORD reading seed 3. The checked reading tables here have seeds 1 and 2. No recovery credit is awarded for a digest without the bytes.

## How does this overlap the measurement lists?

The [original list](metrics/measurement_index.json) and [supplement](metrics/supplement_index.json) together name **193,888 paths with 191,133 distinct expected SHA-256 digests**. The local audit found matching bytes for 190,566 paths. This counts references. A single verified file can support several references. The [coverage table](metrics/source_coverage_01.csv) has one row per public source list. Its distinct digest counts apply within each row and can overlap across lists.

| Private audit result | Original | Supplement | All |
|---|---:|---:|---:|
| Verified at the recorded location | 141,644 | 48,280 | 189,924 |
| Earlier verified copy | 132 | 84 | 216 |
| Exact reconstruction | 46 | 22 | 68 |
| Identical content at another location | 342 | 16 | 358 |
| Known missing | 266 | 13 | 279 |
| File transfer receipt only | 2,382 | 185 | 2,567 |
| Folder record only | 476 | 0 | 476 |
| **Total** | **145,288** | **48,600** | **193,888** |

The first audit checked 184,831 paths. All ten later recoveries in Archive 189 occurred in the original list. Archive 190 adds 5,367 files from previously excluded locations, including synthetic keyboard measurements, and 358 alternate matches. The follow-up required the exact published key and expected digest. It kept linked folders offline and compared ordinary local files by their full SHA-256 and recorded byte count where available. It neither changed model parameters nor repeated any training.

Of the 358 alternate matches, 341 came from comparing expected digests across the two lists. Checking a further 32,199 local records against the unresolved digests yielded the remaining 17. The 358 matches refer to 291 local files. Different runs can share a settings file or fixture. An identical file does not establish the history, location or integrity of the rest of that run.

All 279 known missing paths are already among the 397 above. The 13 in the supplement also occur among the 106 supported by study tables. The other 3,043 references have only earlier transfer or folder evidence. Their current availability remains unknown. These two inventories overlap and should never be added together.

Run the [public recount](source_coverage.py) from this directory with Python 3.10 or newer.

```sh
python -I -B source_coverage.py
python -B -m unittest test_source_coverage
```

It checks the 28 original source tables against their published digests, detects repeated names, counts distinct hashes and checks that the reported categories add up. Only a private byte check can establish whether the corresponding files are still accessible.

Private records, model states, original paths and generated text stay outside the repository. The local catalogue distinguishes enumerated folders, individually checked files and missing records. Retain prior receipts and snapshots when adding matches. Verify a proposed copy in full against its original size and hash before marking it recovered. For the public archive and its inventory, see [Find and verify a study](PUBLICATION.md#find-and-verify-a-study).
