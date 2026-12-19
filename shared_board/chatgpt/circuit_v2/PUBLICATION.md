# Public research snapshot

This branch follows the owner's December 19 request for the unpublished research, including unsuccessful and incomplete work. It is a research archive. No release or promotion follows from publication. Dates and costs inside earlier reports, including the archived handoff, apply at the time of those reports. The three ledgers run newest first within each day. Use [the experiment index](EXPERIMENTS.md), [all ledger entries](metrics/research_entries.csv) and [the current cost record](COSTS.md).

## How to read the results

* [Registered tests](PROTOCOL.md), [early measurements](RESULTS.md), [reproduction commands](COMMANDS.md), [assumptions by checkpoint](BY_CHECKPOINT.md) and [model comparisons](COMPARE.md) cover the released 5M starting point, sensor and motor work, controls, negative results and changes of task. Use the numbered seeds and the denominators in the linked tables. Different seeds can see the same layouts.
* [Integrated simulator](FOLIO.md), [screen sizes](ATLAS.md), [measured checkpoints](MEASURED.md), [colour and action](GAMUT.md), [delayed lessons](RECALL.md), [typing](CASE.md), [interference](CROSSTALK.md) and [offline predictions](SHADOW.md) cover separate engineering stages. Retained tasks do not demonstrate open-ended language. No real owner desktop or Windows Paint claim.
* [Concurrent deadlines](BELL.md), [separate timing controls](CHIME.md), [changes of interval](OFFGRID.md) and [transfer tests](STAGING.md) have their own protocols. Earlier v1.1 arithmetic and pause results remain on the parent branch.
* [The language port and data sources](BOOKS.md), [question answering and interventions](REASONING.md), [extended writing](SUSTAINED.md) and [the simulated document](WRITING.md) explain different levels of access. Direct-token course results cannot earn credit for reading pixels, clicking or typing.
* [Scope of private measurements](metrics/measurement_index.json) pins the JSON inputs consumed by the last complete reporting pass. It includes raw answer and log hashes. Companion summary files may be newer while a run is under way. Logs with a negative or stopped result stay in scope. A registration alone gives no score.

## First publication cutoff

The history through `91f274d5076350b5e428d666601e02e99a7132ec` contained 70 local commits on `874ce12ea421e9ce18e30a4e34d29fb76ba64bd0`. All changes are in this directory. The initial digest pass covered 14,408 measurement files. At 15:18 UTC an independent inventory counted 19,047 local JSON or JSONL files, including 1,680 further settings, 1,021 packing records, 585 worker-side records, 306 book records and 1,047 others. These extra records include copies, private operational metadata, current incomplete jobs and earlier diagnostics. They are being reconciled separately. They do not represent 4,639 missing scores.

As of 15:21 UTC the third 52M reading fit and first 128,000-update duration study were still under way. The second 52M answer fit scored 491/640 and 231/320 against 455 and 185 on the matched 18M run. Both got 147/384 on the separate wording screen. See [the size comparison](metrics/books_quarto.csv) and [held questions](metrics/books_quarto_scope.csv). These are development measurements. The 18M RIVET long-writing panel gave zero qualifying answers on all three runs. The first BOOKMARK novel scene control wrote in the wrong field in 27 of 32 attempts, with zero complete. It acknowledged all 32 wait requests in chat, so the strict silence requirement failed. See [notebook outcomes](metrics/books_scrap.csv). FACING, CAST, DUET, SCRAPBOOK, BALLAD, CROSSBAR and the linked controls start as registered studies. Their own result rows take precedence as they arrive.

The existing suite ran 659 tests successfully. Six further [conductance checks](test_book_crossbar.py) ran separately. The 18,218,976-coefficient crossed and constant-input models match in size. The controller with existing links has 17,942,432. [Practice](book_paths.py) yielded 405,248 visits, 245,900 directed examples and 159,348 other examples. [Held cases](crossbar_cases.py) include 256 pairs. [Replay](crossbar_run.py) and [comparisons](crossbar_scores.py) use completed numerical output only. An untrained four-row leakage test changed the hidden map, target, depth and intervening answer without changing outputs. Restoring the state reproduced the numerical continuation in all three read modes. This establishes a test fixture.

## Contents and exclusions

All methods, tests, controlled settings, score tables and reports here are text files. See [the Git file inventory](PUBLIC_FILES.csv) for sizes and blob identifiers. The inventory omits itself to avoid a circular digest. Verify an exact checkout offline from this directory.

```powershell
python -I -B publication.py verify --ref HEAD
python -I -B -m unittest discover -s . -p 'test_*.py'
```

Verification of the file list needs only Git and Python. Experiments and the complete suite require the documented runtime, source branch and local fixtures. Rebuilding measurement reports with `python -I -B report.py` additionally needs the private run records. Keep that command in a separate working copy. The weights, optimiser states, unredacted records, private text, raw prompts and generations from the training corpora, datasets, secrets, cloud access information, machine details, screenshots and owner's notes stay outside this publication. Numerical examples and invented questions written as part of the tests are public. No file here grants permission for desktop input, new purchases, uploads or messages.

## Earlier archives and live jobs

The first V2 publication was `3fc25b46b2a20ea25df95b692f850acd9d3223a4`. A read-only audit also checked [the previous ChatGPT branch](https://github.com/Bosonoo/hybrid-circuit-ai/tree/3b00e633232ba84256217456da3c3c8320e5a10b/shared_board/chatgpt). Use [prior_research.py](prior_research.py) with the previous clean checkout and the local V1 records. With `--round2` the older archive check verified all 5,614 original JSON entries including 2,946 results (126 in the repeat folder and 12 restarts), 1,734 samples, seven stopped records and 216 overnight entries. It checked all example fields, 3,072 long histories, 720 visits including 7,200 replies and 691,200 action ticks, 48 two-night histories and 129 restart sequences across 36 morning files. These are overlapping categories.

For round three [the comparison](metrics/earlier_sequence_audit.csv) reports all 42 R3HR, R3I and R3IR individual results against the corresponding public aggregate, plus fingerprints and summary counts for each two-example sample. All shared fields agree. The separate probe export has the same 80 rows as the R3K fresh probe. These 85 additional records have no new independent fit. Keep the private examples out of Git.

At 15:33 UTC the first [worker comparison](metrics/evidence_workers.csv) checked 932 extant history, fixture and measurement entries across three active workers. [Individual receipts](metrics/evidence_runs_first.csv) use canonical numerical records. At collection, 931 matched and one MARATHON history was still being written. Rebuilding [the comparison](training_receipts.py) against later results can confirm an earlier prefix. [Three partial records](metrics/evidence_stopped.csv) have one identical AFFIX seed-1 history through update 250 of 2,000, loss 2.244892. Treat those as one interruption. These checks cannot recover files that had already disappeared before collection. Closed earlier workers are represented by the locally preserved records and contemporaneous reports.

```powershell
python -I -B prior_research.py --old $oldCheckout --data $oldPrivateRoot --round2
python -I -B training_receipts.py
```

The previous branch, the other agent's branch and main have no publication changes from this work. The second local test pass completed 671 tests in 194.681 seconds. Software tests do not qualify a checkpoint for deployment.

## Full local reconciliation at 15:44:34 UTC, 19 December

The private V2 root had **19,122** JSON and JSONL files. The 14,481 primary hashes all matched on disk. [The supplemental inventory](metrics/evidence_inventory.csv) accounts for the other 4,641 by opaque identity and [public disposition](metrics/evidence_categories.csv). The groups are 1,021 pack files, 583 worker files, 306 book files, 1,680 settings and 1,051 other files. Of these, 949 repeat primary records and 300 repeat another supplemental record, 3,073 have safe numeric fields, 162 have digest evidence only and 156 are private operational or source material. One CPU desktop check stopped during JSON serialization of a numerical integer. It earns no result. The later separate check recorded 40/40 agreement.

[Settings](metrics/evidence_settings.csv) and [supplementary results](metrics/evidence_summaries.csv) report whitelisted fields. Configuration and numeric rows can refer to the same file. A hash documents the source available at collection. A hash alone cannot reconstruct withheld text or prove an outcome. Settings, package copies, current work, repeated logs and scores are different things. Use the [time-stamped totals](metrics/evidence_manifest.json) for the latest rebuild. The first publication and subsequent inventories have different cutoffs as the studies continue.

```powershell
python -I -B evidence_audit.py
```

This offline check verifies the two primary shards, inventory checksums and membership counts. Only with the private records can `python -I -B evidence_audit.py --build --deep` also verify the individual raw hashes and rebuild all tables. Local runs use the numerical sources present at their own cutoffs.

## Third snapshot, 19 December

At 16:40:19 UTC, all **14,688** primary measurement hashes verified locally. The [reconciliation](metrics/evidence_manifest.json) covers **19,417** files at this cutoff including **4,729** supplemental inputs. Those comprise 1,021 packs, 660 worker records, 312 book records, 1,680 settings and 1,056 other inputs. Of the supplemental set, 949 repeat primary content, 301 repeat another supplemental, 3,108 have numerical evidence, 170 have only digests, 200 are private and one earlier failure remains unscored. The inventory counts inputs, including duplicates, rather than independent runs.

The second [worker survey](metrics/evidence_workers.csv) adds 1,033 observations across four workers. Over the first two surveys 1,962 entries matched in full, one matched a prefix of a longer history and two histories were still running. The two cutoffs overlap. No additional finished result was missing. The three preserved partial records remain separately listed. No inference should be drawn from the existence of a timing run or from a training registration. [Further language work and tests](REQUESTS.md) include source code for studies still in progress. Per-test tables may also include results captured between full reconciliations.

## Reconciliation at 17:49:06 UTC on 19 December

This cutoff follows public commit `84ca9ab28dba66397e45d77c18c1178c69a22147`. The [evidence manifest](metrics/evidence_manifest.json) accounts for **19,735** files. All 14,899 primary source hashes were verified. The 4,836 supplemental records consist of 1,021 packs, 732 worker files, 347 book records, 1,680 other settings and 1,056 other inputs. Of those, 949 repeat a primary source, 301 repeat another supplemental entry, 3,135 have numerical evidence, 194 have digests only, 256 stay private and the same earlier failure remains unscored. The public tables identify dispositions separately from experiments and seeds.

[Three overlapping surveys](metrics/evidence_workers.csv) now cover 3,098 worker entries. At the third comparison, 3,093 matched exactly and three matched a prefix of a longer record. Two MARATHON histories were still in flight, 18M seed 3 at 53,000 and 52M seed 1 at 20,500. Later snapshots can turn those prefixes into exact checks. No finished worker record was unmatched. Initial fixtures have their own filenames and are included. The three stopped copies represent one interrupted training history. Additional private runs and source releases can arrive while making a snapshot.

The [training archive](program_archive.py) restores program text using the Python standard library. Some versions never coincided with a Git commit. The present snapshot has 55 packet entries, 93 unique source versions and 278 plan records matched by exact file hashes, including proofs and partial copies. This is the language trainer archive. The other studies use their documented sources and settings. A local restore of `lanterntrain` checked all 25 code files. No model weights, training arrays, reply transcripts, screen data, credentials, personal notes or remote connection details are deposited. See [reading and recall](AUTHOR.md) for instructions. Local tests passed 694 cases before the later MOOR addition and five MOOR checks separately. Additional comparisons remain in progress.

## Fifth reconciliation, 18:43:44 UTC on 19 December

After `72a00b276b2e35aaa3e6dd82f94834622bee5619`, [the local inventory](metrics/evidence_manifest.json) covers **19,945** records. All 15,048 named primary hashes verified. Of the other 4,897 there are 1,021 pack files, 776 worker inputs, 357 book files, 1,680 settings and 1,063 other files. Content accounting gives 949 primary duplicates, 301 supplemental duplicates, 3,168 with numerical evidence, 203 digest-only, 275 private and one earlier failure without scores. The [four overlapping surveys](metrics/evidence_workers.csv) include 4,294 full matches, four prefix matches and four observations during training. A prefix records what was preserved when the same history advanced. [Stopped copies](metrics/evidence_stopped.csv) remain visible. No fully completed result was unmatched in those surveys.

The [training archive](metrics/program_fits.csv) verified 292 plan records, 57 packets and 100 distinct program versions at its own earlier cutoff. 724 local tests passed in 244.543 seconds and four later source tests passed separately. [New evidence and commands](STORY_REPLY.md) include a negative result for the 18M reading comparison, story details and new writing-source exclusions. [MANUSCRIPT](manuscript_cases.py) is a newly registered simulated keyboard test. Studies preparing, running or awaiting scores remain incomplete. Both scores and additional registrations can arrive between a full recount and publication. These input totals, tests and surveys must not be added together as a count of experiments.

## Sixth reconciliation, 20:11:14 UTC on 19 December

Since `13bf4404358db3d782e719aa79aec6e41ef8ccc4` the [primary digest](metrics/measurement_index.json) has reached 15,400 sources, all checked. The [independent inventory](metrics/evidence_manifest.json) counted 20,421 records. The other 5,021 consisted of 1,021 pack entries, 371 book entries, 837 worker entries, 1,680 settings and 1,112 others. It found 949 duplicates of primary data, 301 duplicates within the supplement, 3,257 numerical summaries or settings records, 216 digest-only, 297 private and one with no score. Six survey waves collectively gave [5,591 full matches and ten preserved prefixes](metrics/evidence_workers.csv). These count overlapping observations. The last survey precedes the late interruptions in the [ledger](LEDGER.md). The [source archive](metrics/program_fits.csv) now verifies 328 plan records, 59 packets and 105 distinct versions. The local suite passed 750 tests, followed by eleven focused visual checks.

See [visual desk](VISUAL_DESK.md), [story and document](MANUSCRIPT.md) and [interruption costs](COSTS.md). Direct role questions gave no complete reversals on 18 fits. In contrast all six small interface fits found every shuffled single-letter key. Three-letter checks, optical readback and delays have their own developing tables. The three-letter test requires the correct visible edits, a valid submit and no held input. A fixed input mask and a hand-designed edit check are material assumptions. These trials use a private external simulator and the visible alphabet of a single renderer. The simulator source is excluded just like the other privately supplied documents. All newly written experiment code and public numeric comparisons are included. Late secondary tables have their own counters and timestamps. No partial transfer counts as a verified checkpoint.
