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
