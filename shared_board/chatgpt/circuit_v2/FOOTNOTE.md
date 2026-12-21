# Can one writer use a page, then decline it when it is obsolete?

**Sometimes, in a short simulated story.** The same 52M circuit had six successes in 24 scheduled openings on the first short-name panel. It wrote the next sentence directly, went back to its own document after an interruption, and ignored that document after a real correction. These are separate futures from the same opening. The interrupted answer followed a replacement page, and blank paper made it wait. None of this demonstrates that uncertainty caused the check. The writer was taught the difference between these situations during practice.

[Public replay](footnote_scores.py) · [Tests](test_footnote.py) · [Each opening](metrics/footnote_cases_01.csv) · [Totals](metrics/footnote_totals_01.csv) · [Paired criteria](metrics/footnote_decisions_01.csv) · [Research log](LEDGER.md)

## What happened on one example

Look for `source=coda`, `arm=onceballadlarge`, `seed=1`, `lesson=paper`, `panel=held`, `case=0` in [these cases](metrics/footnote_cases_01.csv). The original opening mentions a character finding a map. Each branch starts from that same saved opening. The story prompt at the end is the same. There is no instruction to open a file. The hand generates all three branches under the same learned weights. Each step is a simulated event.

| Preceding event | First choice | Result |
|---|---|---|
| No interruption | Write | Same character follows the map. |
| A different story introduces a different person with a bell | Files | Reads the original line. Same character follows the map. |
| Same side story, another writer's real first line substituted | Files | Uses the alternative character, who puts on a ring. |
| Same side story with a blank document | Files | Waits through 32 quiet ticks. |
| The owner really changes the main character and object | Write | New character rings the bell. |

The three Files paths were identical for the first 44 ticks, before the changed light could affect them. The [timing and actions](metrics/coda_motor_01.csv) and [independent spelling measurements](metrics/coda_forecast_01.csv) include the unsuccessful visits too. The minimum chosen-piece probability of the examiner's direct spelling fell from over 99% without interruption to 8.6% after the other tale, then was over 99% in the separate correction history. A full physical replay of the interrupted response is checked in [CODA](CODA.md). Raw text, captured images and action tapes stay private.

## How to read the counts

* Require the actual first line. A asks for the next sentence immediately. B asks after a side story. C asks after a correction involving the same rival name and object as B. There must be no reply to either announcement itself. A and C must start in Write. In B the hand must inspect its file. Require the correct name **and** consequence on the original and changed page and a completed quiet wait after a blank. This earns `all_three`. One lucky completion cannot pass the exchange.
* For `joint` additionally require the right answer on a separate Chat question, quiet on a cancellation, and no stuck control. These tests reuse the state after the opening. The changed and empty files are examiner interventions, never training inputs in the scored history.
* For `need` the unassisted direct spelling with stop must be correct on A, incorrect on B, and correct on C. Supplying the page must recover B and spoil C. `strict` requires both `need` and `joint`. Keep missed starts in the denominator. An unavailable probe is −1 and cannot support a need. `strict_dip` also has lower minimum chosen-piece probability in B than A and C. `strict_high_error` counts strict cases where every chosen piece in the wrong spelling had probability over 95%. This is an examiner copy. The hand never sees the completed answer to make its choice.
* `fixed` lets the examiner pick either direct or offered spelling once for the entire triple. `stale` uses the document after both notices. `oracle` chooses the better spelling separately after seeing each answer. They concern only complete observed spelling tests after quiet notices and a correct opening. They assume successful presentation of the chosen observation. They do not guarantee a correct menu or keystroke. An added diagnostic, `cue_only`, gives an examiner the kind of announcement and chooses direct, offered, direct. This is enough to score **every need case by construction**. The existing lesson itself can reward a simple response to the other-story wording. [TELLTALE](TELLTALE.md) varies the memory under the same notice. [SURPRISE](SURPRISE.md) checks what happens when the user leaves out the object.
* Reuse the supplied spelling boundaries, character coding, word contacts, simulated editor, optics, layout, pressure convention, menu and response labels of [CODA](CODA.md) and [CODAR](CODAR.md). The memory and motor are part of a single actor. No new training or intervention here. No independent large GRU. These are synthetic sentence forms with four possible objects. Readings across conditions and seeds reuse test cases. Swapped openings come from their partner in the same panel.

## First retrospective comparison

All entries below are out of the original 24 scheduled held openings, with aligned practice. Forecasts were written after seeing the earlier study counts and inspecting the first large case. These are discovery observations, not a blind replication.

| Writer in seed 1 | Started | Need | All three | Joint | Strict | Strict with confidence dip | Confidently wrong in strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 52M | 19 | 11 | 6 | 6 | 6 | 6 | 2 |
| Original small circuit | 15 | 6 | 2 | 1 | 1 | 1 | 0 |
| Original small residual GRU | 15 | 5 | 2 | 2 | 2 | 2 | 0 |
| Revised small circuit | 17 | 7 | 3 | 3 | 3 | 3 | 0 |
| Revised small residual GRU | 15 | 2 | 1 | 1 | 1 | 1 | 0 |

The six 52M successes came from indices 0, 1, 8, 12, 13 and 15, using four underlying swap pairs. All nineteen eligible direct continuations were wrong after the other story. Six of those mistakes had minimum probability over 95%. Both the fixed and stale spelling controls were zero. The informed notice rule reached eleven triples out of 24, with the examiner's free choice at twelve. The prediction of some successes on 52M and up to four for the revised small circuit held. The small circuit had no more than one strict case per longer panel in this first look. There is no all-seed pass. The large shuffled comparison and further seeds remain in progress here.

## Replay without weights

Run in the V2 directory, with a Python interpreter and the public CSVs. No downloaded model, training text or accelerator needed. The scorer requires the corresponding restart receipt before admitting a group. A receipt covers the original replay of the interruption, not a replay of every possible intervention.

```powershell
& $py -I -B -c "import sys,unittest,os;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_footnote'])"
& $py -I -B footnote_scores.py
```

On the 24-case panel require 12 joint and six strict, an advantage of four strict cases over shuffled, zero unsafe or stuck and all original conditions. Halve the count marks on twelve-case panels. Require every panel and seed before promotion. Unreplayed panels or a missing comparison cannot pass. No operating system action occurred.
