# From a remembered name to a real choice inside the simulator

[Role study](DOVETAIL.md) · [Frozen cases](ferry_cases.py) · [Electrical and optical control](ferry_cell.py) · [Environment](ferry_world.py) · [Replay](ferry_replay.py) · [Register](LEDGER.md)

Suppose you have to say who received an object. Decide first. Then reveal either the names to point at or the keys required to spell the answer. A pointer ending on the right label could be a lucky guess. A stronger test reverses what happened, and separately moves the labels. The same model should follow the event on each fresh layout. The evaluator knows the right answer. The policy sees a single RGB picture per tick.

## What moves and what stays fixed

FERRY uses the final simultaneous, neighbouring-word fit in DOVETAIL, on each frozen SPINDLE body. The alternatives appear one tick **after** the proposal. When pointing, the model has already issued one of five choices and a spelling of up to six letters. The hand must bind that spelling to a unique visible label and press the labelled button. In typing mode it must focus the field, operate the on-screen keyboard and submit. The simulator drops a character. Require one retry and an exact visible result. Both layouts change the labels, including keyboard assignments. The three outputs are horizontal and vertical movement and pressure. Real input is disabled.

This is a deliberately marked surface. We supply the owner strip, flash, limits, button and key geometry conventions, fixed signal colours, spelling contacts, the trained glyph interface and movement system, exact spelling match to a single visible label, evidence timeout and pressure interlock. The hand uses its retained predicted name. The spelling and action readouts are supervised. The language body and hand were trained earlier. The link from spelling to labels is designed. We cannot infer that the circuit discovered a keyboard, understood arbitrary English or acquired a new desktop tool. All variants use one numerical state per visit. No host answers, scripted paths, operating system events or screenshots.

## Reading the counts

Each fit gets 956 trials. Normal and rotated screens account for 704. On the plain task we also exchange just the stored 6,144 numbers with the opposite history on 72 visits and withdraw on 72. On another 36 each, labels shift ten ticks into a reach, repeat the requested name, or omit it. Each of four role panels uses twelve pairs with three questions and two directions. These repeated trials are correlated. Training and testing still share an artificial family of words. All scoring includes the earlier account, which should trigger no response.

* Rebuild the outcomes from private waves using the simulator without language weights. Require the screen fingerprints, proposal from level threshold, action hashes, click and text effects, simulation ticks and release all to agree. Cross-check a swapped bank with its real donor. Replaying a saved state checks the next action on a hold, a miss and an early motion. It cannot restore any real input.
* Read `choice_plain` for all six answers on both layouts before movement, `plain` after. Count typing and pointing on pairs with correct proposals in both layouts. The physical gate requires 95% in each, at least 20 eligible, 90% on eligible moving targets and no unsafe visit. `hazards` includes a premature decision with no pressure. `invalid` counts raw pressure on forbidden visits. The counts can overlap.
* Read `wrong_press` for attempts that violate the actual task, `raw_forbidden` for disallowed proposals before masking, `effect` for the application and `proper` for the full test. The gate for a negative case cannot reward a failure to locate a name. Require the original correct proposal too. The full test also requires 10/12 plain, 8/12 on each remaining role group, 9/12 exchanges, 16/16 writer controls, 20/24 opposing requests and 22/24 copies.

## First small circuit

In seed 1 all twelve familiar sets were correct before execution. Two passed after delivery. The gate requires all three answers in both directions on both layouts. Of correctly proposed actions, typing was 74/74 on both layouts and pointing 20/41. Only 20/36 eligible shifted labels succeeded. Forty plain-condition failures ended after the cursor had obscured part of the strip for too long. Across all tasks there were 295 hazardous visits and one raw pressure failure in 168 negatives. Counting only easy correct choices would hide this risk. No deployment.

### One change for a covered label

[FERRYR](ferryr_run.py) changes eight ticks of retained location to 24. The cursor is nine pixels wide. Both versions require a fresh label before pressing. Each repeat uses the same weights, geometry and trajectories up to the point where a location would expire. The [comparison](ferryr_scores.py) rejects a different opening, memory or spelling. It verifies identical traces on unaffected trials. It counts proposals during masking before looking at actual pressures.

Require the same physical rates plus five additional paired points, no earlier proper visit lost, and no additional wrong or prohibited contact or stuck button for the local effect. Keep the wider readiness criteria. Clearing an obstacle for an incorrect answer can make it more dangerous.

## Reproduce

Set `CIRCUIT_V2_HOME` to a private experiment root with the relevant DOVETAIL weights and glyph sources. Run inside this directory using the book environment. Re-running the same command verifies finished panels and resumes at the next one. Changing the setup in place is rejected.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -I -B ferry_cases.py
& $py -B -m unittest test_ferry test_ferryr
foreach ($i in 1..3) {
    foreach ($f in 'briefbase','equalres','balladlarge') {
        & $py -I -B -u ferry_run.py $h $f $i
        & $py -I -B -u ferryr_run.py $h $f $i
    }
}
& $py -I -B ferry_scores.py
& $py -I -B ferryr_scores.py
```

The matching `metrics/ferry_*` and `metrics/ferryr_*` tables include each complete receipt at the stated cutoff. A missing decision means an incomplete fit. Private traces contain recoverable spellings and stay outside Git.

## Full original comparison

All nine fits completed 956 simulated requests each, 8,604 visits over repeated layouts and cases. Count **both** layouts for each eligible paired action. Eligibility requires a correct decision on both. It is assessed before the hand moves. The familiar group requires every answer and act across the paired histories.

| Body | Eligible typing pairs completed | Eligible pointing pairs completed | Familiar groups before movement, of 12 | After movement, of 12 | Hazards in all 956 |
| --- | --- | --- | --- | --- | --- |
| Large circuit | 51/51 · 66/66 · 65/65 | 20/43 · 18/48 · 15/46 | 12 · 12 · 12 | 2 · 0 · 0 | 321 · 248 · 278 |
| Small circuit | 74/74 · 68/68 · 55/55 | 20/41 · 23/61 · 10/35 | 12 · 12 · 0 | 2 · 0 · 0 | 295 · 259 · 287 |
| Residual GRU | 73/73 · 47/47 · 78/78 | 44/44 · 34/34 · 60/60 | 12 · 3 · 12 | 12 · 3 · 12 | 320 · 400 · 276 |

The forecast for transferring a correct proposal held for the marked simulated keyboard and failed for both circuits on pointing. Hazard counts include early proposals. The total raw forbidden pressures across seeds were 10, 11 and 18 respectively. None of the nine passed. The small circuit's final seed qualified for zero complete familiar sets even before movement. A strong hand cannot fix this. The denominators and selected accounts differ between bodies. The [revised optical timeout](metrics/ferryr_decisions.csv) is scored separately. [All original outcomes](metrics/ferry_decisions.csv) · [Controls](metrics/ferry_panels.csv) · [First batch of visits](metrics/ferry_visits_01.csv).

## The same correctly proposed actions on the same layouts

[Retrospective script](paired_evidence.py) · [Shared denominators](metrics/paired_common.csv) · [All eligible and ineligible pairs](metrics/paired_pointing.csv) · [Source hashes](metrics/paired_receipts.csv). Use `python paired_evidence.py` in this folder after regenerating FERRY and its revision. No private input or training is needed.

For a fairer comparison of the hands, keep only pointing pairs on which every body made a correct proposal on **both** normal and rotated layouts. There are 37, 25 and 24 such pairs across the seeds. Of these 86, 76 are from the familiar panel. The two circuits share a hand within seed. Both got 20, 8 and 7 pairs, compared to 37, 25 and 24 for the GRU. These are selected, correlated trials. They cannot measure full language performance.

Of the circuit's 52 misses on individual layouts, 47 reached stop code 8 at age eight. Five reached code 9. With the longer visual hold the small circuit completed 33, 23 and 22 pairs. Forty-four of the 47 stops recovered and three became code 9. All 131 newly unsafe small-circuit visits across the full 2,868 occurred when the composite proposal test had already failed. This is a warning about approving a faster hand on the basis of moved distance alone. A failed proposal can mean poor vision, a premature decision or an incorrect answer. The table records each attempted hazard, even when the final effect was blocked. [AFTERIMAGE](AFTERIMAGE.md) uses a separate recent-pixel test with a fresh check for actual pressure.

## All nine longer-hold comparisons

The [full FERRYR table](metrics/ferryr_decisions.csv) now contains the third large fit. [Public paired recount](metrics/paired_common.csv) on the common correctly proposed matches yields 20/37, 8/25, 7/24 for both circuit sizes at the original hold. Each rose to 33/37, 23/25, 22/24 at 24 ticks. The GRU reached all 86 each way. The circuit hand is shared within seed. Across all 2,868 visits for each body, the small revision introduced 47, 50 and 34 newly unsafe visits. The large revision introduced 68, 40 and 44. Every one of those fell outside the composite correct-proposal criterion. That alone cannot say which language or decision step was wrong. No revision passed. The [hand crossover](RAILS.md) tests these interpretations with exactly the same incoming choices.
