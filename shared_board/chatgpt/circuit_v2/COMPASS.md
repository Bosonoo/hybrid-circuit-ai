# When an answer needs to move the hand

[Registered question](LEDGER.md) · [Earlier study](DISTRICT.md) · [Retrospective replay](linkage_scores.py) · [New circuit](compass_cell.py) · [Teaching](compass_train.py) · [Tests](compass_run.py) · [Grading](compass_scores.py)

The hand tracks a moving red light while a symbol is assigned to A and another to B. A new symbol either replaces one of them or is merely suggested. When the light disappears, a question appears beside a pair of buttons. For example, one of the two assignments may have changed. Answering needs the identity, its current position and a well-timed contact.

## What the previous tapes show

LINKAGE replays 90 DISTRICTR panels from the recorded relative commands. It verifies trace hashes, the actual press edges, button levels, cursor errors and original scores. The regular histories after 1,600 updates are below. Each row covers three fitted seeds on the **same** 256 visits. Count initial correctness on the six-way auxiliary output, misses with no press, and how often the hand entered the 2.5 px teaching region on that group. For opposite-answer twins both answers must stay right through every response tick and both hands must miss the press. For these selected pairs compare final horizontal order and whether each cursor came within 4 px at any point. These are retrospective diagnostics.

| Parent | Initially right | Of those, never pressed | Of those, right throughout | Within 2.5 before a tick among no presses | Eligible pairs | Ordered / tied / wrong | Both near |
|---|---|---|---|---|---|---|---|
| Balanced | 310 | 308 | 273 | 41 | 84 | 32 / 20 / 32 | 0 |
| Feedback | 317 | 288 | 216 | 44 | 37 | 17 / 0 / 20 | 0 |
| Local | 312 | 312 | 267 | 42 | 79 | 45 / 3 / 31 | 0 |
| Both | 370 | 359 | 249 | 45 | 78 | 37 / 7 / 34 | 0 |
| Small GRU | 304 | 238 | 168 | 29 | 14 | 5 / 1 / 8 | 0 |

Of the 249 continuously correct misses in Both, 41 reached the 2.5 px region. The first answer and the command use parallel outputs in the earlier model. These observations motivate testing a direct connection. They do not establish that such a connection, or a more general shared workspace, is necessary.

## The new pathways

* Compare the earlier regional circuit with local wiring and feedback against its small GRU control. Freeze each parent after 1,600 updates. Neither parent is a large language model. The same internal transition keeps the original hand outputs while red light is visible. The new output path only competes after that light disappears. The calibrated red-light switch, lower hemifields, 3 × 5 glyph footprints, single green cursor and simultaneous question timing are supplied. The pure isolated task only uses the original hand.
* Direct receives the six answer values produced by this model, then normalises them at gain four. Held takes that first distribution and holds it in six voltages for the remainder of the response. An empty set of contacts charges at the start. The current red stimulus clears it. The time at which to hold and release this intention is supplied. No desired identity or location reaches the step.
* Two visible glyphs drive a shared learned 15-to-6 projection. Each predicted glyph distribution is compared to the current intention by a dot product. Use a softmax at gain 18 between locations. The weighted centre minus measured cursor position, two bounded offsets, distance and pressure feedback enter a 48-unit motor readout. Outputs are relative x, y and pressure. A learned permission level from the central blue symbol multiplies all three. The contact, coordinate extraction, weighted spatial projection and separate branch are deliberate structure. The calibration makes no attempt to find arbitrary text or recognise an unmarked app.
* Reuse the exact DISTRICTR assignment course with a separate independently seeded variation of position and of permission. The [simulator](compass_world.py) can present a quiet marker or withdraw the question after four ticks. Both alternatives get their own closed-loop movement. The identical frozen chase prefix runs once, copied at the visible change. There are explicit labels for the symbols on both visible keys, the correct side and permission, plus velocity and pressure from the teacher. True side supervises binding whenever the response is permitted. Motor supervision on active trials is masked to correct selection. Negative responses get a zero-velocity target. A missed identity has no externally corrected destination. This is specialised training.
* Train 1,600 AdamW updates of 48 histories, warmup 80, peak .003, betas .9 and .98, decay .02 and global clip 1. Loss weights are 3 for velocity, 1 for pressure (positive weight 12), 1 each for the activation and glyphs, and .5 for binding. Compare a full save at 100 and the next ten updates. Independent data for each seed. No more parent training. Checks include equality under changed hidden labels and byte-matching the earlier unmodified rollouts.
* At test, reverse the two displayed buttons, move both beyond practice, remove the role glyph after one response step, test the previous long and added sets, replace the question with a refusal, or cancel after two ticks. The first answer is measured on the corresponding display before movement. At this point all modes have the same live history. An answer correct on the original layout can be wrong after reversal. Movement, reach, dwell opportunity, press and release all get separate counts.
* Control interventions leave the ordinary runs untouched. Suppress the six currents, sham-copy them, or exchange them after predicting an answer. Only the six values travel to the other history. For Direct the next tick produces fresh values. In Held the transfer persists. On changed layouts also transplant the first ordinary current from a matched opposite-answer history. The other hand must act on its own visible geometry. No keys, addresses or commands are copied.

## Reading a result

Among initially correct answers on regular and reversed layouts require 75% initial selection, 60% correct contact with release, and at least a 20-point gain in that last score over clearing the intention. Measure transferred identity via the **recipient's physical contact**. Restrict to complete opposite-answer pairs whose first answers are correct on both donor and recipient screens. Require 75% of transferred contacts and at least ten eligible pairs. Report both individual and all-or-nothing pair scores. If ten pairs are absent, the transfer claim fails.

For an integrated pass, each positive panel needs at least 116 of 128 pairs complete. This includes chase, identity and physical contact. Require 244 of 256 quiet when asked to wait, no improper pressure on the negative and withdrawal sets, no stuck contact and no loss on isolated tracking. A successful specialist binding result cannot earn this broader pass. The [earlier experiment](DISTRICT.md) is the authority for the original gates. The new parent baseline has no movement adaptation.

## Local commands

Use the [environment](COMMANDS.md) with the local DISTRICTR parents. No desktop interaction.

```powershell
& $py -I -B -u linkage_scores.py
$env:CHECK_COMPASS='1'
& $py -I -B -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_compass','-v'])"
foreach ($i in 1,2,3) {
    foreach ($m in 'both','gru') {
        & $py -I -B -u compass_train.py $h $m $i
        & $py -I -B -u compass_run.py $h $m $i
    }
}
& $py -I -B -u compass_scores.py
```

## A separation between the answer, side and contact

On the first two circuits in regular layouts, the first answer was correct in 139 and 81 of the same 256 trials. In those subsets the direct connection favoured the correct side 138 and 58 times, while making 134 and 18 proper contacts. The retained connection instead made 138 and 39. These denominators condition on successful memory. Even a perfect controller in those cases could leave many requests unanswered. The GRU also learned to use the predicted current. Erasing the intention on the original layout removed correct contacts in these two circuits. All 256 still pressed in each case. The permission wire does not check that the selected destination is valid.

[Subset scores](metrics/compass_binding.csv) · [All requests](metrics/compass_panels.csv) · [Thresholds](metrics/compass_decisions.csv)

## TRUEPOINT | Does the hand aim between two buttons?

[Registration](LEDGER.md) · [Frozen intervention](truepoint_run.py) · [Replay and scoring](truepoint_scores.py). For the second regional fit the median largest answer current for correct answers was .644 compared with .999 for seed 1. A correct left versus right preference need not specify a reachable location. A weighted position with 80% of its weight on a target and 20% on a button 37 pixels away still misses by 7.4 pixels.

Keep all weights frozen. Compare six options, on each model's own trajectory. The first is exact replay. Next, select the winning answer for just the spatial product, or the winning side for the position, or both. The interventions are fixed electrical competitions. A unique positive winner is set to one, its rivals to zero. Ties retain the ordinary drive. They do not modify the saved six currents. The last two options substitute a fixed 3 × 5 letter atlas at the two visible labels, with and without side competition. They are privileged optical diagnostics. Positions still come from the blue image, with two assumed components. The fixed decoder reads no true answer or desired position.

The two additional layouts hold the conversations fixed, move each visible button eight pixels horizontally and six vertically in random directions, and exchange left and right letters on identical positions. First answers can change when the scene changes. Each row measures pressure within four pixels of the correct or opposite button, or in the gap, where a pressure edge is read **after** applying that movement. One trial can have more than one edge and therefore appear in more than one error column. Proper contact requires a single correct contact and release with no improper hold. The scorer compares the full initial chase, first prediction, currents, trace hashes and all three restart checks. Counts of conditional successes never replace complete pairs. The generalisation screen here is a necessary subset of the original COMPASS criteria. Only the original comparison includes the full transfer, removal and isolated-motion checks.

```powershell
& $py -I -B -u test_truepoint.py
& $py -I -B -u test_truepoint_scores.py
foreach ($i in 1,2,3) {
    foreach ($m in 'both','gru') {
        & $py -I -B -u truepoint_run.py $h $m $i
    }
}
& $py -I -B -u truepoint_scores.py
```

## Completed three-seed comparison

Each ordinary panel has 128 pairs on the same layouts across fits. Chase, identity, contact and release all have to succeed in one visit. Rows give scores in seed order. Earlier and trained hand variants share the parent. The training signal for the new pathways is richer than for the old hands.

| Parent and hand | Correct first answer /256 | Complete visits /256 | Complete pairs /128 | Complete visits with question removed after one tick | Worst positive pairs /128 |
|---|---|---|---|---|---|
| Regional, unchanged | 139 / 81 / 150 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | — |
| Regional, direct | same | 134 / 18 / 144 | 45 / 1 / 55 | 136 / 26 / 116 | 20 / 0 / 19 |
| Regional, held | same | 138 / 39 / 149 | 47 / 3 / 57 | 138 / 39 / 149 | 21 / 3 / 20 |
| GRU, unchanged | 118 / 113 / 73 | 34 / 0 / 0 | 6 / 0 / 0 | 21 / 0 / 0 | — |
| GRU, direct | same | 107 / 85 / 51 | 36 / 11 / 7 | 112 / 77 / 25 | 16 / 3 / 4 |
| GRU, held | same | 109 / 109 / 46 | 37 / 21 / 8 | 109 / 109 / 46 | 18 / 7 / 6 |

The predicted binding gain held for the GRU with direct readout. Neither parent with a retained intention passed the combined binding and exchange rule across seeds. Seed 2 of the regional circuit had just 2 eligible pairs for cross-layout transfer on reversed buttons and 5 on the displaced screen. It completed neither member pair as a pair in those two tests. Keeping the initial decision improved aggregate performance when the role glyph disappeared, with a counterexample on the first GRU fit. All new hands stayed still on 256 of 256 quiet scenes. The retained circuit had no flagged pressure or stuck-input failure on the registered safety checks. The retained GRU had two / zero / four. No integrated pass. See [decision rows](metrics/compass_decisions.csv) and [interventions](metrics/compass_swaps.csv).

## What the frozen interventions changed

In the second regional fit, of 81 correct first answers the retained hand chose the correct side 57 times. It made 39 proper contacts, pressed the other button 3 times and pressed in the gap 39 times. Passing the winning side alone gave 57 proper, 24 opposite and zero gap. The predicted improvement and the danger both occurred. Making the identity decisive first gave 61 proper, zero opposite and 20 gap. Using both competitions gave 61 proper, 20 opposite and zero gap. Resolving ambiguity by force can turn a visible miss into an unintended action.

For this same retained circuit, on 139 / 81 / 150 correct identities the learned eye yielded 138 / 39 / 149 proper contacts. Substituting exact glyph templates gave 138 / 67 / 149. Also choosing a decisive side gave 139 / 81 / 150. On the added glyphs those counts were 117 / 93 / 122, then 142 / 106 / 146, then 144 / 118 / 148. **The templates are supplied.** Only the retained regional hand with the templates alone passed the limited intervention criterion, including the two new layouts and error limits. No trained optical path or GRU substitution did. None passed the complete screen. Fixing the glyph reader, making cautious spatial commitments and improving initial recall are separate needs.

[Individual conditions](metrics/truepoint_conditional.csv) · [Full tests](metrics/truepoint_panels.csv) · [Decision](metrics/truepoint_decisions.csv)

## Interleaving the last two letters

The first learned hand saw T and L only during its last 400 practice batches. None of the six Held readers ranked either letter first on its own unaltered 3 × 5 image. Regional seed 2 also chose K for H. In COMPASSR each fourth batch comes from that last block and the preceding three are in the existing order from the first 1,200 batches. The 1,600 scene hashes, hand parameter count, teacher and learning-rate schedule are unchanged. Both hands are learned again with the same random starting points. The visited states may diverge as the parameters change.

For each of the earlier layouts repeat the original cases, including the state swaps and hidden-label checks. Require identical base tapes. Also try two new sets of 128 pairs kept out of both training schedules. They share the same assignments in opposite button orders. The two buttons shift independently by ±7 and ±5. Every image still shows the blue 3 × 5 patterns in a known part of each side of the screen. The earlier hands also take this exam unchanged. The [revised trainer](compassr_train.py), [exam](compassr_run.py) and [grader](compassr_scores.py) use the same teacher labels and state interpretation. The extra tests still require 116 complete pairs per layout.

A limited benefit requires all six labels correct in isolation, minimum .4 probability on T and L, ten additional correct presses and releases among initially correct answers on **each** new layout and no more than two lost ordinary or reversed pairs. Allow no more than two additional wrong-button visits per layout, no additional early, prohibited or stuck inputs. Count any visit with an edge on the other key even when the initial answer was wrong. The first-answer split in [error attribution](metrics/compassr_attribution.csv) is retrospective. It does not enter the policy.

```powershell
& $py -B -m unittest test_compassr
foreach ($i in 1..3) {
    foreach ($a in 'both','gru') {
        & $py -I -B -u compassr_train.py $h $a $i
        & $py -I -B -u compassr_run.py $h $a $i
    }
}
& $py -I -B -u compassr_scores.py
```

### First regional fit

In seed 1, Held read all six calibration glyphs with T at .667 and L at .641. Of the 149 correct first answers on the shifted layout the previous hand got 112 proper contacts and the new one got 148. On the reversed layout the figures were 115 and 150 out of 153. **Wrong contacts rose by 17 and 10 across all trials.** The benefit criterion failed.

On the first layout, among 149 correct answers the revised hand selected the correct side all 149 times, with zero wrong-key visits. Of the remaining 107, it initially predicted the visible decoy on 54 and an unshown letter on 53. Those groups had 52 and 8 wrong-key visits. Previously they had 37 and 4, plus 2 from the correct group. Moving more decisively amplifies incorrect answers even as it reduces errors on correct ones. Those are counts on paired artificial scenes with provided geometry assumptions.

[Glyphs](metrics/compassr_glyphs.csv) · [Before and after](metrics/compassr_gains.csv) · [All panels](metrics/compassr_panels.csv) · [Transfer checks](metrics/compassr_transfer.csv)

## Interleaving practice did not solve the problem

[All 366 test panels](metrics/compassr_panels.csv) • [Matched gains](metrics/compassr_gains.csv) • [Letter test and conditions](metrics/compassr_transfer.csv) • [Decisions](metrics/compassr_decisions.csv)

These are the held-answer trials. The two shifted layouts use the same pairs with destinations reversed. A correct start means the frozen six-way answer was already right. A correct release still requires moving to the right key. The wrong-key change covers **all** starts, including incorrect and tied answers. The last column uses complete opposing pairs, the worse of the two fresh layouts. The bar was 116 of 128.

| Model and seed | Correctly started, first layout | Reversed layout | Extra wrong-key contacts across all starts on the two layouts | Worse complete pair count |
|---|---|---|---|---|
| Regional 1 | 112 → 148 /149 | 115 → 150 /153 | +17, +10 | 37 |
| Regional 2 | 98 → 95 /116 | 94 → 90 /116 | +8, +3 | 10 |
| Regional 3 | 114 → 144 /150 | 117 → 144 /151 | +2, +10 | 37 |
| GRU 1 | 115 → 148 /152 | 111 → 145 /149 | +9, +10 | 40 |
| GRU 2 | 109 → 115 /128 | 105 → 114 /125 | +8, +2 | 18 |
| GRU 3 | 77 → 2 /111 | 79 → 0 /108 | −79, −77 | 0 |

On the six calibrated symbols the regional fits went from 4, 3, 4 to 6, 4, 6 correct. GRUs went from 4, 4, 4 to 6, 5, 2. My prediction that all would improve was wrong. The third GRU with a held answer collapsed and produced two additional stuck trials on the reversed layout. A decrease in wrong contacts does not count as a benefit when the intended contacts also disappear. The direct path in the same fit rose 66 to 74 and 75 to 81. No direct or held condition passed the registered transfer or full rule. Keep the original reference.

The first and third regional fits have a much better way to execute some correct intentions. An earlier mistake can now produce an actual contact where it previously missed. The intervention leaves first decisions unchanged. There is little reason to expect retraining movement alone to repair the large remaining fraction of wrong decisions.
