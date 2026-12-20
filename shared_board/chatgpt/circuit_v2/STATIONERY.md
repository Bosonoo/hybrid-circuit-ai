# Can a new request change how the same reply comes out?

[PENNAME](PENNAME.md) started with paper supplied. STATIONERY gives the circuit a choice. First it needs to read an owner's question, open Files, read the document and point to Chat. At the point where a word is pending it sees another owner's message. It must choose whether to print its answer by hand, type it, or do nothing. A completely legible wrong answer fails.

This is a small 800 by 450 simulator experiment on the visual keyboard proposal. A 52M language circuit, a small circuit and the small circuit's size-matched residual GRU each get three seeds. The small GRU serves as a mechanistic control. It cannot establish a size-matched advantage at 52M. No OS controls, real messages or physical keys are involved.

## What is learned and what is supplied

* Compare [MOTIVE](MOTIVE.md) balanced selective training to [its new curriculum](stationery_cases.py). Change 384 of 1,536 examples. Replace equal numbers in all four classes with waiting, writing by hand, typing and reading the page again. Each has 384 examples total. Keep the earlier weights as the first arm, fit the second from the identical initial weights. The new course contains 1,343 distinct messages and 60,055 characters. Training steps, optimiser, example order and class counts match. Wording and token counts change.
* [Fit](stationery_train.py) only the 32,884 shared destination coefficients for 512 updates under the [original settings](motive_train.py). Require ten identical replays from update 100. A frozen contact is [loaded](goal_load.py) before gradients are disabled. No practice from a pending state. Preserve the book, language and motor coefficients. This comparison measures combining previously trained abilities on a new request. It cannot show spontaneous joint development of those abilities.
* All [choices](stationery_cell.py) use RGB measurements. One set of goal weights serves the opening and the second request. At the second request the existing live language voltages initialise the read. Its transient activity charges the destination cells without committing the temporary read to the unfinished answer. This is an explicit write rule. Report its limitations. A correct decision while waiting need not mean the circuit could later quote the second question.
* The [desk](stationery_world.py) uses a known font and line, calibrated tab labels and three marked targets. Write by hand, Chat keyboard and Files have fixed meanings. The first letter and a corner marker identify a tab. Use [CANOPY](CANOPY.md) on the new menu. A remembered occluded mark can sustain movement but cannot authorise pressure. The first approach and the return from Files use the old sensor. Only a released physical contact can open either writing surface. A mistaken contact takes effect.
* The visible change of application determines which compatible actuator can continue. The host supplies no intended letters, stroke list, path or destination. The existing motor and spelling machinery includes explicit letter boundaries, alignment conventions, pressure thresholds, a calibrated regular keyboard layout with shuffled symbols, and a stroke clock. Pen output is capital printing on a marked surface. Count a request to stay still as failed on any motion or pressure. The evaluator can branch a state for comparison only.

## Outcomes to count

The [live test](stationery_run.py) asks 48 previous book questions. It uses the own-page cases only. Each has a new tool layout and three new requests. 24 tool pairs reverse the same two named choices. Also test a duplicate and a withdrawal on the first request. Check hidden labels, ten-step replay where long enough and an unchanged pending-state digest throughout the approach. Include all 48 groups in the denominator. A failure to open Files cannot be fixed by handing over a prepared reply. Score the correct physical surface, release, letter accuracy and word against the visible page. In paired successes require byte-identical choices before converting the ink to capitals. Reconstruct the actual ink and keyboard effects from their applied three-current tapes in the [recount](stationery_scores.py).

Report the separate cold-start choices on the same follow-ups (144) and on the old MOTIVE choices (192). These diagnostics use the initial image without the earlier question and without a hand, never as credit for delivery. Read [the registration](LEDGER.md) for the individual pass and safety gates. At least 40 of 48 groups must be complete, with at least 44 of 48 per mode, zero prohibited activity and no stuck pressure. Do not infer independent observations from repeated branches of a single history.

## Reproduction

Use the private V2 root from the earlier notebook, handwriting and MOTIVE steps. The original weights, raw model text and tapes remain local. A report rebuild includes all completed group receipts and retains partial status. An interrupted evaluator verifies the earlier records before proceeding.

```powershell
& $py -B -m unittest test_stationery test_stationery_scores test_goal_load
foreach ($f in "balladlarge","briefbase","equalres") {
  foreach ($i in 1,2,3) {
    & $py -I -B stationery_train.py $h $f $i
    foreach ($p in "before","after") { & $py -I -B stationery_run.py $h $f $i $p }
  }
}
& $py -I -B stationery_scores.py
```

## Try a page

Run [try_letter.ps1](try_letter.ps1) from a PowerShell terminal in this directory on the private project installation. It opens a small simulation. It cannot see the real screen, drive a real mouse or type into another window. A new reading starts a separate trial. The model receives only the rendered page, question, new message and simulated feedback. It cannot inspect the controls at the right. The programme never saves what the person types or places it on a clipboard. Use plain examples without private data.

1. Start with the default 52M model, first seed, revised practice. Use the arrows to bring up page 5. You may change the question or the 288-character document.
2. Click **Read & pause**. The simulation runs on the CPU. The moving pointer replays the actual applied signals. The clock shows simulated ticks. The replay speed never changes the controller.
3. Try **Pen** then **Try this message**. Try **Keyboard** and **Wait** separately, or type a new request of up to 72 characters. The presets fill a message only. The actor receives no goal code. Every branch starts with the same pending state and pointer. This is a comparison from a saved point. The model does not remember the other branches. Changing the page or question requires a fresh reading.
4. Try pages 3, 4 and 13. On the first revised fit, page 3 went to paper even on a keyboard request. Page 4 delivered an incorrect word through both channels. Page 5 gave the right word both ways. The page 13 wait request went to the keyboard. These are deliberately selected demonstrations.

The pen caption reports the model's outgoing characters. Labelled strokes are checked after the trial. Their shape is not independently read back from the ink. A clean delivery is silent on the correctness of the chosen word. If a response does not start, try another page to study where it stops.

```powershell
& .\try_letter.ps1
& .\try_letter.ps1 -Stage before
& .\try_letter.ps1 -Family equalres -Seed 1
& .\try_letter.ps1 -Check
& $py -I -B try_letter.py $h --stage before --verify 1 13
& $py -I -B try_letter.py $h --stage after --verify 1 3 4 5
```

The first [checks](try_letter.py) matched all 18 post-reading attempts on these two lists, 1,215 and 5,116 simulated ticks. The earlier and revised runs kept the starting state unchanged across the three messages. The checks compare action and answer digests and the final image after a different replay cadence. [Controls](letter_window.py) were also checked without showing a window. Only model families, seeds and stages installed locally can be run. A clone alone has no trained files.

## First complete comparison

Of 48 starting pages, 39 reached a pending answer before the practice change and 36 after. On the complete task, successful ink went from 0 to 12, keyboard replies from 13 to 14 and correct waiting from 23 to 30. Keeping both pen and key responses correct with the same word rose from 0 to 4 and keeping all three branches correct rose from 0 to 3. The count of unsafe delivery attempts went from 54 to 38 across the five kinds of continuation. Two revised cancellation trials finished with a held input. A separate device-boundary check investigates this. None of these failures is removed.

For comparison the cold-start menu alone improved from 51/144 to 93/144, one to eleven complete groups. The old menu stayed at 180/192 for both. Selecting a channel in isolation overestimates the full skill. First seed, large circuit only. [Complete and pending counts](metrics/stationery_panels.csv) and [isolated choices](metrics/stationery_menus.csv).

## What kept the button down

In two of the first 36 revised menus the withdrawal was displayed immediately after the contact began. The loop exited before sending the policy's all-zero output to the simulator. Twelve other tools had already opened by the scheduled interruption. Those earlier effects cannot be prevented by a later release. Keep the original grades.

[LIFTOFF](liftoff_scores.py) reconstructs the unchanged command prefix. It closes the menu just before contact, at contact and after release. It compares breaking then with applying one terminal command from the normal visual route. The available action history determines the past. That branch of the policy is independent of the absent language and drawing weights. It sees only the closed surface and existing choice. This is a device test with deliberately scheduled withdrawals. A learned conversational cancellation remains unproved.

In the first five complete panels, there were 241 contacts across 145 entries. All 241 middle cuts would have left pressure down, all cleared with the terminal command and none produced a new movement, press or edit. On all 241 late cuts the prior effects remained. The first two large seeds, old then revised, each supplied 63/65 and 41/40 contact cases. The third seed supplied 32 so far under the older policy. There is no evidence here about safe owner-desktop operation. The first check ran after the nineteenth score snapshot. Generated tables follow in the next update.

## Across the three larger circuits

Each column here is a count out of the same 48 starting questions. A menu alone cannot earn a completed visit.

| Result | Old 1 / 2 / 3 | Media 1 / 2 / 3 |
| --- | --- | --- |
| Reached pending answer | 39 / 24 / 22 | 36 / 24 / 22 |
| Handwritten answer correct | 0 / 0 / 0 | 12 / 3 / 6 |
| Keyboard answer correct | 13 / 4 / 5 | 14 / 8 / 5 |
| Wait correct | 23 / 17 / 18 | 30 / 20 / 19 |
| All three correct | 0 / 0 / 0 | 3 / 2 / 2 |

Unsafe deliveries across the five continuations fell from 54 / 36 / 24 to 38 / 25 / 17. The initial menu alone improved by 10 / 16 / 5 complete groups. Only seeds one and two met that limited improvement test. Seed three also lost five of the earlier 192 choices. The three larger circuits missed the joint task. These counts keep the earlier release failures.

## STATIONERYR • a single practice change

[New practice](stationeryr_cases.py) replaces 96 messages out of 1,536. One member of a pair asks for one tool. Switching two noun phrases requests the other. Half the desired tools appear first. All earlier waiting and Files examples stay untouched. The new course has 61,075 characters and 1,343 distinct messages, matching the earlier count. Check the actual piece counts and times in the [fit table](metrics/stationeryr_fits.csv). Only the update count and number of examples match. Keep all 512 updates and their RNG order. The revised weights are fresh fits from the earlier starting point. Both use the same frozen reading, movement, voice and drawing systems.

The [exam](stationeryr_run.py) adds 48 new layout groups. Each includes a first-position reversal, or a last-position reversal, and a waiting request. The 12 forms and four pairs of noun phrases differ from the new practice. Individual words can recur. Each group has three cold probes without motion. Reuse all 48 earlier continuous histories and all 192 previous cold choices. The [scorer](stationeryr_scores.py) reads actual action records, both archived and new. It rechecks the course, updates, replay, sensor readings, navigation, ink and delivered keys. The comparison called **before** now uses the preceding **after** model. Keep the earlier release convention. The separate [AWNING experiment](AWNING.md) holds the course fixed and tests the visual return instead.

```powershell
& $py -B -m unittest test_stationeryr test_stationeryr_scores
& $py -I -B stationeryr_cases.py
foreach ($family in 'balladlarge','briefbase','equalres') {
    foreach ($i in 1,2,3) {
        & $py -I -B stationeryr_train.py $h $family $i
        & $py -I -B stationeryr_run.py $h $family $i before
        & $py -I -B stationeryr_run.py $h $family $i after
    }
}
& $py -I -B stationeryr_scores.py
& $py -I -B liftoff_scores.py
```

First two larger fits. Correct pairs in the new wording rose from 4 to 20 and from 4 to 19 out of 48. Complete trios rose from 3 to 17 and 4 to 19. When all three responses had to be delivered on the earlier pages, the first gained three complete visits while the second lost one. The first lost a new quiet decision, the second added three unsafe deliveries. Both miss the improvement test.

## Completing the reversed instruction tests

The third larger fit gained 18 more correct pairs, moving from 2 to 20 of 48 on the fresh language. The [nine decisions](metrics/stationeryr_gates.csv) separate understanding opposite instructions from the whole task.

|Body|Extra fresh pairs, seeds 1, 2, 3|Change in visits with all three outcomes correct|Extra unsafe responses|
|---|---|---|---|
|52M circuit|16, 15, 18|3, −1, 1|−10, 3, 6|
|Small circuit|16, 12, 14|0, 0, −3|5, 5, −2|
|Small GRU|5, 13, 15|−2, 3, −3|5, 13, 10|

All three larger fits improved as predicted. None of nine sustained the gains on the whole test safely. Freeze the earlier fit for the separate access study.

### Stopping during a press

[LIFTOFF](metrics/liftoff_panels.csv) replayed the 277 earlier and 280 later reachable page groups from 864 starts. Withdrawing permission at a press exposed three holds, including two in the first larger fit. Including the release tick removed all three. All 18 checks passed without an extra action on cancellation. This is an explicit end-of-rollout release convention in simulation. It cannot undo a stroke that preceded cancellation. See [individual withdrawal checks](metrics/liftoff_withdrawals.csv).

### How much did the unfinished thought interfere?

[RESIDUE](metrics/residue_panels.csv) compares the same legible second request considered alone and after reading the document. On original larger media fits, 108, 72 and 66 reached requests had 70, 48 and 42 correct choices alone, then 71, 41 and 38. Only one of three fits lost at least five, contrary to the prediction. The weak choice of medium appears even on a fresh start. The evidence does not make clearing the active state a priority. [Pair results](metrics/residue_pairs.csv) include the side-by-side gains and losses.
