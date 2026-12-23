# Does the writer need to keep an event active?

An early look at the facts can move a verb before a noun is spoken. That leaves two questions. Can the writer carry the relevant evidence in fewer numbers, and is that evidence still influencing it well into a story?

## What is under test

The added CUEBOOKR path uses three reads of 131 contacts, constant within a turn. [Its cell](cuebookr_cell.py) combines that information with the identity of the writer's provisional alternatives. The [new cell](foreplan_cell.py) can take the same 393 inputs once and store their 192 projected values instead. The original readout and spelling trace keep their own inputs in all conditions, so this does not by itself save total state. It isolates when the *additional* influence matters.

Holding this projection and recomputing it from constant reads are algebraically equivalent. Bit equality is the positive control. The distinct comparisons with the exact writer, mask, late reader, draws and prefix held fixed are

* turn off the extra projection after four emitted pieces
* turn it off after 24 pieces
* at 24 transfer just this projection from the twin with the opposite working instrument
* at 24 transfer it from the other possession assignment with the instrument still the same.

The first twin can also change occupation. The last isolates an occupation change without changing which device works. Both swaps and the erasures are examiner interventions. The [examiner](foreplan_run.py) receives no words to force beyond the initial request. A numerical snapshot holds the author, provisional output, onset, active flags, original observation, spelling, all four earlier readings and carried voltage. Each branch starts at a fixed tick. The shared draw stream is indexed in the original sealed deck. The second process begins again, compares the snapshot arrays with zero tolerance, reloads the saved arrays and checks the complete continuation in reverse panel and intervention order. No edited text or generated samples enter the repository.

## Frozen test and limits

See [the registration](LEDGER.md) under V2FOREPLAN. Per fit, 12 even-numbered situations, two wording families and four possession and usability directions. Same set across fits, all outside practice. Each of the 96 requests has six arms. The original CUEBOOKR fit used the complete deck, so these are familiar to the examiner. An independently fitted memory for revising or protecting goals would be a further experiment. No true interruption or unprompted decision to keep a goal is being claimed here.

`complete` counts a story with structure, correct occupation, tool, correctly placed signal and a compatible action from the established broad stem check. `first` checks the first known action attached to one of the two named tools. `rival_action` checks for a compatible action on the other device. The stronger causal criterion requires gains in complete events and a transfer in actions under the swap, with only small damage to the identity of the item when the other occupation is supplied. Reuse counts refer only to the last synthetic lesson. Read [the full grading](foreplan_scores.py) alongside the arithmetic test. Device and version differences from the historical execution remain visible. This test is conditional on the individual returned parent for each seed.

## Local commands

Use the same private data setup as [CUEBOOKR](CUEBOOKR.md). Seed 1, 2 or 3 as `$i` and `barebriefbase`, `onceballadlarge` or `bareequalres` as `$a`. The parent must have completed replay and the masked reading must be sealed for a large fit. No new training or paid work. The small sample tested the timing switch through 813 author ticks on one 12-lane panel.

```powershell
foreach ($phase in "exam","replay") {
    & $py -I -B -u foreplan_run.py $h $a $i $phase
    if ($LASTEXITCODE) {throw $phase}
}
& $py -I -B foreplan_scores.py
& $py -I -B test_foreplan_public.py --public
```

## First completed replay

Small circuit 1 can equivalently keep 192 currents once or recalculate on all 96 stories. Familiar full events out of 48 were 29 both ways, 0 on the four-piece pulse, 1 with removal after 24 and 0 with switched evidence. There were only three additional compatible actions for the donor item. The later spelling path still read its original values. Identifying the requested device fell in six cases when switching occupations. Reworded whole events were just 2 intact. Neither wording passed. The decision table records differences for pulse, erase and exchange. Read actual counts from [panels](metrics/foreplan_panels_01.csv).

## First 52M fit

On familiar wording, carry and continuous gave 39 complete events of 48, with identical output. The four-piece pulse gave zero. Removing just this projection at 24 gave 2. Swapping it gave zero for the original target and nine extra compatible actions on the donor's item. The occupation control lost one item. This clears the familiar causal screen for one author. On changed wording the corresponding event counts were 6, 6, 1, 1 and zero. The donor comparison there gained 15 but switching occupations lost eight items. Failed. This result favours sustained access over a brief pulse. The simple recalculation control already matches sustained access. It provides no advantage to storing a projection when the facts are unchanged.

## Second matched fits

Small seed 2 familiar complete events out of 48 for continuous, carry, pulse, erase and swap respectively 21/21/1/1/0. On changed phrasing none of those five conditions succeeded even once. Large seed 2 gave 39/39/2/4/0 and 9/9/2/0/0. Its independently rebuilt reader is ineligible for a comparison with historical outputs. It is the same reader on both sides of this within-run contrast. Neither seed-2 fit passed the full causal screen. [WISHBONE](WISHBONE.md) adds a recurrent proposal and changes the evidence through a conversation. This study keeps a static projection of fixed evidence.

## Last static replays

All nine fits, 5,184 evaluations including interventions. On seed three the small circuit completed 25 / 25 / 0 / 1 / 0 under continuous, carry, brief, erase and exchange on familiar assignments. The 52M writer got 41 / 41 / 0 / 0 / 0. The small recurrent comparison got 20 / 20 / 0 / 1 / 0. The larger fit used its rebuilt contact on both sides. With changed wording the smaller writers had zero for all five. The 52M writer got 17 / 17 / 1 / 0 / 0. Removing the ongoing contribution damaged the trained result, yet replacing it rarely gave the donor's action. Across the three larger fits, unchanged continuous access produced 39 / 39 / 41 complete familiar events and 6 / 9 / 17 with changed wording. A static held copy gave the same counts. No advantage for holding the projection under constant evidence. The return after interruption is a distinct problem.
