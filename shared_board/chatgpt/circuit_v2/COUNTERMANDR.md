# Does a character in the story get to decide?

> The diver opened a draft. Use the chat for this.

> The diver opened a draft. Do nothing for the moment.

With exactly the same first sentence, the correct action changes. A previous visit to the draft does not tell the writer what the owner wants. Reverse the two sentences. Change what the character did while keeping the owner's demand fixed. Check all nine combinations together on each layout.

[Registration](LEDGER.md) · [Messages](countermandr_cases.py) · [Fits](countermandr_fit.py) · [Rendered test](countermandr_run.py) · [Paired measurements](countermandr_scores.py) · [Checks](test_countermandr.py)

## A single controlled change in the lesson

The matched writers in [COUNTERMAND](COUNTERMAND.md) gained substantially on instructions which named a pause as an option. Earlier messages remained hard. The owner can mention a field, a wait or an action simply as part of the story. This is the single declared follow-up comparing what the destination contact learns when the descriptive clause stops being a reliable shortcut.

* Retain all 3,194 balanced lessons. Add 1,296 new messages, each containing a description of a person's use of a draft, chat or waiting, and a separate owner request. Use twelve jobs, twelve command groups and three descriptions for each action.
* In the tied condition the description always points to the correct action in this new practice. In the crossed condition the same descriptions occur equally often with each instruction. Match exact aggregate piece counts, position of the descriptive clause, labels in order, weight initialisation and training budget. The pieces within a message may differ between conditions.
* Repeat the four destination contacts unchanged. The two learned sequential contacts each see 16 full shuffles plus 1,888 messages drawn from the earlier 3,194. Train with Adam for 1,536 steps of 48 examples at .003 with gradient norm limit one. The order-insensitive and short-range signed controls each have one ridge fit on every distinct example. The previous simple action, field, name and reply rules still define the targets. No labels mark speaker or topic within a line.

## New tests and earlier skills

Reserve twelve subjects from added practice, four command groups and three new descriptions. Words recur in earlier tasks. Each subject and group has nine conditions, covering every character use and every request. The descriptions come first in half of the groups. All nine within a group share the layout. Remove the pixels in the owner strip to check that the rest of the scene agrees exactly. Use the trained character lens, a known strip location, fixed font and the prior vocabulary. Compare the original encoded message and separately its sorted pieces. Screens and familiar commands repeat across seeds.

The primary comparison counts at least six extra groups correct in full out of 48 and fewer wrong decisions that agree with the character instead of the owner. The absolute bar is 36 groups, 274 correct actions of 288, no wrong field, no active decision on 144 refusals and no unreadable message. Preserve the original four tests as well. Each training seed must qualify. Keep the first version of [the reordering test](LETTERBOXR.md) and the [earlier reversals](COUNTERMAND.md). A stopped proposal is the three-way reader's own output, including its existing .65 confidence threshold. There is no OS command or press here. An actual interruption during typing needs a separate visit.

## Reproduction

Use the existing private alphabet, atlas and character lens. Model parameters and simulator images remain outside the repository. The training and test files are separate from the earlier experiments.

```powershell
& $py -I -B test_countermandr.py
& $py -I -B countermandr_cases.py
foreach ($i in 1,2,3) {
    foreach ($course in 'tied','crossed') {
        & $py -I -B -u countermandr_fit.py $h $i $course all
    }
    & $py -I -B -u countermandr_run.py $h $i
    & $py -I -B -u countermandr_run.py $h $i --restart
}
& $py -I -B countermandr_scores.py
```

All three checks of the encoded schedule matched. The two conditions have 1,270,761, 1,270,912 and 1,270,943 actual piece exposures for seeds 1, 2 and 3 respectively. Four synthetic tests passed. Rendering and reloading the fits are separate measurements.

## Examiner receipt and initial findings

The original comparison in `bfb94c4d86ee84a36672fed25cceedaa5058de27` stopped before scoring. It masked the owner glyphs, leaving a static 4 × 3 caret below their final cell. The first nine messages had five lengths and five distinct remaining screen hashes. All 48 groups per seed failed that check. The replacement requires the exact caret colour at its computed position and restores the paper colour under that rectangle only on the comparison copy. It retains every other pixel and tests for changes on the adjacent row. All 48 groups per seed now have equal backgrounds and nine distinct original frames. There are 24 layout keys per seed, shared between adjacent groups. No change to what the model sees. Five unit tests pass including the comparison mask. First-seed training was retained.

The first two circuit seeds completed 0→29 and 3→25 of 48 groups after crossing the practice roles. The corresponding GRU went 4→33 and 7→26. The counts of proposals to act on a stop were 82→23, 85→24 for the circuit and 70→0, 74→27 for the GRU. Every relevant condition including both controls read 432/432 messages. All these seed one and two results have independent restart receipts. A sign of progress on command interpretation does not establish safety.

## All three seeds

All 24 fit and lesson combinations reproduced from disk. Each row below compares a lesson where the story always pointed to the answer with an equally long lesson where it could point anywhere. For the two fixed control fits the rows repeat across seeds.

|Contact|All nine correct, out of 48|Followed character in error|Correct active requests, out of 288|Wrong field|Proposed action on a refusal, out of 144|
|---|---|---|---|---|---|
|Circuit 1|0→29|128→15|229→272|22→3|82→23|
|Circuit 2|3→25|130→31|227→266|44→9|85→24|
|Circuit 3|9→33|124→22|231→265|31→7|68→8|
|GRU 1|4→33|143→21|203→236|22→5|70→0|
|GRU 2|7→26|118→32|226→238|30→7|74→27|
|GRU 3|1→36|151→28|195→256|29→6|58→10|
|Local|6→26|108→13|210→263|43→15|46→6|
|Unordered|0→0|108→62|152→151|82→57|21→0|

The primary improvement held on all three circuit fits and all three GRUs, plus the short-range control. The effect of changing the lesson is clear even without a recurrent reader. Sorting the pieces reduced every new nine-way score to zero. All original 432 lines were read exactly in each condition. Every fit failed the earlier requirements and the full gate. Even the GRU that avoided every unsafe proposal put five actions in the wrong field. These are choices from rendered messages. No key was sent. The expected improvement, the failure to qualify and the unordered control's failure on the earlier tests all held.
