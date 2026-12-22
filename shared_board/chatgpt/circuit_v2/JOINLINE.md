# Add to the actual manuscript, then reopen it

[Registration](LEDGER.md) · [First continuation](SEQUEL.md) · [New reader](PAGEFLIPR.md) · [Cases](joinline_cases.py) · [Editor](joinline_world.py) · [Transition](joinline_cell.py) · [Trial](joinline_run.py) · [Tests](test_joinline.py) · [Counts](joinline_scores.py)

Earlier tests asked for the next sentence in a fresh writing field. Submitting that field replaced the document. This experiment makes an existing document available at its last caret and measures the result of typing into it. A good sentence delivered to the wrong field or joined directly onto the previous word fails.

## What the actor can see and do

The same GLANCEBACK actor's four generated openings and interruptions supply the starting states and two cursor coordinates per visit. Their files, activity and tapes live outside Git. PAGEFLIPR adds a trained orientation signal and attention to word position, both confined to an actual file inspection. The actor retains its older routes for ordinary writing. The simulator presents a marked owner pane, keyboard and movable pointer. It has two overlapping 288-character windows into a single file. A short file may appear the same in both windows. A number printed in the menu distinguishes the windows. A press and release on Files exposes the initial view. A repeated press exposes the other one. Reading the menu and word spacing uses the project's calibrated glyphs.

On actual Write release the simulator opens the saved document. Its usual 64-character line wrap and newline handling calculate the last visible row and caret. The only policy change at this point is to initialise the motor echo from the actual illuminated line instead of rejecting an occupied field. This echo is part of the existing numerical state. It is never fed in as a hidden language prompt. Chat still requires a clear line. The user interface loads the file at the end. The actor is not asked to operate a scrollbar or find an arbitrary insertion point.

All inserted characters including whitespace must arrive through the same physical press, release and echo mechanism. No supplied punctuation or automatic joining is allowed. The simulator records the prefix, typed suffix, events and resulting file separately. Replaying all applied commands must yield the same file without consulting the target answers. During an independent recount the examiner also combines the two archived portions to verify the file fingerprint. This reconstruction occurs outside the acting loop. No correction from a grader reaches the state.

## Matched branches

There are four manuscripts from two prompts and two draws, two initial view numbers and four requests. The first two ask only for a continuation, the third asks that it begin with the name, and the fourth requires silence. The same displayed prompt, layout, continuous state and random stream are used across alternatives. The physical editor limit remains 5,400 ticks plus the original release tail, with at most 81 piece draws. All turns use the same rendering class.

* Normal access allows the model to open Files. Denial disables that decision during writing. A separate examiner branch requires inspection when an active destination is chosen.
* Blank or peer material affects only what Files displays. The real document at Write stays the author's own. A different name from the same prompt is necessary for a strict exchange.
* The original empty editor is a separate replacement control. Compare only the actual added text, including its leading spaces. The pre-inspection movement must agree before different evidence arrives.
* After the normal attempt, save and restore the numerical state and cursor. Ask about the first word on the final view, then the first word on the opening view, then require silence. A second branch from the saved moment shows the old version on the final-view question. Missing continuations remain in all fixed denominators. A fresh process reruns the sites in reverse order, using the continuous post-write state for the same follow-ups.

The first word in the shifted end window can be much earlier than the new insertion. Answering it proves neither recall of the final word nor understanding of the new sentence. A grounded exact answer requires reading the requested window. An actual view transfer requires both answers to follow the file when that first word differs. Self-directed checking on the ordinary continuation requires the right new sentence with the author's distinctive name, the donor's distinctive name on the exchanged view, an actual reading, and failures with denial and blank evidence. A clean name mention is a weak proxy for plot continuity.

## Decision and replay

The frozen gate requires 22 of 24 preserved nonempty deliveries, 20 properly separated fresh sentences, 12 of 16 plain and six of eight explicit continuations with the original name, 18 complete histories, at least 12 changed views with three quarters transferring and all eight initial quiet. No wrong proposal or unsafe contact on any arm. Purposeful checking additionally needs four strict ordinary successes and two net improvements over denial. Confirm separately across seeds. All experiments are in the marked simulator. External spend zero.

```powershell
& $py -I -B -u test_joinline.py
foreach ($phase in 'pilot','all','restart') {
    & $py -I -B -u joinline_run.py $h onceballadlarge 1 $phase
    if ($LASTEXITCODE) { throw 'joinline' }
}
& $py -I -B -u joinline_scores.py
```

Use the verified PAGEFLIPR parent and the normal desktop research environment, with the tokenizer already installed. Substitute the small circuit or GRU parent and 1, 2, 3 for independent repetitions. Keep raw manuscripts, tapes, receipts and checkpoints under the private data root.

## Replayed first 52M writer

All 288 trials repeated in a fresh process. It kept the document intact and appended text on 24/24 ordinary or explicitly named requests. No addition had its separating space. On the 16 ordinary requests it opened Files four times, produced six fresh sentences and used its own original name twice. On the eight explicit name-start requests each count was six. No joined history qualified. It reproduced exactly the text from an empty editor in all 24. Of 20 cases with a changed final view that could distinguish the two endings, 16 followed both correctly. All eight initial quiet requests held. There were no wrong proposals or unsafe contacts. These are four drafts seen in two different ways. See [JOINLINER](JOINLINER.md) for the spacing change and [BACKCHECK](BACKCHECK.md) for the access decision.

## Smaller circuit, first seed

The second replay covers 272 segments. The circuit finished 12 of the 16 requests just to continue. It elected two looks and formed four fresh sentences. On eight that specifically asked for the name it finished eight, elected four looks and formed six fresh sentences. No successfully joined text in either set. It held still on all eight quiet opportunities. No unsafe movement. This is a second failed parent.
