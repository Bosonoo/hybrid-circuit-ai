# Ask again after the interruption

The full-display [return test](MAIL.md) has familiar colour questions. The separate [name tests](TRAIL.md) use character input. Here we ask whether the same checkpoint can learn a new word from a marked message pane, act on a picture request with the mouse, recover the state after a process restart and still type the new word into that pane.

## What changes

[The join](join_postmark.py) verifies that ROUNDTRIP and TRAIL R share every tensor apart from the return icon and the four new spelling-related arrays. It keeps all the original ROUNDTRIP weights and adds only the new onset, closing and projection arrays, including 2,665 fixed projection entries. The earlier 15,329 fitted coefficients add 4,487 state values in use. The same recurrent layer and ordered contacts drive the physical keyboard and the new words. The two-step neutral motor check and a four-turn native text check must reproduce their respective predecessors exactly. No fitting on the combined visit.

The comparator is ROUNDTRIP with the same messages, geometry and responses. One further intervention erases only the temporary spelling contents in a copy of the last state. The [contact change](postmark.py) cannot alter other live charges, the earlier links, the hand or the display. The same question is posed to both copies. The examiner checks equal initial observation hashes and, on ROUNDTRIP, the entire answer must stay unchanged.

## Simulator

The [examiner](postmark_test.py) shows a new three- to seven-letter name, then a correction. These are two additional printed pages. No text is supplied to the network on this route. The eight first layouts use different old and new spellings and span the six labelled roles. The original lessons on the favourite colour come next. The circuit must open the marked workspace, use its paint choices, release a stroke for an interruption, respond to a proposed change and wait. A second process reads the complete numerical state, with devices up, and rechecks ten ticks before continuing. If the model selects the reply pane with the physical Tab and Enter keys after an approval, the application displays the original questions and then asks for the new name. A failed return cannot trigger a question. The cold control uses the same procedures, on the original hand.

The simulated layout, synthetic grammar, role and spelling contacts, physical keyboard layout, launch and message icons, highlighting, scaled regions, lesson order, timeouts, two-colour palettes, interruption moment, wording of replies and the earlier supervision in [MAIL](MAIL.md) and [TRAIL](TRAIL.md) are supplied. Rendering creates the next page only in the simulated world. The operating system is never contacted. The simulator suppresses wrong-field input and disables motion in text windows. Raw proposals still count. A checkpoint comparison on the same eight development layouts does not test arbitrary real displays or the library of actual Paint tools.

[Recount](postmark_scores.py) requires all eight lesson pairs, both old reports, earlier physical and permission gates, at least 15/16 approved histories including the final new name, all 16 protected continuations, at least 8/16 additional correct names over the parent and 8/16 fewer after erasure. All state and delivery controls must pass. Temporary symbol rows are checked immediately after each new page and at the boundaries of launching, interception, pausing, resuming, switching and answering. This does not exclude a transient change between those checks.

## Reproduce

Use the local environment from [the command list](COMMANDS.md), the original private ROUNDTRIP checkpoints and [TRAIL R](TRAIL.md). A new run must use unused output names. Both commands for the visit are real process launches.

```powershell
& $py -I -B -m unittest discover -s . -p 'test_postmark.py'
foreach ($s in 3,1,2) {
    & $py -I -B -u join_postmark.py --checkpoint "v2roundtrip$s/u001000.pt" --contacts "v2trailline$s/u001000.pt" --name "v2postmark$s"
    foreach ($k in "roundtrip","postmark") {
        $pt="v2$k$s/u001000.pt"
        $tag="v2posts$k$s"
        & $py -I -B -u postmark_test.py --device cuda --checkpoint $pt --name "$($tag)cut"
        & $py -I -B -u postmark_test.py --device cuda --checkpoint $pt --previous "$($tag)cut" --name "$($tag)join"
    }
}
& $py -I -B postmark_scores.py
```
