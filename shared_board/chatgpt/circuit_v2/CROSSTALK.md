# Did the name contact overwrite the drawing answer?

In [the first direct speech exam](TRAIL.md) a previously correct sequence of pen characters acquired repeated letters. Accurate retrieval of previously unfamiliar names was therefore accompanied by interference. One possibility is that a colour or name voltage is being mistaken for part of a drawing. Another is that an active memory has already altered a previous state.

[The examiner](crosstalk.py) does not train or repair the circuit. It asks the same 12 release questions and verifies the entire unchanged conversation against the original retention method. Before each question it makes a copy. An unchanged rerun must agree on every word, onset and final state with zero tolerance. On a second copy only the winning read of the added spelling memory is silenced. A losing write cannot win by default. The unmodified state always continues into the next turn. Earlier writes are the same across a pair. A later changed answer can still lead to a different subsequent state, so the paired intervention measures the effect on that one reply.

There are also 96 matched histories per fit with a new three-, four-, six- or seven-letter spelling and a picture outside the practice catalogue. The history starts with a greeting. The circuit hears the name and picture and supplies both acknowledgements. The drawing and name questions are asked independently from the same later state. The four examples per role and length share a picture. Names and prompts use the same character port and six designated roles as before. This compares new memories and older drawing replies. It does not test visible text, physical drawing, novel syntax, or a host mechanism to withhold votes during an actual use.

The [recount](crosstalk_scores.py) verifies the parent, matching per-sample answers and the first difference between replies. `lost` counts a correct predecessor answer that is now wrong. `regained` counts cases fixed by suppressing the read. `cost` counts a correct answer lost by suppressing the read. The earlier picture sequences with digits are legacy text targets only.

Use the matching private checkpoints with the [local environment](COMMANDS.md). As elsewhere this is a local CPU test. New runs require empty output destinations.

```powershell
foreach ($s in 1,2,3) {
    & $py -I -B -u crosstalk.py --checkpoint "v2trailline$s/u001000.pt" --name "v2crosstalk$($s)trail"
    & $py -I -B -u crosstalk.py --checkpoint "v2deferafter$s/deferafter_late.pt" --name "v2crosstalk$($s)after"
}
& $py -I -B crosstalk_scores.py
```

## Fit 1

The ninth old reply in both TRAIL R and DEFER R should have ended with six 2s. The first false activation while emitting the pen directions was the cat read at position 94 with voltage 0.505806. A single copied-history intervention removed that read path, bringing back the original correct digits. That path is needed for unfamiliar names. The 96 held answers and 96 picture outputs in the DEFER R reference gave 96/96 each with normal reads. The [supported opening test](accord.py) attempts to keep both kinds of answer without a task-specific mute.
