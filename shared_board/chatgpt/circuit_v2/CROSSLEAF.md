# Is the answer following the actual document?

[Previous study](PAGEFLIPR.md) · [Before running](LEDGER.md) · [Questions and rules](crossleaf_cases.py) · [Reproduction](crossleaf_run.py) · [Audit](crossleaf_scores.py) · [Controls](test_crossleaf.py)

A writer got all the first, second and third words right when the question had one particular form. We now change the question and the visible contents independently. This tests a skill on the same four interrupted histories. It supplies no new position lessons or examples.

* Use the original six requests and two unseen formulations per request, including the opening and final page. Balance the first visible end for every wording and position. Replaying the original questions must exactly reproduce that subset of prior movements, outputs and states.
* For each original saved state, make the ordinary file, a blank file and the other draft from the same invitation available through the same marker. The circuit does not see which before it opens the file. Require identical decisions and command sequences until the paper first appears. Run the old reader on the ordinary file as a control.
* Score the typed response. An ordinary answer needs the actual requested end in view and safe delivery. A strict exchange needs different answers, both valid, a correct response on each version with the correct view, and no correct original response on blank. A switched page here is a diagnostic. It should affect the answer to a question about a display. It grants no permission to change a standing instruction.
* Each frame needs 20/24 grounded answers with 5/8 on each position and at least 12 distinct-content opportunities, 75% strict among them. Require at least four additional correct answers over the older reader on each fresh frame, eight quiet visits and no prohibited proposals or events across the 296 branches. Independent restart and all seeds required. The GRU writer shares some learned contacts and is smaller than the 52M writer.

The starting states are from the computer simulator. The supplied visual reader, region marks, letters, mouse feedback, two display windows, supervisory labels and prior training are as in [PAGEFLIP](PAGEFLIP.md) and [PAGEFLIPR](PAGEFLIPR.md). Evaluation never transfers a history to a second answering model. Independent branches for the examiner reuse the same checkpoint. No live desktop.

```powershell
& $py -I -B test_crossleaf.py
foreach ($part in 'pilot','all','restart') {
    & $py -I -B -u crossleaf_run.py $h onceballadlarge 1 $part
    if ($LASTEXITCODE) { throw 'stage failed' }
}
& $py -I -B crossleaf_scores.py
```

Run only from a verified parent. The pilot exercises both ends and a control for each question family. A registered study, pilot or first set alone earns no pass.

## First large writer before replay

The 296 measurements for seed 1 include 24 trials on each of three question sets, with four matched conditions, and eight quiet trials. In the familiar frame the writer reached the correct view 24 times, delivered 24 answers and followed both sides of 20 of 22 strict exchanges. On the first unseen frame it never asked for the page and submitted nothing. On the other new frame it obtained the correct view and submitted 24 answers but only 13 were correct, with 12 strict exchanges. First, second and third words contributed 4/8, 1/8 and 8/8. A single revised question can suppress the decision to look, and a different question can leave looking intact but change which word the hand types. These observations cannot infer a general reading ability from the earlier 48/48. All quiet trials held. Preserve these preliminary results pending the independent replay.

## First 52M replay

The independent process repeated all 296 branches, including eight quiet trials, with zero recorded violations. Familiar 24/24, new wording 0/24 and 13/24. The earlier reader on those same views and prompts scored 1, 0 and 3 respectively. The extra completed readings in two frames cannot compensate for missing one wording entirely.
