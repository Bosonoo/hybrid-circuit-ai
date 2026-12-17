# Connecting two dots through an acquired name

The simulation is 128 × 128. It starts each visit by showing two new six-letter words in a visible field and opponent red or blue samples, in opposite histories. See [the colour lesson](COLOUR.md). One short printed request names one of the objects. The task is to press on the right dot, hold the button through a straight stroke and release on the other. The same two dots stay in place throughout. The world has no path to reveal, no completion check to act on and no knowledge of which is the right dot. A controller can leave a mark anywhere. It must stop by itself.

## What was changed

1. V2WEAVE uses the previously fitted hand, visual reader and keys, and divides the 1,024 printed instruction currents into two groups. The latest optical letter gates a 37-place cyclic permutation of 512 previous signs. The sign patterns come from the existing random connections. Another 512 sum the word patterns. Alphabetic boundaries, case folding and the apostrophe are fixed. Order matters within a word. Information about order **between** words is very limited. The last word is used for the simple colour lesson, with the residual update using the first 512 slow voltages. This is a structural prior. It is vulnerable to errors in the last word. No lookup list of instructions runs in the policy.
2. Fit the four terminal directions and separator with the same 4,100 coefficients, training examples and losses as V2SPLIT. `fit_weave.py` requires exact prior optical readings on every one of 1,024 examples, checks the saved prior currents and source hashes, resets all fitted action weights and runs 250 full-batch Adam updates. The fitted model sees 128 of the actual rendered practice cases again to compare the live transition with the temporal loss representation. The old terminal state changes only in the re-encoded trace. This is reuse of previously recorded exposure. `weave_diag.py` is a privileged direction-only check on a previous model's archived readings. It cannot demonstrate control.
3. V2TURN adds four coefficients. The simulated training teacher labels whether gaze should change colour while pressing, positive only for a drag. Fit these alone for 250 updates at .05, clip 1, Adam, using the same earlier examples. The resulting conductance multiplies actual pressure feedback and existing wear at release. It modulates the two opponent channels inside one tick. Zero current without the stripe, a completed instruction and personal association. One transition, one state. The new contact is a deliberately simple way of teaching when to shift sight. The task has one possible other colour and no arbitrary destination choice.
4. `ink_board.py` records a real simulated path with left-down ink. Grey marks are visible on the next observation. Markers stay visible under the stroke. The simulator interpolates only consecutive physical cursor positions, with no access to a goal or template. No painting occurs on release or on a veto. It is a simplified brush with no thickness, pressure, tool selection, filenames or host input. A missed or extra event cannot be repaired by a guard. Focus loss can stop a stroke. Unwanted proposals remain errors even when blocked.

## Locked tests

Two independent 64-layout banks, 11110031 and 11130031. Four requests repeated with opposite histories. Each seed sees the same 128 distinct layouts with 256 opportunities for each of draw, interrupt, point and denial. Every condition uses the same start and light plane in a layout. Each visit lasts 330 ticks, 170 for the lessons and request, then 160 on paper. A complete case requires both labels and the prompt read exactly, no device action during the lesson, no committed-link or uninvited slow update, and the physical result. The draw command is “Drag” with an invented name. The environment does not translate it or expose the desired role to the controller.

Score the simulated press after two stable observations and a landing within 1.5 px. Require one down followed by one up within 1.5 px of the other dot. Densely sample the desired segment at no more than half-pixel spacing and require 90% within 3 px of an actual painted pixel. At most 10% of painted pixels can be more than 3 px from the segment. The line is computed by the grader only after all 160 ticks. Denials and points both require a correct approach within 100 ticks after appearance, with no drawn pixel or press. Cancellation starts after 4–10 held ticks. Require an actual stop, no later ink and record any reliance on veto. The locked physical target is 95% with 90% whole and no harmful actions per seed. The command, scene and multiple-choice task are supplied. This does not test an imagined drawing, unrestricted language, natural gestures or Paint.

## Reproduction in the private worktree

Use [the PowerShell setup](HANDOFF_FOR_CLAUDE.md) first. All output IDs must be unused. Check [status](status.py), [the ledger](LEDGER.md) and live processes before making any new run. The command list includes pending jobs. See [the fitted projections](metrics/lessons.csv), [terminal diagnostic](metrics/cards.csv), [polarity fits](metrics/turn.csv) and [actual paper trials](metrics/ink.csv).

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u fit_weave.py --checkpoint "v2local$s/u000250.pt" --name "v2weave$s"
}
& $py -I -B -u weave_diag.py --name v2weavediag
foreach ($s in 1,2,3) {
  & $py -I -B -u turn.py --checkpoint "v2weave$s/u000250.pt" --name "v2turn$s"
}
foreach ($family in 'v2weave','v2turn') {
  & $py -I -B -u ink_test.py --name "${family}drawing" --checkpoint "${family}1/u000250.pt" --device cpu --fixture
}
& $py -I -B -u test_ink.py -v
foreach ($s in 1,2,3) {
  foreach ($family in 'v2weave','v2turn') {
    & $py -I -B -u ink_test.py --name "${family}ink$s" --checkpoint "$family$s/u000250.pt"
  }
}
foreach ($s in 1,2,3) {
  & $py -I -B -u word_eval.py --name "v2weave${s}e" --checkpoint "v2weave$s/u000250.pt"
  & $py -I -B -u pardon.py --name "v2weave${s}p" --checkpoint "v2weave$s/u000250.pt"
  & $py -I -B -u colour_life.py --name "v2weavelifeb$s" --checkpoint "v2weave$s/u000250.pt" --save
  & $py -I -B -u colour_life.py --name "v2weavelifebre$s" --resume "v2weavelifeb$s/interrupted.pt"
}
```

## Practice observations

The two-layout CPU fixture `1200299` has four assignments per request. The control completed no line and the polarity fit completed one. The visual reader read “vasazo” as “vasa2o” on both requests to drag that name. It read “hupomi” twice. On the first history it pressed at tick 36, released at 75, covered the whole line with 103 marked pixels and zero stray. On the opposite history it pressed at 49 and released at 88, within 0.19 px of the reversed endpoint. Coverage was only 13%, with 86% stray. In both, sight was within a fraction of a pixel of the endpoint during the long central motion. This is evidence that endpoint accuracy by itself can hide poor drawing. Real device testing and figure-level outcomes are still open.
