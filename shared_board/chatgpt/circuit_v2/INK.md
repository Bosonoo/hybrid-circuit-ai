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

## V2PEN, reading the stroke direction from layer four

A precise landing after a bowed line is still a failed line. In V2PEN the only change to V2TURN is the learned heading of movement under pressure. The original motion determines speed, stopping, gaze, pressure and release. `pen.py` reads two signed direction currents from the 404 final-layer values through 810 coefficients. They can influence the competing movement voltages only under applied pressure with an active colour switch and a currently confirmed light, fading back to the original heading over the last 6 to 3 px. Normalise the direction and retain the old speed after the existing cap. This blend is hand-designed. The heading estimation is learned. `test_pen.py` checks numerical speed preservation and the inactive path.

`pen_fit.py` rolls the unchanged policy forward, with actual visible marks and no intervention by the tutor. Eight independent layout batches with 64 streams, 330 ticks each. The live state and previous actual cursor and button position continue across each new surface. There are 128 unique layouts per seed in 512 trials, with opposite meanings and interruptions. Group origins are 11150041 plus 1009 times the zero-based group plus the seed. The loss uses the teacher's intended endpoint to compute the direction from the observed state. It includes all held steps with a live surface and distance greater than 3 px. No correct-outcome filter. The privileged arrays, live activity and personal weights remain in a private hashed archive. At evaluation no direction, corner, endpoint, role, class or reference trajectory is provided. The model uses only its own electrical activity. It must draw its own path.

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u pen_fit.py --name "v2pen$s" --checkpoint "v2turn$s/u000250.pt"
}
& $py -I -B -u test_pen.py -v
& $py -I -B -u ink_test.py --checkpoint v2pen1/u000250.pt --name v2pendrawing --device cpu --fixture
foreach ($s in 1,2,3) {
  & $py -I -B -u ink_test.py --checkpoint "v2pen$s/u000250.pt" --name "v2penink$s"
}
```

If an interrupted fit has a complete private practice file with its SHA sidecar, adding `--reuse v2pen1/practice.pt` to a new seed-1 fit skips collection after checking parent, source, configuration and data hashes. Keep the exact same parent and use an unused name. All 250 updates still run. See [fit measurements](metrics/pen.csv). A trajectory score must come from [the ink table](metrics/ink.csv).

Seed 1 gave 6,828 training directions in 168,960 ticks. Mean training angle from step 1 to 250 improved from 66.70 to 6.58 degrees. On the small practice comparison the reverse stroke went from 13% to 99.5% coverage. The forward stroke fell from 100% to 69.8%. Both ended inside a third of a pixel. There was no net gain in complete practice strokes and both missed readings are retained.

## Comparing the sight signal and the final layer

The V2BEARING control uses `p.optical[:,8:10]` instead of 404 final-layer values for the heading fit. These two values are the signed, normalised displacement to a locally sensed optical peak. They are hand-built spatial features of the frame and cursor, with no supplied correct target. The calibration uses the identical held state samples, optimizer, training targets and gate. An intervention sets the 2 × 2 calibration to identity and both biases to zero. That intervention supplies the heading rule, keeping the original learned speed, braking, perception, pressure and choice. A good result there establishes the utility of the sensed position, with no credit to the cascade for learning the heading. All three variants use the same stationary two-mark test. The identity intervention is never a deployment default.

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u bearing.py --name "v2bearing$s" --checkpoint "v2pen$s/u000250.pt"
}
& $py -I -B -u ink_test.py --name v2bearingdrawing --checkpoint v2bearing1/u000250.pt --device cpu --fixture
& $py -I -B -u fixed_ink.py --name v2fixeddrawing --checkpoint v2bearing1/u000250.pt --device cpu --fixture
foreach ($s in 1,2,3) {
  & $py -I -B -u ink_test.py --name "v2bearingink$s" --checkpoint "v2bearing$s/u000250.pt"
  & $py -I -B -u fixed_ink.py --name "v2fixedink$s" --checkpoint "v2bearing$s/u000250.pt"
}
```
