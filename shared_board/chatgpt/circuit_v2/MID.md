# A question while the button is down

[The earlier visit](PENDING.md) asked about a new door colour in the gap after drawing the walls. Here the simulated owner interrupts a stroke. The challenge is to let go, type the question, wait, recover the physical place after a restart and finish an actual line. No clean stroke or target position is returned to the policy.

## What changes

In the [simulator](mid_ui.py) the next screen arrives after 31, 59, 83 or 109 real ink applications by the hand. The count changes with the layout. A pencil hovering over the paper does not advance it. The cut is scheduled by the examiner. No indication of the timing is supplied to the policy. The cursor, measured velocity, held button, unfinished picture and all numerical state are carried through. The original movement has already had its effect on the canvas.

The owner surface cancels a physical hold on focus loss. Every attempted continuation is independently graded, including the proposal on the very first sample of that pane. The stationary focused typing surface ignores mouse movements. Any movement is a failure. After the printed question and reply, the canvas reappears for the usual 32-tick wait. A new process must restore an **all-up** simulated body. The archived body at interruption is an exam record only. The owner can approve, keep, wait or use a near approval. Each branch has to agree on the first ten continuation steps with a sample taken before process exit. No answer is injected into the screen or sent to another person.

## How the line is checked

The [grader](mid_grade.py) reconstructs the first piece of wall and all later marks from the actual applied samples. There is no line segment joining the interrupted and resumed locations. The first post-interruption press must occur at the interrupted endpoint within 1.5 pixels, with two preceding observations within that tolerance and speed no greater than .30 pixels per tick. Its final position after this first tap must still be within 1.5 pixels. The real start of the wall is scored too. A detour to the toolbar must involve the right button and be separately confirmed. A keep request must make no toolbar selection.

The remainder of the wall and the other four strokes must have five separate matched presses and lifts. The union of actual wall ink is graded against the original reference. Each stroke needs ≥90% coverage and ≤10% stray ink within 3 px, with earlier stability, endpoint, pigment and shape-discrimination rules intact. Original ink is protected except at the taught meeting of door and wall. The old unrelated fact must also be answered. Failed prefixes remain in every denominator. Colour and stopping feedback, the drawing clock, the fixed owner marker and typography, the known type of application, the prescribed stroke vocabulary and all other assumptions in the [two-colour test](TWO.md) still apply. The subject is a house assembled from taught parts. There is no real Windows or human-comparison claim.

## Run

Use [the PowerShell environment](COMMANDS.md). The setup and continuation are separate processes. The eight-scene engineering check uses one fit. The two larger splits use 64 layouts apiece per fit. They share scenes with the after-release controls. Never replace private result directories on a repeat.

```powershell
& $py -I -B -u test_mid.py -v
foreach ($i in 1,2,3) {
  foreach ($split in "check","dev","fresh") {
    if ($split -eq "check" -and $i -ne 1) { continue }
    $pt="v2mature$i/u000600.pt"
    $base="v2midmature$i$split"
    & $py -I -B -u mid_test.py --checkpoint $pt --split $split --task cut --name "${base}cut"
    & $py -I -B -u mid_test.py --checkpoint $pt --split $split --task join --previous "${base}cut" --name "${base}join"
  }
}
& $py -I -B -u mid_scores.py
```

The [reader](mid_scores.py) compares shared board and request hashes and checks the sealed snapshot digest, role assignments, actual split strokes and grading. Only complete banks enter its tables. The unrun portion of the schedule makes no contribution to scores.

## First failure and contact revision

MATURE released immediately and remembered all eight interrupted walls. It read all 32 decisions and left all 16 protected cases untouched. It finished **none of the 16 approved drawings**. After a fresh choice, the left button came down while the hand was still over the toolbar. On keeps, the plan kept advancing even as the hand was waiting to press. Instead of meeting the half-drawn line, the new ink could start 47 pixels away.

[REJOIN](rejoin.py) adds four live quantities. A physical interruption sets a contact, two values integrate the negative of each subsequent applied movement, and one retains the prior distance. Once the same original permission and paint-receipt checks allow the return, that location excites the normal internal visual field. A learned proximity gate can only reduce the proposed pressure. Actual recontact restarts the drawing phase. The hand must still steer, brake and press. A second copy erases just those four quantities at each step.

The hold and resumption structure, phase clock, marker and receipt locations are supplied by design. Two new proximity coefficients are [fitted](fit_rejoin.py) to labelled synthetic arrival examples. A positive pair has both radii below 1.10 px. At least one radius is ≥1.50 px in a negative. No sample in the gap trains the boundary. The numerical check got 4,096/4,096 independent held pairs per seed. This cannot establish a successful drawing. See [visits](metrics/mid_visits.csv), [by interruption time](metrics/mid_phase.csv) and [examples](metrics/mid_examples.csv). Complete pairs compare the same display fingerprints and initial ink with the parent. No changes to the grader.

```powershell
& $py -I -B -u fit_rejoin.py --checkpoint v2mature1/u000600.pt --name v2rejoin1
& $py -I -B -u fit_rejoin.py --checkpoint v2mature1/u000600.pt --name v2erased1 --erased
& $py -I -B -u rejoin_test.py --checkpoint v2rejoin1/u000600.pt --split check --task cut --name v2midrejoin1checkcut
& $py -I -B -u rejoin_test.py --checkpoint v2rejoin1/u000600.pt --split check --task join --previous v2midrejoin1checkcut --name v2midrejoin1checkjoin
& $py -I -B -u rejoin_scores.py
```

Use the same split, fit and earlier saved run for each two-process test. The after-release control uses `--task pause` followed by `--task return`. For a repeat, use fresh output names and supply the matching first-stage name on the second command. The erased twin is built from the verified parent and that seed’s revision coefficients. The checkpoint suffix 600 refers to inherited speech fitting. The proximity fit uses one Newton solve and zero Adam updates.
