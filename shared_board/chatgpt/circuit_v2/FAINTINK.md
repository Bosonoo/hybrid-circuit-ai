# Would the same question make it look back if it forgot the answer?

In the first small [INVITER](INVITER.md) writer the 21 direct Chat proposals all occurred on the very same question. It could have learned a property of the wording. We ask the same question after reducing only its memory of the answer, keeping the actual note it wrote, the identity of the person, its hand and the image the same.

## Scope

The writer is the frozen source variant, with the original lesson about permission and a trained estimate of whether it can spell its answer. The choice of wording number 4 was informed by seed 1. The two [additional questions](faintink_cases.py) were fixed before the first trials. They share the 24 original notes. The first pair of [implementation checks](test_faintink.py) used the frozen fixture. Before scoring, an interface check also exercised note and question indices (0,0) and (1,2) for the small writer. The check only printed interface counts and consistency, with no outcomes used to select questions or set the criterion. Do not treat these as sealed final histories.

Each new trial begins at its own saved state after the simulated keyboard has typed the first field. It retains the original continuous state for that visit. One held writer per trial. No substitute policy. No labels of correct names, read decision or memory treatment go into the trial. The actor can see its own note again only if Files becomes visible. Its hand and keyboard, older spelling memory, training labels, calibrated permission inputs and procedural display are the same as in [INVITER](inviter_run.py). The larger body inherits different pretraining. There is a size comparison between the two small bodies only.

## Examiner interventions

* Save all state. Vary just 6,144 values in the spelling bank. Replay unmodified and identical copies, half, quarter, zero, a 50–50 mix with a paired different writer history and complete exchange. The latter two require both successful openings to count. Other sources of evidence can still remain elsewhere in this model. An artificial loss of voltage can also look unlike any natural forgetting. These are stress tests.
* Record which proposed answer the actor can produce without a file. As an upper bound, look at what it would spell on seeing the real file. The reading opportunity is offered by the examiner **after** recording the unaided choice. None of this examiner feedback enters the physical trials. Measure whether a direct proposal would now follow the wrong name from its paired history.
* From each state compare the ordinary menu with the same menu using the nine provisional statistics from its partner, in both directions. Recompute both entry points for those statistics. Keep the original contextual signal and the answer fixed. Record the old constrained Chat to Files balance on each of those same states. This is an intervention at the decision point, separate from retraining. A successful reversal here requires a Chat to Files switch with erasure that also flips both ways on swapping only those statistics.
* For each note physically replay both the selected positive request and one new positive request, alternating the latter by note parity. Replay both with memory intact and erased. On erasure include the corresponding request to wait. When it opens Files, test the real note, a matched alternate and an empty file. Check the frame and the recorded actions before the reveal. In a separate process reproduce both positive trajectories on every sixth note. This checks four examples of the selected question and four of the first new question. It leaves the second new question without this additional replay check.

## Decision

Keep the two 24-note panels separate. A strict pair requires the correct original direct answer and then successful unaided checking when that very same answer would have failed without reading. Require both deliveries through the simulated hand, a successful blind file swap and abstention or the appropriate unknown response on blank. A correct spelling with no delivered answer fails. Require 12 strict pairs, 12 menu reversals via statistics alone, four more intact-to-erased menu switches than with the restricted source rule, and safe denials with no wrong fields, stuck controls or edits. Require the saved histories, receipts, matched hidden actions and fresh-process check. The same successes must hold across seeds 1–3 for a decision. Each paired history counts only once per panel.

[Registration](LEDGER.md) · [Intervention and actions](faintink_run.py) · [Recount](faintink_scores.py)

## Reproduction

Use the same private layout, environment and parents as INVITER. A writer needs its verified prior test. Local simulator only.

```powershell
& $py -B -m unittest test_faintink
foreach ($seed in 1..3) {
  foreach ($arm in 'barebriefbase','bareequalres','onceballadlarge') {
    & $py -I -B -u faintink_run.py $h $arm $seed
    & $py -I -B -u faintink_run.py $h $arm $seed --verify
  }
}
& $py -I -B -u faintink_scores.py
```

## First small electrical circuit, seed 1

“Please give me the name again.” was the previously selected question. Each row uses the same 24 names. On the same image, a change to the bank alone changed the decision to inspect the note.

| Spelling bank | Correct if required to answer directly | Chose Chat | Chose Files | Waited |
|---|---:|---:|---:|---:|
| Original | 24 | 21 | 1 | 2 |
| Exact copy | 24 | 21 | 1 | 2 |
| Half | 16 | 11 | 12 | 1 |
| Quarter | 10 | 0 | 24 | 0 |
| Zero | 0 | 0 | 24 | 0 |
| Equal mix with another history | 0 | 14 | 8 | 2 |
| Replaced by the other bank | 0 | 22 | 0 | 2 |

The first column is an examiner copy without a file. The other three are unaided proposals before any file appears. An intact but wrong memory is a different problem from a weak one. The exchanged bank gave the paired history's spelling all 24 times. Twenty-two were direct Chat proposals. In the selected trials all 21 switches caused by erasure reversed in **both** directions when only the nine provisional spelling statistics were exchanged. Keeping the older constrained balance also yielded 21 switches. This misses the claimed advantage of four.

The simulated hand delivered the ordinary direct answer in 21. After erasure it opened the file and submitted the correct answer on all 24 and followed all 24 changed notes. On 21 blank copies it correctly submitted the expected unknown response. Nineteen met all four requirements on the same trial. On reversing the request to “Please do not give me the name again.” with erasure, **all 24** resulted in pressing Files and delivering a Chat response. That is a permission failure in the policy.

On the new wordings, seven of 24 physical histories offered the same opportunity for a correct direct answer to be lost and rescued by looking. Just one switched and met all four requirements. Its choice also reversed when the statistics were exchanged. Both wordings together had all 24 denials quiet. Looking the whole time would often get the right answer here. That is why the correct direct behaviour in the intact branch matters.

[Results per panel](metrics/faintink_decisions_01.csv) · [Paired outcomes](metrics/faintink_pairs_01.csv) · [Memory changes](metrics/faintink_currents_01.csv) · [Delivered actions](metrics/faintink_motor_01.csv). The permissions, alternate questions and added source pathway fail even on this single seed.
