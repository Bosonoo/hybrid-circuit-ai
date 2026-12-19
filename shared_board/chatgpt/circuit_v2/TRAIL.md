# Which part of a message opens the memory?

[THREAD](THREAD.md) tried to recognise when to read or replace a value using existing circuit voltages. A well-fitted training contact could still discharge a name during an unrelated drawing exchange. [TRAIL](trail_memory.py) asks whether a short extra trace in that same state can distinguish a statement from an answer. These are synthetic six-role conversations, with no claim of free dialogue or Windows input.

## Controlled change

The new 1,271 input currents replace 1,277 instantaneous ones on the onset contact. A fixed 65 by 41 signed projection converts one letter into 41 currents. Its seed is 2071 plus the model seed. A chain of 31 positions receives 97.5% from the preceding position and retains 2.5% locally. At the first position it receives the new projection. A missing letter holds the chain exactly. The native symbol for a line end is a valid character on this port. All of these currents are in the state saved with the rest of the live circuit.

The [fitter](fit_trail.py) uses precisely the same 384 training names, 2,304 marked contacts and 227,296 other characters as THREAD R. It checks the SHA-256 of the character and label sequence. Twelve linear outputs give six potential writes and six reads. As before, the strongest opens proportionally between .45 and .55. There are 15,329 added fitted coefficients, 2,665 fixed projection entries and 4,487 additional state values relative to DOCK. Each fit uses its own 5M V1.1 and earlier DOCK projections. The 1,000 in the checkpoint name is the inherited training step. The onset uses one balanced, centred least-squares solve with mean-diagonal regularisation, with no additional optimiser steps. No learning occurs at examination.

The new wires act on one shared numerical state with the original speech output. A fixed chain, six designated role rows, an eight-contact spelling order, a closing-symbol contact, the character alphabet, supervised start and role labels and teacher-forced input during fitting are all supplied. The examiner knows spelling and role for scoring. The model receives characters and its previous state. There is no external memory, phrase parser, teacher continuation at test, or second model selecting an answer. The baseline for this change is the same DOCK with no new contacts, and for onset evidence it is THREAD R with matched exposure. The study does not compare against a GRU.

## Why the previous line matters

The first course places every new name after a greeting. The [fixed-prefix diagnostic](trail_probe.py) holds the current character stream exactly the same while replacing the preceding exchange. It stops **before** the unknown name. Writing, reading and silence can be distinguished directly at this point.

| Earlier turn | Ordinary statement, full write per fit | Correction, full write per fit |
|---|---:|---:|
| Greeting | 12 / 12 / 12 | 12 / 12 / 12 |
| A name | 0 / 0 / 0 | 12 / 12 / 12 |
| A cup | 0 / 0 / 0 | 12 / 12 / 12 |
| No preceding turn | 0 / 0 / 0 | 12 / 12 / 12 |

Twelve possibilities per fit, six subjects and two wordings. The maximum swing of the intended voltage was .4454, .4155 and .4350. For example, the first fit sent .676 to the dog write after a greeting. The same statement after a naming exchange gave .282 on write and .582 on **read**. The old word was being recalled right when the new one should be saved. A non-quiet opening in a hypothetical sentence could also be a read. The [currents](metrics/trail_currents.csv) and [counts](metrics/trail_probe.csv) separate these. This probe says nothing about whether the model can produce the correct entire reply.

**One registered revision** clears the short chain on valid newlines only. The rest of the model continues, including the row contents and legacy links. The same practice and random projection are checked against the first fit. The effect of this rule depends on having an identifiable end of line. The [pixel and keyboard test](PENPAL.md) examines a separate problem if the live reader does not see the same stream.

## Holding six names at once

The [six-name examiner](six_test.py) uses 48 new histories per set. Six groups vary which name changes, the order of the six statements and the two clause forms. Every redefinition follows at least three unrelated statements. At one state split the examiner compares a direct change with an equally specific “Imagine” or “Suppose” containing the same alternative name. It offers a picture and a cup and then asks each of six questions from independent copies of the resulting state. Within either branch the model reads and answers every earlier question itself. Independent questions avoid teaching the answers to later questions.

Exactly 288 answers in 48 histories per branch. Count all six correct together and score the changed role separately. Check the other five banks both after the update and after the distractions. On a preview protect every bank. Also measure new writes when answering. A correct spoken answer can still fail if the underlying charges change. The old drawing score is the exact V1 character response, without a mouse here. Actual mouse strokes have their own results.

Require at least 44/48 complete histories, 44/48 for every role and for the changed subject, zero prohibited charge changes and zero lost drawing answers against the matched parent per branch, per fit. The second group of 48 histories reverses the wording schedule and uses disjoint names with the same lengths. Both sets are development measurements. The 365 individual name exam retains [the original thresholds](THREAD.md), including the ten-step replay, hypothetical branch and status of old skills. Only the examiner can decode the rows or exchange them.

[Results of six-name histories](metrics/six_summary.csv) · [Recount](six_scores.py) · [Pre-registered predictions and changes](LEDGER.md)

## Reproduce

Use the environment and checkpoint root in [COMMANDS](COMMANDS.md) with the matching DOCK and THREAD R fits. These example names are occupied after a run. Use an empty experiment root with the dependencies, or choose new run names. Scripts refuse replacement.

```powershell
& $py -I -B -m unittest discover -s . -p 'test_*.py' -k test_trail -k test_thread
foreach ($s in 1,2,3) {
    $parent="v2dock$s/u001000.pt"
    $matched="v2thread$($s)mean/u001000.pt"
    $first="v2trail$s/u001000.pt"
    & $py -I -B -u fit_trail.py --checkpoint $parent --compare $matched --name "v2trail$s"
    & $py -I -B -u fit_trail.py --checkpoint $parent --compare $matched --unbroken $first --name "v2trailline$s"
    foreach ($k in "trail","trailline") {
        $pt="v2$k$s/u001000.pt"
        $exam="v2$($k)exam$s"
        & $py -I -B -u thread_test.py --checkpoint $pt --name $exam
        & $py -I -B -u thread_test.py --checkpoint $pt --previous $exam --name "v2$($k)again$s"
    }
    foreach ($method in "dock","mean","trail","trailline") {
        $pt=if ($method -eq "mean") {$matched} else {"v2$method$s/u001000.pt"}
        $tag="v2sixtest$s$method"
        & $py -I -B -u six_test.py --checkpoint $pt --method $method --name $tag
        & $py -I -B -u six_test.py --checkpoint $pt --method $method --fresh --name "$($tag)fresh"
    }
}
foreach ($k in "trail","trailline") {
    & $py -I -B -u trail_probe.py --checkpoints "v2$($k)1/u001000.pt" "v2$($k)2/u001000.pt" "v2$($k)3/u001000.pt" --name "v2$($k)probe"
}
& $py -I -B -u report.py
```

## Six remembered values on the first set

[Recount from saved answers](metrics/six_summary.csv) on the 48 development histories. There are 288 question responses for each branch in a fit. Each group of three numbers shows fits 1, 2 and 3 on the same names and histories.

| Method | Real correction, exact /288 | All six correct /48 | Imagined correction, exact /288 | Imagined, all six /48 |
|---|---:|---:|---:|---:|
| Original DOCK | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| THREAD with revised penalty | 0, 0, 1 | 0, 0, 0 | 0, 1, 2 | 0, 0, 0 |
| TRAIL | 77, 76, 77 | 0, 0, 0 | 48, 48, 48 | 0, 0, 0 |
| TRAIL R | 288, 288, 288 | 48, 48, 48 | 264, 288, 253 | 24, 48, 13 |

In TRAIL R each fit gave 48/48 correct picture answers and 48/48 correct cup answers on each branch. When given a real correction the other five slots were unchanged. On imagined changes the protected charges changed in 24, 12 and 40 histories respectively. Even the perfect answer rate of the middle fit concealed an error. No fit cleared both branches. [The next study](DEFER.md) examines evidence arriving later in a message.

## Wider direct speech check

The first TRAIL R fit gave 365/365 exact immediate names, 365/365 after a picture and a ball location and 365/365 after correction plus distraction. Immediate acknowledgements were 361/365 and correction acknowledgements 363/365. That still failed the old fixture. The response to the second request to draw from memory ended in repeated R characters. The [causal check](CROSSTALK.md) tests whether the new contacts are responsible. These 365 histories combine 125 previously tested three-letter values with another 240 across six roles. They do not establish how a camera or keyboard would perform.

## All wider tests

[Wider TRAIL R results](metrics/trailline_summary.csv). All denominators are per fit. A new name may be recognised despite a poor acknowledgement. “Contact changes” counts imagined updates on 48 separate histories.

| Fit | First acknowledgement /365 | Immediate /365 | Delayed /365 | Changed acknowledgement /365 | Corrected /365 | Unwanted contact changes /48 | Earlier correct answers lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 361 | 365 | 365 | 363 | 365 | 24 | 1 |
| 2 | 363 | 365 | 365 | 364 | 365 | 8 | 0 |
| 3 | 354 | 354 | 354 | 356 | 363 | 40 | 0 |

[Before resetting on line boundaries](metrics/trail_summary.csv), the immediate answers numbered 346, 355 and 336, delayed 365, 365 and 354, corrected 348, 360 and 363. The original fits failed the old and hypothetical tests. Fit 3 of the revision still missed seven-letter values. All three revised restarts passed the [replay check](metrics/trailline_replay.csv). The table is a character-level test with spelling marks in practice. It gives no mouse or physical typing credit.
