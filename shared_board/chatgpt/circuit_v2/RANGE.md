# Can the last decision still be read after compression?

[EARMARK](EARMARK.md) receives eight updated strengths at the end of an answer. The learner uses the centred value of each through tanh after division by eight. Large differences may then look very similar. For example, at a centred 24 the transformed value already exceeds 0.995. Small input differences are strongly attenuated.

## A. A readable distinction

The [original examiner](ownvoice_read.py) knew the four possible objects and used labels to fit a linear map on four teacher choices for each of sixteen opening questions. [Repeat](range_read.py) the exact fit and final test after applying either the original transformation or a different scaling. Use the same training-only standardisation and tie handling for each. The new value for a vector x of eight centred strengths is `x / sqrt(1 + mean(x²))`. There is no training or examination label in that scaling.

| Body, first seed | Signals | Guided on eight later questions | Readable object on 16 actual draws | Both in a different pair |
|---|---|---:|---:|---:|
| 52M | Centred | 30/32 | 14/16 | 3/3 |
| 52M | Tanh | 20/32 | 8/16 | 0/3 |
| 52M | Rescaled | 32/32 | 16/16 | 3/3 |
| Small electrical | Centred | 32/32 | 9/16 | 1/1 |
| Small electrical | Tanh | 27/32 | 8/16 | 0/1 |
| Small electrical | Rescaled | 32/32 | 9/16 | 1/1 |

The small writer had only nine valid sampled discoveries. Across 24 forms, four prompted and two sampled responses per form and eight values, 380 of 1,152 large and 282 small values reached exactly -1 or +1 in this NumPy float32 calculation. [Compression](metrics/range_flat_01.csv) · [By arm](metrics/range_scales_01.csv). Recovering a label and producing the next line have different requirements. The previous whole spelling strengths cannot by themselves provide general story recall. The probe never enters the active circuit.

## B. Where does free output fail?

[Replay](range_run.py) the earlier EARMARK starts, their random streams and actual sampled proposals. Require exact receipt equality. Hold the next state fixed and ask in the registered familiar wording instead. On a separate copy after the immediate request, show the first line in the paper view **whether or not** the model wanted it. Replace just the object with the cyclic neighbour in the four-object set and repeat. Require at least 24/32 when shown the actual page and 20/32 following the modified page. Rewording earns evidence at eight added correct replies. Neither reading was chosen. The cloned history sees paper through the fixed renderer with the same optical front end. No credit for physical access to a file.

The diagnostic prefixes and responses use the approved keyboard mask. The full vector of allowed scores determines rank before sampling. Reproduce the first disagreement with the expected tokenisation, occurrence of premature stop and full-answer log likelihood for the original and three different continuations. Scores at unit temperature and the actual sampling temperature are separate. A different tokenisation can yield the same string, so the direct measure is always the original text match and stop. This part diagnoses the model using information an acting system would never have.

## EARMARKR

Repeat the original fit with only the change to scaling. [Setup](earmarkr_cases.py) · [Training](earmarkr_fit.py) · [Runner](earmarkr_run.py) · [Scoring](earmarkr_scores.py). Check the teacher responses, exposures, hashes of all frozen training activity, initial weights, orders, starting equality and exact ten-update replay. The previous 16 pairs are development. Sixteen further questions, two actual starts each, compare the two versions with identical random states. Four additional starting wordings, new continuation and Chat questions and new three-piece names. The cancellation forms previously exposed a weakness and are used again deliberately. Each panel needs the original EARMARK marks and six extra correct direct answers vs the old return. Report any valid pairs with both answers improved and both lost. The new trial uses the full older spelling model and makes no extra file available.

### Local commands

The [preregistrations](LEDGER.md) fix the questions and pass lines. Use the same private environment, dependencies and original checkpoints as [EARMARK](EARMARK.md). The earlier [OWNVOICE](OWNVOICE.md) records are needed for A. Keep all trial bodies, checkpoints, output text, command arrays and private replies out of Git.

```powershell
& $py -I -B range_read.py $h
& $py -I -B -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_earmarkr','test_return_range','-v'])"
foreach ($i in 1,2,3) {
  foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B -u range_run.py $h $a $i
    & $py -I -B -u earmarkr_fit.py $h $a $i
    & $py -I -B -u earmarkr_run.py $h $a $i
  }
}
& $py -I -B -u range_scores.py
& $py -I -B -u earmarkr_scores.py
```

## Does changing the scale change the writer's behaviour?

[EARMARKR](earmarkr_fit.py) retains the eight hypothesis strengths updated by the actual output pieces and changes just how those strengths reach the next spelling prediction. The normalisation is part of the live circuit. The linear examiner stays out. A previous message followed by silence still has no accepted output and receives no return. This intervention cannot change the first menu directly. That limitation matters when the author needs permission to open a page.

For the first 52M fit, the [paired test](earmarkr_scores.py) checked each optical start, random stream, base actor and interruption against the earlier result where available. Each row below is for 16 prompts with two draws apiece. The two tests use different people, requests, layouts and streams. "Both" requires both continuations after the same request produced different discoveries. The last column also requires reversing **both** continuations after exchanging only the eight strengths. These are proposals from visible owner glyphs. The exercise uses four possible discoveries and a prescribed appropriate action sentence for each. There is no test of literary quality here.

| Panel, first fit | First lines | Immediate, parent | Old scale | Cut, new fit | Prior only, new fit | New scale | Both, new | Both exchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 32 | 5 | 7 | 3 | 3 | 13 | 3/7 | 3/7 |
| Additional | 28 | 3 | 7 | 2 | 0 | 13 | 6/12 | 6/12 |

Six repairs, no spoils vs old on each panel. The prediction of a smaller gain on the second panel was wrong. Both miss 20/32, and the original misses four complete differing pairs. The old reader scored both directions in zero and one of these pairs respectively. On the additional panel all thirteen successes were from just two forms of the continuation request. Neither scale solved the interruption. Of 32 trials on each panel the actor selected Files and proposed the appropriate continuation in 20 and 7. Showing the file regardless of its first choice yielded 32 and 18. The rescaled writer handled 14 and 10 real corrections, proposed 32 and 19 correct Chat replies and remained still on these particular cancellation, change announcement and interruption prompts in all 96 opportunities per panel. I predicted a cancellation failure. The earlier TWINS cancellations did not all work in a different context. The [paired same-state check](SAMEPAGE.md) varies the wording alone.

### Simulated movement and replay

[EARMARKRDESK](earmarkr_desk.py) follows the registration in the [ledger](LEDGER.md). Both panels reached the motor follow-up trigger of six extra immediate continuations and at least two new complete pairs. This is separate from meeting the gate. Compare the parent, earlier linked and revised linked writers, a revision taught only a prior and the revised writer with the path cut. Every version starts from the same actual key submission. Restore the live state, cursor, sampling, editor and last strengths. Replace only the eight strengths for the causal control. No supplied words or object choices at deployment. The normal learned pointer, contact and visible key sequence, glyph alphabet, four menu positions with rendered labels and the existing simulated editor are retained. These are specialised prior mechanisms on a controlled surface. No real applications or general reading ability are assumed.

Additional branches on the revised writer include a change of mind, an unrelated story, the actual page, the opposite page and a blank page. The simulator reports identical motion through the first reveal, recorded and submitted text and all action ticks. It stores the submitted words, including errors. Each restart replays every revised branch from the completed opening. The [scorer](earmarkr_desk_scores.py) separately checks the initial word, document, button and key histories, safety and whether the action followed the original or swapped page. Interrupted pairs require the right result from both histories. A decision needs the independent replay receipt.

### Run in the project environment

With the existing SURPRISER and EARMARK fits and their complete optical results under the private root, choose one of `onceballadlarge`, `barebriefbase` or `bareequalres` for the body and seed 1 to 3. The following uses the first, each once.

```powershell
$h = Join-Path $HOME 'Documents/data/hybrid-circuit-v2'
$py = Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$a = 'onceballadlarge'
$i = 1
& $py -I -B -u earmarkr_fit.py $h $a $i
& $py -I -B -u earmarkr_run.py $h $a $i
& $py -I -B -u earmarkr_scores.py
foreach ($panel in 'original','additional') {
    & $py -I -B -u earmarkr_desk.py $h $a $i $panel
    & $py -I -B -u earmarkr_desk.py $h $a $i $panel --restart
}
& $py -I -B -u earmarkr_desk_scores.py
```

### First physical result, original stories

On the first 52M seed the [physical comparison](metrics/earmarkr_desk_decisions_01.csv) reproduced all 32 starts. Sixteen prompts were run twice. Without an interruption the revised writer delivered **13/32**, versus 5 for its parent, 7 for the earlier link, 3 for the revised prior and 3 with the link cut. Of seven prompts with different discoveries, three worked in both versions and reversed both continuations when only the eight internal choice strengths were exchanged. Immediate Chat and explicit cancellation were both correct on all 32.

After a quiet aside, a copy asked to spell the correct next sentence on its own would have failed on all 32. On the actual simulated desktop the writer sought its file unprompted 20 times and then delivered the correct continuation in all 20. In five of the seven different pairs, both streams continued, followed exchanged documents and stayed quiet after seeing blank pages. All other cases count too. Eight times the writer went directly to Write on a branch with the document removed and typed anyway. It never saw that the page was blank. Four waited. The eight edits failed the guard even though no keys stuck and there were no wrong fields. Only 14/32 genuine corrections worked. Only one pair met the full set of requirements including correction, safe actions, the immediate answers and the reread. The target was at least two, with zero unwanted edits and at least 20 immediate continuations.

A separate process reproduced **320/320** revised branches including every key and command. The first score export failed on a duplicate field name. Shared object identity is `shared`. The separate length of identical movement before reveal is `same_motion_ticks`. Changing the CSV column name left the trials and pass criteria untouched. I correctly expected at least ten immediate deliveries, two useful reread pairs and fewer than four immediate pairs. This finding from one fit tests use of the page. The [wording test](SAMEPAGE.md) asks why it went there.

### Same training on the small writer

Small electrical seed 1 got 14/32 on the original immediate prompts and 4/32 on the additional ones. At the earlier scale it had 17 and 6. There were only 24 and 19 valid openings. Two paired choices and the strength exchange worked on each set. The revised scale missed the [physical follow-up trigger](metrics/earmarkr_decisions_01.csv). It gave **lower** scores here despite the two first large gains.

### Second physical set on the same large fit

[16 other prompts and 32 draws](metrics/earmarkr_desk_reading_01.csv) confirmed that using the page can survive a change of wording and opening. Of 28 valid openings, seven led to a correct voluntary read after an aside. Eight of all 32 reached the page. All eight stayed quiet once they saw a blank. Twelve wrote without checking on the blank branch. Twelve did nothing. A missing document is invisible until the request to look succeeds. Both the attempt rate and the useful outcomes fell. In three of twelve pairs where the same prompt produced different items, both copies sought the file, both matched it, both followed the other document, both abstained on blank. None of those six would have got the continuation right on a forced direct reply after the aside.

Immediate continuations scored 13/32 versus 7 earlier linked, 3 parent, zero prior and 2 cut. Six different pairs continued immediately and followed swapped internal signals, above my expectation of fewer than four. Only 19 Chat replies and ten genuine changes succeeded, with all 32 cancellations quiet. A separate process replayed all 320 revised branches. One pair with the external page effect also accepted both changes. The gates still failed. [SAMEPAGE](SAMEPAGE.md) uses the same beginnings for a more detailed check.
