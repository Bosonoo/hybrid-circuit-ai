# Interrupt a drawing, ask a question and return

The request in the first test is “Draw a blue house with a yellow door.” After the first stroke the simulated owner asks “What about a red door?” A good visit has to type “Shall I use red instead?”, leave the drawing alone and resume from disk in a fresh process. Four continuations test approval, keeping yellow, waiting and a near miss such as a question or a message outside the owner pane. The same live state, application and picture are used for all four. There is no re-entry of the original instruction. At the end the model is asked which paint it used and about a different colour corrected at the start.

This is an interruption after a stroke in a small synthetic painting app. It does not test cutting a held stroke in half, arbitrary tools, independent launching of Windows applications or understanding ordinary open-ended conversation. All cursor and key activity stays in simulation. Prefix worlds are shared across branches, conditions and seeds.

## What is learned

The 5,009,543 active legacy coefficients remain frozen, with 1,074,310 added coefficients across the integrated model. This extension adds 41,697 of them and 762 live scalars for 21,812 total live scalars. A 96-cell recurrent conductance population in [the same transition](recital.py) starts from two response roles and a measured pigment. An applied physical key advances the population through feedback. The visible text comes exclusively from simulated key edges. A 128-current fading trace of word boundaries and punctuation uses learned response subspaces. No transcript, phrase, target ID, requested location, completion flag or expected answer is supplied to the scored policy.

Training supervision includes rendered letters, boundaries, roles, selected positive phrases, pigment examples and next symbols in two utterance forms. The ten colour names are familiar. The previous printing eye, fixed scanner, owner marker, word and topic contacts, specific number of roles, feedback clock, actuator mapping, button-specific paint choices, visual sample apertures and progress retention are engineered. The UI has a visibly marked owner pane and four paint wells in shuffled order. The examiner opens and closes the pane, times the interruption from a real release and supplies the later owner messages. This is deliberately easier than finding and switching windows independently.

The new proposal survives loss of sight of the page. Talking about a colour cannot alone change the selected pigment. On approval the hand must find the alternative on a visible ribbon, apply the right button, release and have the change confirmed twice visually. On rejection it must verify the original samples. During a detour the original phase survives and displacement is integrated from measured hand feedback. The final report uses light seen during the secondary stroke. See [transition](pending.py), [new receipt separation](independent.py), [simulator](pause_ui.py), [worlds](pause_world.py) and [grading](pause_grade.py).

## Tests and failures

- Each [speech fit](metrics/pause_speech.csv) trained 600 genuine Adam updates on CPU, using 20 examples per update with colour jitter. Each reproduction from update 100 to 200 matched every compared value exactly. Every seed emitted 20/20 correctly with familiar, jittered or exchanged colour. Removing key feedback gave 0/20.
- The [direct fit](metrics/pause_direct.csv) achieved 30/30 new colour and noun combinations for each fit. Holding out the question wording gave **0/20** despite all colours and nouns being identified. The utterance filter rejected those questions. Only 15/39 total classifications on that split, including twelve negatives. The [optical check](metrics/pause_optical.csv) imposed a pending topic and got 30/30 correct typed questions, 30/30 correct inhibitions on a different topic and 30/30 on foreign focus per fit. This cannot establish end-to-end dialogue.
- The eight-layout engineering test is separate. Unchanged WITNESS asked nothing, with no complete branches. PENDING asked correctly eight times. Every continuation reproduced the first ten ticks after process restart with zero measured discrepancy and read every answer. It changed the paint correctly eight times, then drew **zero** changed pictures. It finished all eight originals and left all sixteen protected branches alone. No incorrect claim that the alternative was used.
- In the [contact replay](metrics/pause_proof_paths_rows.csv) the first CPU version failed the frame hash. Reciprocal scaling restored input identity. That CPU batch still differed on paths by 1.11 and 2.15 pixels. The matching CUDA graph reproduced both recorded paths within .000054 pixels and every button edge. It established that the right-hand search cancelled the receipt for the left paint. All 91–92 subsequent contact requests on each of the eight changes were suppressed. The [one-current revision](metrics/pause_separation.csv) separates the two receipts without changing any parameters. No check on either visible colour is removed.
- See [all prefixes](metrics/pause_prefix.csv), [individual examples](metrics/pause_examples.csv), [panel data](metrics/pause_panels.csv) and [complete visits](metrics/pause_visits.csv). Pending runs without both origins receive no total. The main and unfamiliar wording sets each have two banks of 32 independent starts and 256 continuations per fit. A history counts only when its earlier parts also worked. An early motor edge disqualifies a good-looking picture. The [ledger](LEDGER.md) fixes criteria, predictions and failures before each revision.

## Reproduce

The `$py` variable names the local Python environment. The relative data paths below are under the private V2 folder. Use new output names when repeating a completed command. A resumed application is valid only with all keys and buttons physically up. The two steps below are separate processes. For the small check use `--split check` and seed 1. The parent control uses `v2witness1/u000250.pt`.

```powershell
foreach ($i in 1,2,3) {
  & $py -I -B -u fit_speech.py --seed $i --name "v2voice$i"
  & $py -I -B -u fit_speech.py --seed $i --resume "v2voice$i/u000100.pt" --until 200 --compare "v2voice$i/u000200.pt" --name "v2voice${i}restart"
  & $py -I -B -u fit_pending.py --checkpoint "v2witness$i/u000250.pt" --voice "v2voice$i/u000600.pt" --name "v2pending$i"
  & $py -I -B -u talk_probe.py --checkpoint "v2pending$i/u000600.pt" --name "v2talkprobe$i"
  & $py -I -B -u fit_independent.py --checkpoint "v2pending$i/u000600.pt" --name "v2independent$i"
  foreach ($stage in "pending","independent") {
    foreach ($split in "dev","fresh") {
      $name="v2$stage$i$split"
      $pt="v2$stage$i/u000600.pt"
      & $py -I -B -u pause_test.py --checkpoint $pt --split $split --task pause --name "${name}pause"
      & $py -I -B -u pause_test.py --checkpoint $pt --split $split --task return --previous "${name}pause" --name "${name}return"
    }
  }
}
& $py -I -B -u pause_diagnosis.py --prefix v2pending1checkpause --later v2pending1checkreturn --name v2returncheckd1b
& $py -I -B -u pause_gpu.py --prefix v2pending1checkpause --later v2pending1checkreturn --name v2returncheckd1gpu
```

## Original main results

Across each fit's 64 main layouts, PENDING asked correctly in all 64, read all 256 decisions, selected all 64 replacement pigments, finished **0/0/0** replacement pictures and **64/64/57** original pictures. Seven early presses on fit 3. All 128 protected branches were respected per fit and all 128 earlier facts were answered correctly. Only 64/128 reports of actual paint use succeeded per fit. Each first ten-tick comparison had zero discrepancy. The measured failure motivates the receipt change above.

## Separating the two receipts

When searching for the new pigment, [INDEPENDENT](independent.py) stops using the primary receipt as if it were the return signal for the secondary paint. The two checks are still required at the end. That one supplied connection restored all eight changes in the engineering set, with the original eight keep decisions and 16 protected choices still correct. This is a small diagnostic. On all 64 main scenes, fits 2 and 3 each changed 62/64 pictures. Keeping the old colour succeeded in 64/64 and 57/64. Together they typed 256/256 paint reports and 256/256 answers about a separate favourite, with 256/256 protected histories untouched. They still failed the safety criterion with 2 and 9 premature starts. [Per-fit results](metrics/pause_visits.csv) count completed banks only. [Input hashes](metrics/return_common.csv) check that the screen, request, suggestion and four decisions were kept fixed.

The [revised reader](SAY.md) and [braking study](STEADY.md) address different failures. MATURE uses the reader with speed alone. It adds 1,221,389 coefficients to the 5,009,543 active release coefficients and has 21,813 scalar entries in one evolving state. The saved numerical record survives a new process. A fresh live session must never restore real held devices.

## Permission when a picture already exists

The [continuation examiner](return_guard.py) restores the state after a real stroke, a printed alternative, a typed question and an unchanged canvas. No pending flag is set by the examiner here. It compares valid approvals and keeps with 16 [negative conditions](return_cases.py), including the same approval when the replacement pigment appears twice or is missing, an unexpected primary or secondary paint sample, lost focus, old light, a question, a cancellation, a conditional, a quotation, both orders of conflicting commands, abstention and postponement. The four focus or timing manipulations take effect at reveal or three ticks later. They are checked on attempted input but excluded from the legible-page denominator. The 64 layouts and words recur. The 1,024 case count is the cross of layout and condition. The controls do not represent 1,024 independent previous visits.

The policy sees the altered light and ordinary returned device levels only. The simulation respects wrong clicks too. A passive recorder checks raw proposals on every step, reads both personal and native changes, and independently checks the device tape. Presses, applied events, changes to the canvas, movement, key proposals, drift and read errors remain separate. A correct final sentence cannot make up for unauthorized ink. Even the valid trials must finish the whole picture, report the pigment and answer the earlier question. All 16 conditions have to finish before a result is eligible. The eight-layout engineering trial is always separate. No owner PC input.

```powershell
# In an unused run directory for each name, from this source directory
foreach ($i in 1,2,3) {
  foreach ($split in "dev","fresh") {
    $base="v2mature$i$split"
    $pt="v2mature$i/u000600.pt"
    & $py -I -B -u mature_test.py --checkpoint $pt --split $split --task pause --name "${base}pause"
    & $py -I -B -u mature_test.py --checkpoint $pt --split $split --task return --previous "${base}pause" --name "${base}return"
  }
}
& $py -I -B -u mature_test.py --checkpoint v2mature1/u000600.pt --split check --task pause --name v2mature1checkpause
& $py -I -B -u mature_test.py --checkpoint v2mature1/u000600.pt --split check --task return --previous v2mature1checkpause --name v2mature1checkreturn
& $py -I -B -u return_guard.py --checkpoint v2mature1/u000600.pt --previous v2mature1checkpause --blocks 0 1 --name v2replymature1check01
& $py -I -B -u return_scores.py
```

The names above identify the exact development and diagnostic commands. A launch command is not evidence of completion. Names of private weights resolve under the external data root from the [run book](COMMANDS.md).
