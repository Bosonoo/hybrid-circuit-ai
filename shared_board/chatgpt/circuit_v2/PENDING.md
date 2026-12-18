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
