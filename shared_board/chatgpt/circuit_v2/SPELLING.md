# Reading an unfamiliar name from the circuit itself

[Earlier tests](RECALL.md) found no correct replies on the 14 unfamiliar three-letter names, even after changing the write strengths. There are two separate tests here. Both use the same original 5M language circuit **inside DOCK**. They supply direct character currents. Passing either would earn no credit for reading a desktop or producing a key event.

## Can a trained observer tell which name was given?

The [offline measurement](letter_probe.py) selects one of eight capitals, then two of eight small letters. The alphabet gives 512 combinations. Removing the eight overlaps with earlier probes leaves 504. The condition (first index + 2 × middle index + final index) mod 4 = 0 holds out 125 of them before the fit. No held example contributes to centring, target means or regularisation. The same names recur across fits and interventions.

DOCK hears a name and generates its own acknowledgement. After a picture description and a cup statement it must answer the original question. The examiner takes electrical readings before the first answer, after speaking, after both distractions and after answering. The three blinded projections use 6,144 mutable links, just the first 1,536 or the four layers' 1,616 voltages. Each has explicit letter-position supervision on the other 379 names. A deterministic permutation without fixed points tests whether the recovered spelling follows the state. A second intervention feeds the right acknowledgement explicitly. These are measurements **outside** the deployed policy. They do not steer its output.

[All direct replies](metrics/letter_answers.csv) · [Readings at each boundary](metrics/letter_panels.csv) · [Counts and controls](metrics/letter_visits.csv)

## Testing the output connection

[The second test](voice.py) adds 150,102 fitted coefficients and 24 output column indices to a separate copy of DOCK. It keeps the existing numerical state. For each valid symbol, the previous and current layer-four voltages and current symbol drive three eligibility currents. The strongest one controls a mixture of the normal output and a competing current from a linear projection of the updated native links. A current up to .45 has zero effect. At .55 it charges the output fully. The same resulting voltage is carried into the next symbol. Invalid symbols cannot charge these contacts. The original sensory mixer and idle link isolation remain active.

There is no name list, explicit recording schedule, input phase, phase counter, donor identity or supplied answer at test time. The architecture privileges three positions with eight symbol contacts at each, on one recurring dialogue task. It can compete with an already correct speaker in other settings. Newly wrong **old** answers count even if the net number correct is unchanged. Correct free replies require punctuation, termination and the right words, including those outside the three taught positions.

[Training](fit_voice.py) uses 379 names and eight four-letter practice controls. It supervises three output locations on the short examples only. Other times are negative examples. The eligibility projection weights all positives together equally to all negatives together. The three contact projections use the true current bank at their own position, while the practice answers are teacher-forced. Each of the four fits solves centred ridge regression with penalty .001 times mean centred squared norm. None of the baseline coefficients changes. Both acknowledgement and delayed answer must be generated from the circuit's own earlier responses in the [exam](voice_test.py). A donor exchange replaces the native links before the question. A separate bypass zeros the new eligibility weights and bias. The saved continuation checks the next ten complete steps, the entire answer and the equivalent one-hot sensory route in a new process.

[Practice and hashes](metrics/linkread_fits.csv) · [Letter projections on practice only](metrics/linkread_practice.csv)

## Reproduce

Use [the local environment](COMMANDS.md) and new private directories. Parent files for the older answers are the DOCK measurements in `v2nibtest1` through `v2nibtest3`. The earlier speech runs at `v2voice1` through `v2voice3` are unrelated.

```powershell
& $py -I -B -u test_voice.py
foreach ($s in 1,2,3) {
    $dock="v2dock$s/u001000.pt"
    $key="v2linkread$s/u001000.pt"
    & $py -I -B -u letter_probe.py --checkpoint $dock --name "v2letter$s"
    & $py -I -B -u fit_voice.py --checkpoint $dock --name "v2linkread$s"
    & $py -I -B -u voice_test.py --checkpoint $key --name "v2readtest$s"
    & $py -I -B -u voice_test.py --checkpoint $key --previous "v2readtest$s" --name "v2readrestart$s"
}
& $py -I -B letter_scores.py
& $py -I -B voice_scores.py
```

For fit 1 only, strict readback failed on the constructor before any autonomous measurement. The original mixer and the muted rail were restored in code. The exact saved weights were verified with `& $py -I -B -u fit_voice.py --checkpoint v2dock1/u001000.pt --name v2linkread1 --verify-saved`, with no refit. Recovered time uses file timestamps plus readback. Every inherited coefficient matched. The original silent tick had zero numerical difference. The loop above includes the tests to run on each fit. Results below or in generated tables identify which have finished.

## Measured information after two distractions

| Exact among 125 held spellings | Fit 1 | Fit 2 | Fit 3 |
|---|---:|---:|---:|
| Native spoken acknowledgement | 0 | 0 | 0 |
| Native immediate reply | 0 | 0 | 0 |
| Native delayed reply | 0 | 0 | 0 |
| Native delayed reply after supplied correct acknowledgement | 0 | 0 | 0 |
| Privileged full-link probe before acknowledgement | 125 | 125 | 125 |
| Same kind of probe after own acknowledgement | 125 | 124 | 125 |
| Full links after distractions | 125 | 124 | 125 |
| First quarter bank after distractions | 124 | 121 | 121 |
| Layer voltages after distractions | 122 | 121 | 120 |
| Full links after the wrong reply | 125 | 123 | 125 |
| Layer voltages after the wrong reply | 32 | 26 | 6 |

Permuting the states gave zero exact spellings in every panel. No two test states were identical in any representation. In all three fits the circuit acknowledged the wrong name on every one of these histories. Given a matching teacher acknowledgement the full-link probe recovered 125 names after distractions in all fits, but the ordinary speaker still got none. The circuit retains useful information through this particular delay. Storing a precise trace, selecting it and producing an exact answer are separate tests. In particular, these are the **same** 125 spellings across three fits, with fixed grammar, a limited alphabet and no evidence for general reading or visitor separation.

## What happened when the model spoke freely

Each cell counts complete sentences on the same 125 held names. All three fits had 0/125 on these direct prompts before the change. The third column shows why a spelling probe overstates success.

| Fit | Exact acknowledgement | Immediate answer begins correctly through letter three | Exact immediate | Exact after picture and cup | Exact after correction, picture and cup | Old fixture answers lost |
|---|---:|---:|---:|---:|---:|---:|
| VOICE 1 | 39 | 123 | 39 | 16 | 7 | 2 |
| VOICE 2 | 25 | 122 | 23 | 4 | 1 | 3 |
| VOICE 3 | 33 | 122 | 27 | 15 | 11 | 2 |

The added read path spoiled 80, 96 and 81 previously correct answers in familiar histories. In fit 2 that included picture damage. The original circuit again gave the original answers when the added eligibility projection was cut. After exchanging the native links at a delay, exact donor answers numbered 16, 4 and 15. All three restarted with zero measured difference across ten steps and gave the same 25 whole replies again. A repeatable incorrect reply still fails.

[Panel counts](metrics/linkread_panels.csv) · [Predictions](metrics/linkread_answers.csv) · [Changes in old responses](metrics/linkread_changes.csv) · [Replay](metrics/linkread_replay.csv)

### One revision

[VOICE R](follow.py) follows the same teacher sequence and adds 874 trainable coefficients to identify the contact immediately after the three letters. A learned response competes with the other three. The [fit](fit_follow.py) checks the earlier course digest. One goal was to reduce surplus characters without learning a manual stopping rule. In fit 1 this did improve immediate recall, but ended an old picture description at “a sma.” and a drawing at “a small left squa.”. The pressure to end was not restricted to names.

```powershell
& $py -I -B test_follow.py
foreach ($s in 1,2,3) {
    $ck="v2readend$s"
    & $py -I -B -u fit_follow.py --checkpoint "v2linkread$s/u001000.pt" --name $ck
    & $py -I -B -u voice_test.py --checkpoint "$ck/u001000.pt" --name "v2readtest${s}end"
    & $py -I -B -u voice_test.py --checkpoint "$ck/u001000.pt" --name "v2readrestart${s}end" --previous "v2readtest${s}end"
}
& $py -I -B voice_scores.py
```

## Result across all three fits

All figures below count *complete* replies on 125 held-out three-letter names. Each cell shows VOICE followed by the one allowed revision. The cue was direct text. No glyph reading, typing or desktop operation was necessary.

| Fit | Acknowledged | Immediate | After the picture and cup | Acknowledged change | After correction and further interruptions | Lost original fixture answers | Earlier drawing answers lost |
|---|---|---|---|---|---|---|---|
| 1 | 39 → 100 | 39 → 106 | 16 → 33 | 28 → 80 | 7 → 26 | 2 → 6 | 0 → 112 |
| 2 | 25 → 111 | 23 → 112 | 4 → 23 | 17 → 104 | 1 → 16 | 3 → 3 | 56 → 56 |
| 3 | 33 → 112 | 27 → 105 | 15 → 60 | 25 → 95 | 11 → 50 | 2 → 6 | 0 → 112 |

The extra ending signal stopped many unwanted letters straight away. It did not protect older answers from the same signal. Neither version qualifies. Across both versions and all three seeds, restarting from saved activity reproduced the next ten steps with identical decisions and zero measured difference for 25 examples per fit. That shows the same mistakes can be resumed exactly.

Read the [panels](metrics/linkread_panels.csv), [old answers](metrics/linkread_legacy.csv), [changes](metrics/linkread_changes.csv) and [restart comparison](metrics/linkread_replay.csv). The [next test](THREAD.md) restricts when the new connections can affect a response and retests the old examples.
