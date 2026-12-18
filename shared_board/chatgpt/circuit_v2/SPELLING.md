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
