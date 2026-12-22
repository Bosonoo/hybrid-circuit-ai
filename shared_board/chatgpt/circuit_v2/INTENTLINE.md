# Does the original request steer the opening?

[THROUGHLINE](THROUGHLINE.md) · [Registration](LEDGER.md) · [Frozen requests and criteria](intentline_cases.py) · [Intervention and replay](intentline_run.py) · [Test](test_intentline.py) · [Recount](intentline_scores.py)

The early 52M writer missed the job or the object in the first hundred words of 42 of 72 archived single-request starts. Changing the prompt and allowing an extra turn improved that result. To separate the effect of the circuit's own request memory from wording, hold the entire interaction fixed and change just that one internal signal.

## Where the intervention happens

Use the exact early [SCRIPTORIUM](SCRIPTORIUM.md) fits. There are three large circuits with 52,464,160 parameters, three smaller circuits with 5,214,208 and three GRUs with 5,195,776. The GRU comparison is close to the small circuit in size. Scale and training history differ on the large comparison. Each carries a [128-value request trace](longview_cell.py) alongside the usual language currents and the writer's own evolving memory.

Fork after the owner's stop and before the assistant begins. For the return level try the original 1, zero and 1.5. A separate exchange keeps level 1 and substitutes only those 128 values from the fourth next request, wrapping within 12. Within the story panels that preserves the owner frame and changes both nouns. In brief exchanges it changes the kind of question as well. Keep the rest of the recurrent state, owner words, weights, mask, temperature 0.8 and two draws per request the same. In particular, turning off the return leaves the ordinary processing of the owner's message in place. There is no spelling list or answer substitution at generation. All four are frozen interventions. Exchanging memory is a diagnostic only.

Two original panels have exact replay checks. The initial output, state fingerprint and every sampled piece of each ordinary prefix must agree with the archived run. Another panel pairs the held jobs with different objects under four additional prompt frames. A last panel asks for brief responses including corrections and imagined changes. Each panel contains 12 distinct prompts and two draws, giving 24 responses per fit and condition. Both draws from one prompt are related. A full fit produces 768 responses plus a new-process repeat. This is generated language. No editor, file read, action or desktop is involved.

## Read the score

The first 160 pieces or earlier end are counted. Score the job and object as exact lowercased words in the first 100 words of that prefix, with the same possessive rule as MIDSTREAM. The prefix can end partway through a word or sentence. A submitted answer to a short request must match the entire expected string after trimming and emit end. Other counts include complete first sentence, plausible opening name, premature stop before 20 words, repeated four-word group, total distinct four-word groups, masked proposals, correct pairs on both draws, gains and losses against the unmodified model, and job and object from the exchanged assignment. A written noun alone cannot establish good storytelling.

For each held story panel separately require four losses at zero return or four additional donor pairs after exchange as evidence of sensitivity. The higher level must reach 18/24 and add four on each held panel, lose at most one on each of the familiar and short comparisons, and add at most two early stops and two repeated openings per story panel. A seed that misses any criterion fails. The earlier single panel is development evidence. The additional combinations are held out. The registration predicted sensitivity without enough improvement at higher drive.

## Reproduce

Use the verified early language parents, earlier SCRIPTORIUM restarts and original environment specified in their reports. Repeat the commands for `barebriefbase`, `bareequalres` and seeds 2 and 3. Smoke is only required for the first fit. Each attempt gets a new directory. If interrupted, inspect `stopped.json` and increment the last argument for that stage. An all run validates and reuses complete panels. A repeat recomputes them and checks the private text, state and score evidence before writing its receipt.

```powershell
& $py -I -B test_intentline.py $h
foreach ($phase in 'smoke','all','repeat') {
    & $py -I -B -u intentline_run.py $h onceballadlarge 1 $phase 1
    if ($LASTEXITCODE) { throw 'intentline' }
}
& $py -I -B -u intentline_scores.py
```

The score export checks the original setup, code, seeds, request and result digests and regrades the drafts. Use `intentline_attempts` for stops, `intentline_detail` for per-case outcomes, `intentline_totals` for paired comparisons and `intentline_decision` for the frozen thresholds. A pending attempt is an incomplete observation. Only rows marked replayed have a full new-process check. No private output or parameters published. Local only.
