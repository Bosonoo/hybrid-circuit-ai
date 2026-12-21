# AUTHORSHIP • whose words are allowed to change the extra trace?

The ordinary [PORTAGE](PORTAGE.md) parent can remember that a character put a violin into a case on some held questions. Can the same model remember a choice it invented, use it after an interruption and update the consequences after a switch? The [GIFTBOX](GIFTBOX.md) test separately measures consulting a simulated page. This test covers the part it can do from its own activity.

[Register](LEDGER.md) · [Wiring](authorship_cell.py) · [Lessons](authorship_cases.py) · [Data check](authorship_data.py) · [Training](authorship_fit.py) · [Screen-free trial](authorship_run.py) · [Examiner](authorship_grade.py) · [Retention](authorship_play.py) · [Tables](authorship_scores.py)

## What changes

One 128-value trace retains a weighted history of its word contacts. The model always keeps its original request path. The extra trace can write on either the writer's words or the owner's words. Both use the existing turn edges. A projected delay of 128 values and a role level complete the 257 additional state values. There is no special role for an opening, colour, name, instruction, acknowledgement, question or destination. For each element with present projection $x$ and one-tick delayed projection $d$, use

$$m=x+\sigma(\ell)(d-x),\qquad(v,u)=Wm+b,$$
$$r=\mathbf{1}_{\text{permitted word}}\sigma(u),\qquad s'=(1-r)s+r\tanh(v).$$

A history boundary clears the trace. Silent computation and a change of speaker do not by themselves clear it. During reading and writing the returned current is $P[(1+\tanh(Ax+c))\odot s']$. Initial $P=0$. Add that current at the same inlet as the original request trace. At each answer the writer's previous piece has already been emitted before it can contribute. The examiner changes only $s$ just after the opening. It holds the delayed projection, role and inherited state fixed. The same transition processes the interruption and everything that follows. The owner-only trace must match across identical requests with opposite replies, so exchanging it is a sham.

Only the old request path and the new trace are fitted. The smaller circuit and residual GRU each gain 115,200 parameters. The larger circuit gains 213,504. Stored weights and the mutable state are separate. Save changed weights, optimiser, live tensors and random states alongside the immutable base's verified hashes. The learning rate schedule and stream position follow the saved step. Verify the whole model after reconstruction. Recheck the original output and old state at zero current before fitting. The new return must receive a gradient on the first update and the new input projection on the next one. Compare the entire optimiser and recurrent run across the restart, including all 40,960 token choices in ten updates.

## What the results would mean

The new curriculum pairs two histories with identical incoming sentences. Only the author's initial reply differs. Vary which case went to which location and whether the suggested transfer really happened. Supervise both choices in practice. Training uses explicit turn contacts, teacher replies and the existing next-piece language weights. The stored first-difference index only measures a margin. Its loss weight is zero in both arms. Four of the 16 streams revisit PORTAGE, two revisit AUTOGRAPH, two carry earlier practice and eight teach consequences. No transcript retrieval, file, extra network, present case label or constrained choice list at evaluation. This is still a synthetic token task. It cannot certify desktop input, perception, open-ended conversation or unaided story quality.

Each seed has twelve test requests with two free opening draws apiece. Record invalid and repeated openings. Each opening gets four matched continuations. The two wordings of three questions each fork from the same state. There are 576 direct answers, plus the erased and exchanged examiner copies. One repeated output spelling is insufficient. Require successful opposing draws where the prompt cannot determine the correct answer. Report the 24-start, 12-pair, 96-world and 576-question denominators separately.

* `free` is primary. Keep the GIFTBOX thresholds of at least 20 valid starts, 8 opposite pairs, 16 complete starts, 6 complete opposite pairs and at least 80% per question wording including both acknowledgements.
* `given` has examiner-supplied openings. `syntax` keeps the same supplied starts but uses practiced forms of the pause, movement, route and questions. They can only diagnose a failure. The held colour pair and joint destinations were excluded from these new lessons. Both individual colours and places occur in practice. Earlier training used these pairs on another task.
* The separate path test requires 10 percentage points more raw correct free answers, 10 points more original-colour answers with acknowledgements and no raw location decrease. With the openings supplied it requires 10 points lost under erasure and 144 of 576 answers correct before exchange and correct for the donor afterwards. No more than two points lost per earlier panel for promotion. Preserve all seeds, log losses as well as repairs. Inferences fuse up to eight consecutive known input pieces and stop each generated answer independently. The actor cannot see the answer checker. Reload all openings and check all 1,728 direct and counterfactual answers on restart.

## Reproduce locally

Use [the private root](README.md) and verified ordinary PORTAGE parents. Each fit and evaluation runs in its own process. The steps below give one example. Substitute all three seeds, `owner` and `writer`, and `onceballadlarge`, `barebriefbase` and `bareequalres`. Each data build or training phase requires a fresh destination. `--verify` is read-only.

```powershell
& $py -I -B test_authorship.py
& $py -I -B test_authorship_run.py
& $py -I -B authorship_data.py $h 1 2 3
& $py -I -B authorship_data.py $h 1 2 3 --verify
& $py -I -B authorship_fit.py $h barebriefbase 1 writer pre
& $py -I -B authorship_fit.py $h barebriefbase 1 writer fit
foreach ($phase in 'free','free_restart','given','given_restart','syntax','syntax_restart') {
    & $py -I -B authorship_run.py $h barebriefbase 1 writer $phase
    if ($LASTEXITCODE) { throw 'Trial stopped' }
}
foreach ($phase in 'events','check','openings','retention','restart') {
    & $py -I -B authorship_play.py $h barebriefbase 1 writer $phase
    if ($LASTEXITCODE) { throw 'Retention test stopped' }
}
& $py -I -B authorship_scores.py
```
