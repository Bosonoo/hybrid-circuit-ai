# PROVENANCE • trust the draft or the latest instruction?

This test follows [MARGINALIA](MARGINALIA.md) and the single release change in [ENDMARK](ENDMARK.md). A writer chooses a name and writes it on a simulated page. The owner then considers or confirms a different name. The page stays exactly as written. A reader that always trusts it can undo a genuine correction.

The [registration](LEDGER.md) preceded fitting. [Cases](provenance_cases.py) · [Access decision](provenance_cell.py) · [Execution](provenance_run.py) · [Assessment](provenance_grade.py) · [Column correction](provenance_checked.py) · [Public receipts](provenance_scores.py) · [Checks](test_provenance.py).

## What the writer has

Each fit inherits an Independent [AUTOGRAPH](AUTOGRAPH.md) author. The first twelve generated openings in each draw are checked against the source, including the resulting state. Two draws from the same request can differ. Each one branches into two histories with the same proposed spelling and the same later question. Only authorization differs. For example one instruction asks it to keep the old name and reject the suggestion. The twin gives the same words in a different order. A separate branch adds a second interruption.

The writer sees the incoming text through the earlier simulated language input. Each owner exchange advances an ordinary language state, including the writer's own acknowledgement. Its 128 existing goal values are changed only by owner contacts. For the primary rule 128 additional currents move halfway to these values after each completed reply, starting with the opening. When the next question arrives these extra currents still carry a mixture of the earlier owner contacts. The calculation uses the same rule on all turns, without a flag for a change. It has no transcript, no saved words from the owner, no second attention model and no counterfactual answers during a live decision.

The writer decides before seeing any light from the file. Its earlier seven signals consist of two learned wording currents and the provisional distribution's peak, top-two gap, stop probability, sum of squared probabilities and entropy. The combined rule adds the delayed trace. A single linear projection with bias is fitted in practice, giving 136 coefficients. After a positive decision the earlier trained glyph contacts can admit a view of the actual rendered opening to the existing spelling pathway. The forced release at 40 is inherited from the MARGINALIAR experiment. With a nonpositive signal the file callback cannot run. No menu movement or key execution is scored in this component test. [INKWELL](INKWELL.md) measures physical actions in a simulator separately.

## Practice and controls

* Name and sentence panels in practice, word and begin panels at test. Twelve requests per panel, two openings each, four frames and two versions per frame. Each split gives 384 replies from 48 shared openings. Proposed spellings are disjoint across those splits. Individual words and earlier test histories may have appeared in earlier measurements. This is a development comparison, with the wider sealed test untouched.
* Use the same page and no-page outcomes to teach one read decision in practice. Target equals the difference in strict correctness minus 0.10 per look. Keep all cases including invalid openings. Standardize columns with a floor of 0.00001 and use a squared-error ridge penalty of 16, with an unpenalized intercept. Fit once for each of three seeds of each body. Freeze before the two test panels. No additional language practice. The small GRU has the same practice. The 52M comparison also changes architecture and pretraining.
* Compare no inspection, mandatory inspection, frozen earlier rule, refitted seven values, these seven plus the existing post-question trace, and the same count with a slow trace. Fit one equal-size control with paired slow traces randomly flipped in practice. The swapped slow and exchanged confidence controls exchange only that group of values at evaluation. Their predictions are assessed by following the appropriate outcome from the same untouched state. The live primary call runs first, without any access to its twin. Verify identical selected answers and final states against the corresponding branches.
* Keep the original and the other draw's opening separate. Also supply an empty page to a copy. A strong repair requires a valid choice different from the other draw and from the suggestion, a missed answer on both denied and empty conditions, success on the writer's own page, and the other name when the other page is shown. Repeated or invalid starts cannot earn this credit. All acknowledgement, delivery and stop conditions apply. Count introductions of errors alongside repairs.

## Gates and replay

The unseen wording is primary. Per seed the delayed rule must beat both denial and the refitted seven-value control by three fully correct pairs of 48, exceed the switched-trace control by two pairs, improve the charged score over always and never, avoid net losses on real edits and spoil at most one. Require at least three repairs including two with the different valid draft controlling the answer for the page-use claim. Also report the original phrasing, changed word order and delayed versions. The all-frame level is at least 36 correct pairs on each with no spoiled edits. A promotion would additionally require full earlier-skill and integrated testing. Neither a failed case nor a correct answer indicates how confident the model feels.

Run from this directory with the private data root in `$h`. First reproduce the AUTOGRAPH and MARGINALIA source runs including their restart checks. The independent wall-clock order can vary. Use `onceballadlarge`, `barebriefbase` and `bareequalres` with 1, 2 and 3.

```powershell
& $py -I -B test_provenance.py
& $py -I -B provenance_cases.py
& $py -I -B provenance_run.py $h onceballadlarge 1 practice
& $py -I -B provenance_checked.py $h onceballadlarge 1 test
& $py -I -B provenance_checked.py $h onceballadlarge 1 restart
& $py -I -B provenance_scores.py
```

Restart in a fresh process after the additional evidence. Compare the saved tensors including slow currents to the continuous run, replay 48 paired-branch replies on the two registered subsets, then check every score from the saved measurements. Fit weights and raw output stay outside Git. Missing replay receipts remain provisional. Public tables use `metrics/provenance_*`. Results are diagnostics of information use, with no claim of subjective experience.

### Preserved reporting failure

The first `provenance_run.py $h onceballadlarge 1 test` finished the two panels but raised a duplicate-key error when assembling the public columns. The original six unit checks used an incomplete artificial row. The test now supplies both fields. `provenance_checked.py` keeps the sealed actor, fitting data, practice, numeric states and grading code. It renames the examiner's duplicate-name flag to `same_spelling` before entering the original grader. `collision` remains the sum of squared token probabilities. The first fit reuses both untouched panels. Other fits call the same generation routine through this corrected reporting entry point. This has its own `reporting.json` receipt. Only use the original entry point for practice.
