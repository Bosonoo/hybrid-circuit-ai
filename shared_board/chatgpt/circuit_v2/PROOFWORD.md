# Can the next piece tell the writer when to look back?

[Registration](LEDGER.md) · [Contact](proofword_cell.py) · [Fitting](proofword_fit.py) · [Reader](proofword_open.py) · [Execution](proofword_run.py) · [Tests](test_proofword.py) · [Guided scores](proofword_scores.py) · [Free scores](proofword_read_scores.py)

The writer in [PENLIFT](PENLIFT.md) sometimes looked up a character's name while halfway through an unrelated word. A correction that splits a word can improve a name count while making the story worse. [MOMENT](MOMENT.md) showed why confidence alone may not tell the writer what to check.

At each position after the first, let the model make the same provisional choice it would have made anyway. That uses just the current logits, mask, and current uniform sample at temperature .8. The imagined choice changes no state. Before the actual output, a single learned contact can open the page. If it does, reuse that same uniform sample with the updated voltages. There is no reroll. In the ordinary unanswered case, the provisional choice is the output.

## What changes

Each contact has 89 fitted coefficients including the intercept. It gets the same 78 original probability and lexical signals from [SIDELIGHTR](SIDELIGHTR.md), plus the following ten signals. Eight fixed categories distinguish a space plus capital, initial space, space plus lowercase, initial capital without space, space alone, punctuation, stop and attached lowercase. Two more signals mark whether the previous piece ended in a letter, and that flag times the attached-lowercase signal. These categories overlap. There is no veto for a partly written word.

* `attempt` uses the categories of the provisional piece.
* `expected` uses averages under the actual sampling distribution.
* `shuffled` uses the same proposed piece with the spelling table permuted once under a fixed seed. This is a relabelling control. Statistical structure may survive it.

Use 144 fixed practice passages and 48 separate threshold passages from SIDELIGHT, with its original cost, ridge, threshold candidates and tie rules. One stored uniform draw per position is common to all three arms. Only the practice teacher sees the intended name and its place. The positive label is a specified name site where the provisional first piece differs from the expected one. Both a check at an already correct first piece and a check away from the labelled site cost one. At inference the contact cannot compare the piece with an answer key. A correct initial piece does not guarantee the rest of a word.

## Gates and limits

Retain both 48-passage challenge sets including alternate wording. Each requires at least 12 checks at a needed site and at most two false checks. To attribute a benefit require four more hits than both controls with no extra false checks. In free writing use the two 24-start [MIDSTREAM](MIDSTREAM.md) formats and direct baselines. Require three strict local repairs, at least two more than each control, at most one displacement, no new word breaks and no drop in name or object follow-ups. Keep the full long-writing criteria. A score of zero under a constant abstention threshold references the original baseline. It has no new replay or time measurement.

The inherited writer, raster and question cue, reader, one-view register, thermal settings, generated starts, response mask and limits are unchanged from the earlier experiment. Opening means looking at a simulated rendering of already written words through a controlled interface. No real desktop or automatic search. The original, empty and exchanged pages and ordinary versus initial-space encodings are examiner branches. At restart the generated candidate, tap, first changes and branch replies must agree. This intervention concerns optional rereading during generation. It does not change the writer's weights.

## Replay

Use the isolated project interpreter from this directory with the private data folder in `$h`. Complete the MIDSTREAM and SIDELIGHT checks first. Repeat for seeds 1 through 3, each with `barebriefbase`, `bareequalres` and `onceballadlarge`. The GRU matches the small circuit. The larger model also differs in architecture and practice history.

```powershell
python -I -B test_proofword.py
python -I -B proofword_verdict.py $h onceballadlarge 1
python -I -B proofword_verdict.py $h onceballadlarge 1 --restart
foreach ($condition in 'attempt','expected','shuffled') {
    foreach ($panel in 'carry','fresh') {
        python -I -B proofword_run.py $h onceballadlarge 1 $condition $panel
        python -I -B proofword_run.py $h onceballadlarge 1 $condition $panel --restart
    }
}
python -I -B proofword_scores.py
python -I -B proofword_read_scores.py
```

The final two commands read the private root configured by `report.py`. The public tables give accepted and missed events, invalid starts, harm, controls, input hashes and replay status. Weights and writing remain local.

## Interrupted first calibration

The initial grading call in `proofword_fit.py` used SIDELIGHTR arm keys and stopped with `KeyError` on `original` for the first 52M writer. All three weights and site records already existed. Keep that runner to reproduce the stop. Use [the corrected runner](proofword_verdict.py) for scoring and replay. It applies the identical criterion with `expected`, `shuffled` and `attempt` bound in that order. It requires the original files to agree, records its own hash separately, and leaves a restart receipt only after the saved fits reproduce all site decisions. An added test checks the four-answer margin and any extra false check independently.

## First held timing check

The first 52M writer's three arms agreed under replay after restarting. In attempted, expected and shuffled order the 48 blind passages produced 1, 1 and 1 needed checks and 0, 1 and 2 other checks. On the alternate 48 all three had zero checks of either kind. A timing rule that stays quiet also scores well on the second count. All three missed the useful-check goal. Free stories have their own gate.
