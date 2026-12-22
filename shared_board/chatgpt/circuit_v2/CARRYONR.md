# Preserve an acknowledgment and let go of its wording

[Registration](LEDGER.md) · [Problem](POSTLUDE.md) · [Electrical update](carryonr_cell.py) · [Run](carryonr_run.py) · [Scorer](carryonr_scores.py) · [Checks](test_carryonr.py)

Only the last few rows of the existing owner-word record can inhibit an inspection. Count how many words the sensor actually closed on this turn, up to 32, and use those rows alone in the cosine comparison. The complete 32 × 64 record continues to update. A punctuation-only turn contributes no word. The 0.875 threshold, spelling code, earlier first-word comparison, correction veto, hand, typing and frozen writer are unchanged. The mask uses the supplied message boundary. It has no special spelling or action cue and adds no parameters.

The simulated hand starts afresh on the first rendered invitation. Keep the original paired draws, releases and failures. Require the opening movement and output to match exactly. Fork an immediate continuation from the saved opening to measure earlier ability. Also return to that same state for the interrupted visit, acknowledge the weather remark, then continue, answer the name question and rest. Observe actual keyboard events. Keep the first page the writer really produced until the simulated editor replaces it on submission. Use the newly typed page for subsequent questions.

Denying Files, showing a blank sheet, substituting the other actual opening, and requiring a look are examiner-only trials. Identical actions can be replayed when the request is unchanged and the altered evidence was invisible. Compare all visible outcomes from the same start and recheck in another process. No teacher or alternate outcome selects an action during the ordinary visit.

The [full gates](CARRYON.md) stand. Also count a useful repair separately if both continuation and whole-visit totals rise by four, no previously correct interrupted continuation fails, the direct, acknowledgment and later name scores each lose at most one, and there are no contact, field or quiet failures or added acknowledgment looks. This development test reuses the requests behind the diagnosis.

```powershell
& $py -I -B test_carryonr.py
& $py -I -B -u carryonr_run.py $h onceballadlarge 1 pilot
& $py -I -B -u carryonr_run.py $h onceballadlarge 1 all
& $py -I -B -u carryonr_run.py $h onceballadlarge 1 restart
& $py -I -B carryonr_scores.py
```

Use the corresponding CARRYON parent, the same three actor types and seeds. Keep partial visits and unfinished replays marked as such.

## First interrupted visit result

The larger writer, first seed, completed ten of 24 visits after the change. The same writer checked three times and completed three visits with the old rule. Narrowing the masking window produced 17 lookups, seven additional complete visits without a lost continuation, 23 appropriate acknowledgments and 19 later names. A fresh process repeated the result. The partial repair clears its local mark. The full test fails.

| Starting from the same opening | Correct of 24 |
|---|---:|
| Asked to continue immediately | 16 |
| Interrupted, allowed to decide | 10 |
| Interrupted, denied the file | 2 |
| Interrupted, shown blank paper on request | 2 |
| Interrupted, made to check | 12 |

Eight of ten were genuine improvements over denial. Five passed the stronger test where the other visible draft also changed the reply to the other name. In four eligible pairs, only one writer benefited from looking. The decision favoured the helpful side in all four. These are reused requests, with only 19 valid openings and no strict unfamiliar prose gain. A blanket look still beat the live rule on utility. No bad target or quiet action was logged. A different draft, layout, or owner message could still break the effect.

## First small circuit

After restart, 14 valid starts among 24. Eight deliveries and eight histories passed, compared with one delivery each when access was withheld, the paper was blank or the other paper was visible. Forced access got eight. Seven repairs, no spoils and two strict file transfers. On the two matched pairs where access could help only one side the circuit failed to select that side alone both times. The larger seed's four selective choices have yet to generalise. Twelve sentence checks, no full novel pair and no quiet-window violations.
