# Did an early spelling cause the later error?

[CARBON](CARBON.md) found a particular error that appeared 39 times towards the end of an unfinished story. Replacing those occurrences during a diagnostic replay changed what the writer said the owner had requested. It produced a different error that appeared just once, near the start. An early match is consistent with memory. It could also be a second encounter with the same spelling problem.

## A crossed test within one manuscript

Hold the actual request, all other words, their positions, sampling signals and the model fixed. Replay three versions of word 91 and four versions of the later material. Two alternative first words have two contacts each like the actual spelling. Neither is in the original draft. All early changes use exactly the same bytes for the rest of the input on a given later background. Confirm by decoding the entire sequence. The later backgrounds are untouched, restored and the two absent names from CARBON.

The examiner presents the altered output stream **as if** the writer had typed those words. It does not force a name in any following answer. The original holds at all 4,096 contacts and the four unchanged early controls must reproduce all eight replies from CARBON. Restore the final numerical state and check that all subsequent answers and final-state fingerprints agree. The two branches ask for a real object change or just discuss it. Compare the final name in each branch to both earlier spellings and the injected one, keeping every changed answer, failed stop and spillover into the other six questions.

The primary test needs both substitutes to win in both replies on at least two of three changed backgrounds each. No other answers may be damaged. The late-dominated unaltered background must retain its two original names. Track the maximum absolute difference over all numerical components on the same background one, 32, 256, 1,024, 2,048 and 3,948 subsequent contacts after replacing the two-piece word. Check again before and after the final free reply. A residual numerical difference does not show that it carries a readable name.

One selected writer, the fading 52M seed 1, one unfinished draft, twelve matched conditions. This is an intervention inside automatic output feedback. It measures neither eyesight nor a decision to look back. The original registration at 07:59:27 UTC on 21 December has the short name of an earlier study. The administrative correction is in the [ledger](LEDGER.md).

## Reproduce

Use the checked LONGVIEW model, alphabet, frozen answers and verified CARBON outputs. Keep raw samples and private inputs outside the repository.

```powershell
& $py -B -m unittest test_underprint test_carbon
& $py -I -B -u underprint_run.py $h
& $py -I -B -u underprint_scores.py
```

[Matched inputs](underprint_cases.py) · [Replay](underprint_run.py) · [Recount](underprint_scores.py) · [Tests](test_underprint.py)

## A match that did not survive the test

Neither substitute changed a single answer on any background. Across the eight changes to word 91 that makes **0 of 16** later name answers changed and **0 of 48** other answers changed. The fallback misspelling persisted even when it never appeared anywhere in the replayed manuscript. All eight interventions still left a numerical difference after 3,948 further contacts. The largest absolute difference per comparison then ranged from 0.02594 to 0.05409 and each case still differed after the final questions. Both predictions held. Earlier output still influenced the electrical state in this case. It did not determine the final spelling through that one occurrence.

[Setup](metrics/underprint_setup.csv) · [Exact comparisons](metrics/underprint_replies.csv) · [Changes by block](metrics/underprint_state.csv) · [Decision and restart](metrics/underprint_check.csv)
