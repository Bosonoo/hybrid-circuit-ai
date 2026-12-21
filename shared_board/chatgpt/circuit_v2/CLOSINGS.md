# The last pages and the questions afterwards

[Direct text study](LONGVIEW.md) · [Register](LEDGER.md) · [Two-way counts](metrics/closings.csv) · [Public recount](closings.py) · [Tests](test_closings.py)

An early stop can look like a forgotten name. Conversely a character can appear throughout the story while the writer later fails to identify them. Keep both directions separate. The long writer had no interface for opening its text again. Each question here asks about the request. Voluntary checking on paper has [its own record](REREAD.md).

## What counts

* Twelve drafts per condition. The six pairs differ only in their main character's name. Count words under the original alphabet. Word 901 is the first opportunity for a late reference. A story can reach that point and still miss the 1,200-word length requirement. Keep failures to stop.
* Use the same whole-word, case-insensitive, possessive-aware name and item flags as LONGVIEW. **Late** requires both after 900. The words can be far apart. Their presence does not imply that they are part of a plot or were used correctly.
* Ask about the item and job once. Branch the post-question state. On one side change the item. On the other merely discuss changing it. Both branches ask for acknowledgment, the current item and the lead's name. **Person recall** requires the name twice. **Object recall** requires the original answer and the right new or unchanged object on the two branches. They can come from internal memory, the question or a guess. The active writer receives no previous manuscript.
* Count recall after a short draft separately from recall after a longer draft with no late mention. Record the opposite mismatch too. **Use and recall** requires both late mentions plus all five relevant answers. **All answers** adds the job and both acknowledgments. The strict descriptive intersection also requires the original story test and the separate LONGVIEW name check. Use earlier grades and reuse screens for promotion. This review makes no new selection.
* The sham state copy and the hypothetical edit are different things. A sham duplicates state before the 97th piece. A hypothetical is a later user message in every arm. Swaps and erasures are diagnostic and use the same prompts. No same-size GRU comparison for 52M. Seed and fit results reuse prompts.

## The nine original writers

In seed order, each denominator is twelve. A dash in a later table means an incomplete comparison.

| Writer | Passed 900 words | Person late | Item late | Person recall | Object recall | Both late and both recalled |
|---|---|---|---|---|---|---|
| 52M | 1 / 0 / 2 | 1 / 0 / 2 | 1 / 0 / 0 | 2 / 4 / 4 | 7 / 12 / 6 | 0 / 0 / 0 |
| Small | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 2 / 6 | 0 / 0 / 0 |
| GRU | 3 / 1 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

All three original large drafts that got beyond word 900 mentioned the lead after that point. Only one also mentioned the requested item. That draft failed the two subsequent name answers taken together. In contrast eight of the ten successes on name recall occurred after shorter drafts. This is a small set of repeated development requests. It cannot distinguish choosing to finish early from losing the thread.

## Reproduce

Use `python -I -B closings.py` in this directory. It needs only the standard library and public CSVs. It checks the indices, the original aggregate counts, the pair counts, intervention eligibility, saved copy agreement and every derived total. Rebuild after changing the source snapshot with `--build`. Run `python -I -B test_closings.py` for the boundary and consistency checks. The underlying [source rows](metrics/longview_named_01.csv) and [group totals](metrics/longview_names.csv) come from the original grader. A public recount cannot establish the contents of a private draft from its hash.
