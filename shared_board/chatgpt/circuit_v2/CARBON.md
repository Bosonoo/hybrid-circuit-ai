# When the writer changes a name by accident

[LONGVIEW](LONGVIEW.md) passes each word piece the circuit emits back through the same electrical model. This happens on every language step. [CODA](CODA.md) and [TWINS](TWINS.md) deal with a different behaviour. There the writer can choose to go to a simulated file and see an earlier line again. A manuscript influencing a later answer through ordinary feedback gives no evidence that the writer went looking for it.

## Why this example

In the fading 52M writer's first seed, an adventurer in [request 4](longview_cases.py) was given a profession, a name and a missing possession. The generated manuscript used the requested spelling once and a different spelling 39 times. The last occurrence of the latter was 15 words before the cutoff. After the manuscript the circuit correctly answered which object had been requested and what the character did for a living. It handled a correction to the object and a discussion about changing it. In both futures, asked who the owner originally wanted, it gave the other spelling.

The manuscript ran to its limit of 4,096 model contacts, 2,473 ordinary words. It did not finish. The failure was deliberately selected after seeing it. No prevalence, aesthetic or three-seed claim follows from this example. The [ledger](LEDGER.md) fixes the experiment before running replacements.

## Replay

* Load the same verified checkpoint, CPU decoder, mask and sampling sheet. Reproduce the request and first 3,061 accepted pieces. Fork all internal voltages and mutable links for this example into twelve copies. Check all 4,096 sampled pieces against the unedited history including the first piece at the fork.
* For the rest of this one answer only, replay the original accepted contacts. At each selected mention replace three pieces with three others. Check that expanding the contact sequence gives exactly the original text except for those names, including the spaces and punctuation. Neither intervention supplies a page, a replacement key nor an answer to a test question. Forced assistant feedback is an examiner intervention. Attribution to unconstrained generation ends at the fork.
* Preserve the prior six questions and replies as an outcome check, generating replies afresh. Score both final answers under the existing exact spelling criterion. The owner changes a possession or only considers it. Neither message changes the requested person. Restore all recurrent tensors after the manuscript and verify all eight replies and final state hashes under each intervention. These are simulated direct text contacts, with no physical device credit.
* A strong result for this case requires both previously absent substitutions to redirect both later name answers to the respective new spelling without changing the other six answers. Compare first and last single mentions and equal-size replacements at the beginning and end of the 39 occurrences. The last two arms contain two distinct names, with 20 occurrences of the first followed by 19 of the second. Grammatical plausibility, character frequency and similarity to the request need not match between alternative spellings. This is one example, one large circuit and two dependent futures. No change to the training recipe follows from it.

[SIDENOTE](SIDENOTE.md) checks 2,880 earlier drafts for the same type of error across more bodies, wordings and seeds.

## Files and keys

[Cases and exact edit rule](carbon_cases.py) · [Replay](carbon_run.py) · [Recount](carbon_scores.py) · [Tests](test_carbon.py)

In the intervention table `r` means the requested spelling, `o` the earlier error, `a` and `b` the two absent substitutes from the fixed list. Column `other_damage` counts any change in the six originally correct answer sequences or their stop conditions. The two untouched copies check ordinary reproduction and reinserting the unaltered spelling. All steering is confined to the diagnostic replay. The ordinary decoder answers freely.

The [descriptive check](metrics/carbon_overlap.csv) uses all available unedited LONGVIEW panels. One row contains 12 questions on one path. The same 12 requests recur across writers and paths. A wrong single word must end correctly. We strip final sentence punctuation and require letters only, ignoring case. For each miss, look up whole words, also counting possessives, in the writer's manuscript and the manuscript from its matched twin with a different requested name. Last distance is the number of words after the final match, zero for the last word. Check whether the error also appears in a request or the first two answers. No guessed entities, approximate substrings or excluded short drafts. These counts can include ordinary words. They cannot establish which source caused the error.

## Reproduce locally

Use the prior LONGVIEW checkpoints, alphabet, private outputs, and environment. Keep the raw replies local. Run the intervention only once per empty result directory.

```powershell
& $py -B -m unittest test_carbon
& $py -I -B -u carbon_run.py $h
& $py -I -B -u carbon_scores.py
```

## What happened on the selected manuscript

The [unchanged history, sham and ten edits](metrics/carbon_replay.csv) all produced two name replies and six other replies. The unaltered writer agreed on all 4,096 pieces, and restoring its snapshot reproduced the answers. All six non-name answers survived every edit. Both name answers stayed unchanged on replacing only the first or the last occurrence, or the earliest 19. Both changed on replacing the *latest* 19. Replacing all 39 with either substitute or with the owner's exact request changed both answers too. None returned the requested name or the suggested substitutes. The predicted adoption of the new spellings and restoration of the requested spelling both failed. The latest 19 mattered more than the first 19, as predicted. One alternating edit produced two different answers.

[Recount by anonymous identity](metrics/carbon_identities.csv) gives one row per reply. Across all 24 replies only two spellings appeared. The original error appeared 39 times from words 1,916 to 2,458 in the unedited manuscript. The other appeared once, at word 91. Every reply classified as `other` was that same spelling. It could share a cause with the earlier error without having been remembered. [UNDERPRINT](UNDERPRINT.md) tests that possibility by intervening separately on that early word.

[Run record](metrics/carbon_check.csv) shows the failed test on the one deliberately selected writer. The model received continuous feedback of the accepted pieces. It did not open the manuscript, sample page pixels or choose whether to look again. These results concern the influence of prior output through normal feedback.
