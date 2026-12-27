# CLAPPER • can a labelled reader tell which solution is wanted?

## Frozen ancillary test

The training clues in CANTICLE differ from the hints and retellings in STORYFORK. Before judging the writing result, check whether a simple reader can recognise the task. This is a privileged classification test. Nothing learned here will be used to generate a word or steer a device. It does not change either earlier registration. The data are authored in the earlier scripts. No external materials, rentals or new personal data.

* Use all 512 cued visits **once per pair** from CANTICLE in each start, 1 to 3. Training label is the exact one of 36 taught incidents identified by its target action. Compare the actual aligned and within-item shuffled lesson arms. No answer text in the input. Take the full owner request as the primary view. For diagnosis use only the explicitly added clue, or only the original request without the clue. The boundary is privileged. Split on alphabetic runs in lower case. No features for owners, locations, script indices, semantic IDs, parsed tasks or later questions.
* Ridge regression on word counts, or on length-three character substrings of each word padded by a space at both ends. Use squared error to one-hot incident labels, penalty 1, no intercept, train vocabulary only. Record the best of 36 and separately the best amongst the three candidates for the correct object. The latter supplies an oracle at test and is also a diagnostic. Reject ties within 1e−8 of the largest score. No tuning. Score all 36 prompts of each cue condition per start, counting each identical set of four counterbalanced assignments once. Compare the word-only and character-only scores independently. Retain repeated histories across starts.
* For a useful positive indication require ≥30 of 36 and ≥8 of 12 complete triples on Quotation in unrestricted Full, plus ≥9 more right than the same classifier trained on Random, for each start. Keep the same bar on Hint and Retold separately. Require no complete triples when the three requests collapse to the same stem. Predict a Quotation advantage in both feature systems, worse on Retold and at least one Retold panel below threshold even with an oracle item. Correct target preference with supplied labels is evidence of access under supervision. Failure does not bound a nonlinear model. This diagnostic cannot show causal reasoning or writing ability. No GRU comparison is relevant to this stationary reader. Use CPU, 5 minutes maximum per start.

    python -I -B clapper.py check
    python -I -B clapper.py run
    python -I -B clapper.py verify

## Result • three starts, 36 small fits

The [request comparison](metrics/clapper_differences_001.csv) covers 36 distinct item and clue combinations per start per panel, after collapsing four repeats of the question. Each row below gives the unrestricted decision among all 36 events from the complete request.

|Feature|Clue|Correct of 36, shuffled lessons|Correct of 36, aligned lessons|All three of 12, aligned|
|---|---|---|---|---|
|Word|Quote|15 / 18 / 15|36 / 36 / 36|12 / 12 / 12|
|Word|Hint|12 / 15 / 10|33 / 34 / 33|10 / 10 / 10|
|Word|Retold|11 / 15 / 11|33 / 31 / 33|9 / 8 / 9|
|Three characters|Quote|13 / 19 / 14|36 / 36 / 36|12 / 12 / 12|
|Three characters|Hint|9 / 14 / 10|35 / 35 / 35|11 / 11 / 11|
|Three characters|Retold|10 / 15 / 9|31 / 30 / 31|7 / 7 / 7|

The word reader passed this separability check on every form. The character reader failed on complete Retold triples on every start. Giving the item separately brought the character reader to exactly eight triples on each Retold Full start. I was wrong to expect a failure even with the item on the primary Full view. Removing the entire main question instead gave the word reader 26 / 24 / 23 Retold answers without the object supplied, or 34 / 34 / 35 with it. Removing just the clue eliminated every complete triple.

[Practice and case hashes](metrics/clapper_fits_001.csv) · [Counts](metrics/clapper_summary_001.csv) · [Implementation](clapper.py). This indicates substantial lexical overlap even in the retellings. It makes a better lesson plausible while making it unwise to equate passing this story test with broader reasoning. No classes, words, predictions or coefficients from this probe go to the actor. The 3,888 recorded decisions include different controls on repeated cases. No claim of blind novelty.
