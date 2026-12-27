# FAREBOX • what breaks on a longer question?

First WAYFARER Combined exam, seed 1. The same 114 unused journeys had perfect station and stop on six unseen short phrasings. Both longer conversational forms had zero. “I” was the first piece of 96 answers to form seven. This could be another use of the same word, a favoured answer when confused, or literal copying. The fact that the pronoun is also a station makes these explanations testable.

This is a **follow-up on used examples** with no new training. The 23 stops are letters A–W. All prompts come from [these 50 exact forms](farebox.py). All trials start from a reset with the normal dialogue markers. Keep the full inherited vocabulary and the registered tie and stop rules. No menu of stops and no pointer. Verify the original four forms first and require identical results on repeating the original and reversing the new tests. The same 114 journeys recur in every condition. Treat repeated answers as matched comparisons. No new generalisation or multi-turn score here.

## Three predictions to distinguish

* Copying would predict replacing the very first I with K, M, R or T changes at least 57 of the previous I answers to the particular new letter, for each intervention. These are artificial one-piece substitutions that break the grammar. The extra letters alone cannot earn task credit. Preserve the other pronouns and all stop and service identifiers.
* A large first pronoun effect would predict at least 23 more exact solutions on pwii than piii. Letters after p specify the pronoun at the three positions, i for I, w for we, in “I start at A. I board b. Where do I get off?” The two questions differ at exactly one token including spacing. Separately check the coherent all-plural versions and the shorter subject-verb pairs. A single pronoun intervention can make the speakers inconsistent.
* Later interference would predict at least 23 more exact solutions for front4 than for back4. Append or prepend four repetitions of “Which stop?” to the ordinary prompt. The 114 matched questions have identical piece counts in each orientation, with maximum 18 excluding markers, matching the maximum in the first everyday wording. Compare 1, 2, 4 and 8 repeats and separate the two operands. The start, context, capitalization, subword segmentation and positions matter. Length alone cannot explain a difference within a pair. Repetition is unnatural, and a sensitivity to position does not locate its cause.

Keep all first-piece failures, premature stops, cases spoiled, cases repaired and ties. Compare each change with the same intervention in Anchor at the same rehearsal weight. Require consistency across all three Combined seeds to draw a conclusion. These numerical tests do not establish understanding of a real person asking for directions.

## How to repeat

Run with the local WAYFARER environment and paths. Check the sealed deck and synthetic score fixture before a first use. The **all** command includes the original and [ONWARD](ONWARD.md) verification and independent replays, issuing a new process with the same verified bytes for each. Use **only** when original tests have already replayed and the new examination is all that is needed. Use the verified second copy method in MIDLINE for seed 1 only. No additional rented hardware. Regrade WAYFARER first.

    python -I -B farebox.py INPUTS check
    python -I -B farebox_scores.py check
    python -I -B farebox.py INPUTS TRIALS only 1/combined
    python -I -B farebox.py INPUTS TRIALS all 1/anchor
    python -I -B farebox.py INPUTS TRIALS all 2/combined 2/anchor
    python -I -B farebox.py INPUTS TRIALS all 3/combined 3/anchor
    python -I -B wayfarer_scores.py INPUTS TRIALS
    python -I -B farebox_scores.py TRIALS
    python -I -B farebox_scores.py test

Only outcomes and fingerprints leave the private data folders. Use the neighbouring reference table to verify each reused response. The raw column counts unmasked correct first choices. Initial counts the first choice after the standard legal vocabulary mask. Correct additionally requires a completed response.

## Combined 1 • 5,700 answers and exact replay

|Question|Earlier phrase first|Earlier phrase last|Repaired by moving it to the front|Lost|
|---|---:|---:|---:|---:|
|What is my destination?|102|2|100|0|
|Where do I get off?|102|3|100|1|
|Which stop? once|105|114|0|9|
|Twice|109|112|2|5|
|Four times|106|37|71|2|
|Eight times|105|6|100|1|

All denominators 114. The destination pair had equal piece counts in every case. The “get off” pair differs by a piece, so it is weaker evidence on its own. Separating the *two inputs* by four repeats still gave 113/114. A 17-piece request built out of familiar language gave 105/114. A longer message need not prevent routing.

Changing only the initial pronoun in piii changed 98 of the 114 first pieces and removed 94 of the 96 initial I choices. It repaired **zero** completed replies. The K, M, R and T substitutions switched just 1, 0, 0 and 19 of the preceding I choices to the substitute. The short “I go from A on b.” still solved 114/114. Simple copying missed the predicted mark. The position prediction was supported for this seed. It could reflect a change in the type of response being attempted, loss of the problem, or both. [Matched switches](metrics/farebox_paired_001.csv) · [all results](metrics/farebox_scores_001.csv).

### Anchor 1

Under the same rehearsal with a single route wording, four repeated phrases in front vs behind gave 23 vs 9/114 (14 net, short of the 23 mark). Eight gave 24 vs 6. The destination pair gave 28 vs 1 and the “get off” pair 30 vs 5. Placing four repeated questions between the two arguments gave 0 in Anchor vs 113 in Combined. Neither fit gave a completed-answer benefit from the first-pronoun swap. All 11,400 answers including the reference checks replayed exactly across the two fits.

## Second seed

The earlier positioning result changed direction. With four repetitions of “Which stop?” at the front instead of the back, Combined 2 repaired ten readings and spoiled 37, a loss of 27. Combined 1 had gained 69. Eight repetitions gave a gain of 36 on the second writer. Anchor 2 gained 73 on four. No first-pronoun or direct copying gate. The dependence on the position of a prompt is real here. Its direction is unreliable. The four endpoints passed the replay check over 22,800 attempts.

## All six endpoints measured

The [paired location test](metrics/farebox_call_001.csv) changed the scores by +69, −27 and −100 in Combined, +14, +73 and +14 in Anchor. Moving the words fixed some cases and broke others. No consistent three-start effect met the predeclared location rule. Neither the pronoun check nor the literal copy control passed on any of the six endpoints. All 34,200 replies were replayed. The strong effect of short wording variety does not extend to arbitrary order or length.
