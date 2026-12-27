# ERRAND • did the action actually help?

## Additional audit, after seeing the first BOOKCLOTH score

The original [BROCADE](BROCADE.md) rule tests a name plus an object, an action stem, and an outcome stem on the next line, together with form and length constraints. Someone could illuminate a sheet of paper but leave a missed bus unresolved. An independent read flagged three possible false passes on the first electrical start. Do not change the registered score. Verify every archived response and score a separate outcome.

1. Rebuild the 36 practice problems, their actions and their matching effects from the published lesson material. Compare exact lowercased alphabetic words in whole sentences for problem and outcome, and a contiguous phrase for the action containing the named object. Include other objects' lessons. Count absent and competing matches, exact triplets in order and cross-item problems. These measures address overlap only. Lack of exact overlap does not establish creativity or semantic error.
2. Before joining scores, review each **Both** story with the cue and requested triple, including both selectors and opposite choices. Collapse identical text for the same triple and prompt only. Randomise the order with seed 2286509 plus the start. Strip all case IDs except anonymous review numbers. Hide scores, model, seed label within the file, replay status and pairing. The first reader is the development assistant. It knows the first aggregate and the three examples above, so this is masked review with prior exposure, not independent human validation. A separate local reader permits an unexposed person to repeat the judgement. Include the failed stories. No resampling, answer hints, or text repair.
3. Judge five questions independently. Does the account describe a concrete need? Is there a clear action with the requested object by its holder? Does this action plausibly tackle that specific need? Does the stated result follow and actually relieve the problem? Is the short passage intelligible and internally consistent? Allow natural novel solutions and paraphrases. An unclear, contradictory or unsupported connection gets zero for that part. All five plus the requested facts, autonomous stop and no intervention are required for a positive reviewed story. Score both individual and paired. Count automatic positives the review misses and vice versa, repeated incidents, full copied situations, earlier reply losses, wrong invitations and complete visits. Do not call a positive score original. Keep the attack on the automatic check separate from selection or retraining. No budget and no live environment.
4. A discrepancy of at least three automatic passes on any start warrants the independent criterion whenever later causal improvement is claimed. Expect genuine gains in role use without equivalent gains in solving a problem. Do not use the audit to tune its evaluated writers. Prompt and response strings stay in private, offline files. Only aggregate evidence, categorical judgements and hashes belong in version control.

## First paired read

50 distinct outputs across 96 Both decisions, cross-checked against each source. The published automatic scores stay at 12 and 13. With the additional problem and resolution check the electrical and GRU selectors pass 6 and 5 of 48. Only 1 and 0 opposed pairs, 4 and 5 full visits, neither both visits of any pair. One success apiece without exact reuse of both its practice problem and outcome. I rejected three examples about a missed bus, two that confused a destination with its door and a garbled continuation among the electrical automatic passes. Two decisions were borderline. This is an assistant judgement masked by output identity, with prior exposure to examples, pending independent judgement. The offline reader verifies the same texts and lets another reader judge first.

## All six replays checked

The same 48 requests were used for each start. Across 288 responses there were 157 distinct combinations of cue, requested facts and output. The aggregate counts retain the repeats. The table counts the original automatic decisions, the independent reading, cases passing only one, and whether both opposing stories work on the same account. The full visit also requires the earlier exchanges, the withdrawal and no fault. The comparisons are repeated on the same cases. They do not estimate success on ordinary user requests.

|Selector and start|Automatic /48|Reviewed /48|Automatic only|Reviewed only|Story pairs /24|Visits /48|Visit pairs /24|Reviewed without both practice sentences|
|---|---|---|---|---|---|---|---|---|
|RC 1|12|6|6|0|1|4|0|1|
|RC 2|10|5|7|2|0|5|0|0|
|RC 3|22|16|8|2|0|11|0|1|
|GRU 1|13|5|8|0|0|5|0|1|
|GRU 2|11|6|7|2|1|5|1|1|
|GRU 3|20|15|7|2|0|15|0|2|

The electrical author solved 27 of 144 requested problems by this reading, with just **one of 72** pairs and zero successful pairs of full visits. Twenty-five of those 27 used the practice problem and matching effect verbatim under the word comparison. Some unusual solutions do count. An improvised shade can help someone read in the sun, and a message written on an odd surface can still help someone who actually reads it. Lighting a sheet of paper does not by itself resolve a missed bus. I treated ambiguous destinations as unresolved. This is a masked assistant review with prior familiarity. An independent human review is outstanding.

[Original automatic counts](metrics/bookcloth_summary_001.csv) · [Reviewed totals](metrics/errand_summary_001.csv) · [Reader decisions](metrics/errand_judgements_001.csv) · [Overlap](metrics/errand_overlap_001.csv). From the private verified replays, run the following to rebuild the comparisons and offline reading cards. Use the content-addressed filename it prints for FILE. Only the last line is needed to verify the public arithmetic.

    python -I -B errand_counts.py INPUTS
    python -I -B errand_reader.py INPUTS 1 2 3
    python -I -B test_errand_reader.py INPUTS FILE
    python -I -B errand_counts.py
