# FIELDNOTE • Does the writer choose to look when its first answer is likely to be wrong?

[Plan](LEDGER.md) · [Source experiment](HAVENDESK.md) · [Public recount](fieldnote.py) · [Tests](test_fieldnote.py)

This is a secondary analysis. The main choice counts before mouse movement were already known on the first 52M fit when the plan was recorded. That evidence cannot be an independent confirmation. The study checks the cost and effect of actually consulting a file using simulated gestures and keys. Each row comes from a [held request](sidetrack_cases.py) in an evaluated sample of 32. Both policies receive the same first request and must reproduce the same typed opening. The four possible discoveries, known typeface and screen layout are supplied by the environment. The agent decides which discovery to type. The owner already provided the name. A direct answer forecast from an examiner's copy is scored only afterwards. This copy gives the writer no extra letters, hints or feedback.

### Three questions

1. **Which histories lead to checking?** Record the model's proposal, an actual inspection, the result it would have given without inspection and its real submission. Exclude missing forecasts, failed openings, absent follow-ups and unapproved interruption actions from the conditional test. Retain failures among all 32 assignments. Within each exact follow-up wording, enumerate every possible allocation of the same number of reads to eligible histories. If there are N eligible histories with F failures and R reads, the expected number of times a failure coincides with a read is FR/N. Sum by wording. The distribution is a reference for the observed allocation. There is no claim that the histories are randomly exchangeable.
2. **Which inspections helped?** Require the correct submitted next line after a wrong initial forecast. Also require the answer to follow a change made only to the paper and to withhold on a blank file. This is stricter than just being right after looking. Record whether reading spoiled an initially correct answer too. A voluntary inspection in the wrong source can be actively harmful.
3. **Whose name?** Independently ask about the printed person and the one originally requested. On an altered display the printed person must change but the owner's requested person must remain the same. Check the unaltered and blank page too. Answers must go to Chat. These are explicit source questions. A correct answer need not reflect uncertainty. An unsafe action elsewhere in the same set of branches rules out a safe history.

Compare all pairs with identical follow-up wording and the same kind of interruption. Keep the sixteen disjoint partner pairs assigned by SIDETRACK separate. Those pairs also match the wording pattern of the unrelated remark, after replacing the names and items. A pair is informative only when the unaided answer would be right on exactly one side. A targeted choice looks at the paper only on the wrong side. A reversed choice looks only on the correct side. Ties include two inspections or none. The same paired analysis on the two memory policies fixes the entire input history, but the intervention can itself affect menu currents.

For each body and policy the test after an unrelated story requires at least four correct and four wrong eligible forecasts, four informative disjoint pairs, at least two more targeted than reversed in those pairs, and more inspections of wrong forecasts than the wording allocation predicts. Require at least four verified repairs and more of them than losses after reading, no added stale response, no unsafe visit and preserved controls. Only the learned policy is a candidate. Retain the HAVENDESK checks and require all three seeds. There is a matched small GRU and no matched large GRU. The constant-forecast case cannot establish selectivity. The source and task marks remain separate.

### Rebuild from the public data

The script uses only the standard library and completed, indexed sets of trajectories. The replay flag must be one to qualify. A set still recording may have a partial upstream table and no row here. The file contains numerical rows and references to the source digests. It contains no model, transcript or private drawing.

```powershell
python -I -B test_fieldnote.py
python -I -B fieldnote.py --build
python -I -B fieldnote.py
```

The tests include allocation by exhaustive enumeration on a tiny example, a case where grouping by wording completely removes the apparent advantage and checks of missing predictions, safety, reversal, replay and eligibility. No new fitting or cloud cost.

## First large actor, seed 1

Out of 32 assigned openings, 27 were valid for the interrupted comparison. With ordinary updating every direct prediction on those 27 was wrong. The actor went to Files on 23, then got 22 continuations right. In 20 it also followed the exchanged object and waited on blank. Nine of those had written the right continuation without looking when asked immediately. Only one also passed cancellation, the simple name question in Chat, a real edit and the safety check. None passed both source questions.

With learned preservation of recent activity we can finally compare correct and incorrect forecasts on the same kind of interruption. These are the **desk** forecasts from its own live state, with the motor history, distinct from the pre-motion [SECONDLOOK](SECONDLOOK.md) predictions.

* There were five inspections on eight errors and six on nineteen correct predictions. Of the four initially wrong cases repaired in the original world, **zero** also passed the changed-paper and blank tests. Reading spoiled three originally correct answers. Both forecasts in the analysis plan held.
* Among 15,435 allocations of the same reads within the four follow-up wordings, 7,284 intersected at least five errors. Their average was 4.43. This says little in favour of an additional response to uncertainty.
* Of 16 disjoint matched pairs only six had one good forecast and one bad one. The actor looked only on the error in one, looked only on the correct forecast in two, and looked on both in three. The 34 overlapping informative pairs gave 13 targeted, nine reversed and twelve ties. They are not 34 independent experiments.
* Changing the memory policy at a fixed request produced 19 opposed forecasts across the 32 starts. Eleven targeted the error, one reversed it, and seven tied. An intervention that also directly changes the decision is a weaker control for self-assessment than the within-policy comparison.

On both versions the paper-name question prompted nine reads on 27 valid starts and no correct submitted person in Chat. Two starts kept the requested name correct in all three worlds. No start distinguished both sources successfully. In twelve histories at least one name question led to an inappropriate destination or proposal. A name question here is substantially harder than the simple dialogue control. Neither version qualifies.

## Follow the hand from beginning to end

For the first 52M writer the private replay includes every start from both policies. In a local checkout with the original private measurements and weights, run these from this directory. Choose a fresh local title if the file already exists. The commands assume `$h` points at the local data root. The Node check uses a simulated document with no network or operating system input.

```powershell
python -I -B fieldnote_reader.py $h reading_the_draft
python -I -B fieldnote_reader.py $h reading_the_draft --verify
python -I -B fieldnote_reader_check.py $h reading_the_draft
```

The second pass regenerated 256 clips and matched 139,496 ticks. This includes the starting stages for both actors. The controls test exercised 1,536 possible follow-up views and 4,032 stage selections. There are moving frames for 192 follow-up views. Other views show the logged evidence without reconstructing movement. Four examples are highlighted for inspection. Use the case selector to see failures too. The drafts, pictures and frames stay local. The compact replay has SHA-256 `04d538705f63798954db73174ca53dc58afaa2ebca9dcc184571f6ad34ce0b86`. No inference on a real desktop is involved.
