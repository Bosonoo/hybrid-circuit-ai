# Does the writer know when it is finished with a word?

[Protocol](LEDGER.md) · [Electrical contact](inkstop_cell.py) · [Run](inkstop_run.py) · [Tests](test_inkstop.py) · [Summaries](inkstop_scores.py)

[WORDLENS](WORDLENS.md) exposed a conflict. Releasing the word back to the writer lets it continue a sentence, but can ruin a complete one-word answer. The earlier page reader had a learned release current. Give that current control of whether it yields to the writer. Leave [BOOKRACKR](BOOKRACKR.md)'s corrected source choice intact.

## Same 672 independent forks per fit

For an observed word with a positive level, return to the writer on a positive release current. For zero or negative release retain the predicted stop. Preserve the original behaviour on missing or inactive rows. The reader sees the question and its chosen page only. The fixed draft aperture and labels used to train release and word selection previously are substantial assistance. No extra role, correct row, output budget or answer reaches the writer here. Word and sentence timeouts remain 12 and 64 pieces respectively. A timed-out answer fails.

Verify every source, question, projection, observed display and constant-handback output including the batch end state against the corrected reference. Measure the learned and both constant modes on the original state. Compare each learned reply to its indicated constant. Compute the reversed control using those same two outcomes. Replay the learned mode in a second process and check every record. Distinguish the supplied source and always-draft controls. These are text forks from original writing states. No additional mouse action or full visit is tested.

Two sets of 24 matched conflicts with both directions and three roles give 288 replies. Two wordings on 48 original endpoints with four questions give 384. Across roles and wordings these are repeated observations. Require eight more word hits than unconditional handback per 192, lose at most two lines, complete all four forks on at least four endpoints, beat constant finish by eight lines and beat reversed by eight total. Require both orders right in at least 12 pairs per role and conflict set, and at most two errors among 24 cue-only idle trials. The criteria apply separately to every seed. The original fixed writer, learned page route and stop signals are unchanged.

## Replay

Use the corrected [BOOKRACKR](BOOKRACKR.md) result with verified restart. Repeat for its three writers and seeds 1, 2 and 3. Use the same local Python and private data root.

```powershell
& $py -I -B test_inkstop.py
& $py -I -B -u inkstop_run.py $h onceballadlarge 1
& $py -I -B -u inkstop_run.py $h onceballadlarge 1 --restart
& $py -I -B inkstop_scores.py
```

## First 52M fit after independent replay

The signal kept reading through stop on all 144 real word questions and handed back on all 48 requests for a line, on each of the two wording sets. The question strings are heavily repeated. The 22 successful lines held under each wording. Against constant handback, earlier 92 rose to 94/192 and reworded 93 rose to 98/192, with no correct answers lost. The previous reader got 3 and 0 full groups of four. Electing when to release gave 3 and 1. The original name question went from 40 to 40 and the new one from 39 to 40. Gains over reversing the release current were 24 and 27. These fell short on full groups and word gains.

|Opposing pages out of 48 per row|Handback|Learned release|Pairs both right out of 24|Changes for worse|
|---|---:|---:|---:|---:|
|Names|23|35|12|0|
|Jobs|1|6|2|0|
|Objects|3|5|1|0|
|Extra names|25|40|17|0|
|Extra jobs|2|8|0|0|
|Extra objects|4|11|4|0|

The two first-seed forecasts held. The additional 27 names out of 96 on conflicting pages are useful. The repeated failure to choose the correct word still prevents reliable answers. This is a development result on one fit with no end-to-end motor claim. All 672 independently generated decisions and replies matched after restart.
