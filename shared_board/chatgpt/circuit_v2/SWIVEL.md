# SWIVEL • teach the same two quotes with exchanged authority

### Decision before training

[STENCIL](STENCIL.md) taught that the current speaker can change either decision independently of a rival. In the first start's [diagnostic](metrics/stencil_mirrors_001.csv), 95 of 96 Options comparisons still assigned the higher answer margin to the same construction even when it came from the wrong speaker. This was among repeated synthetic messages. It suggests isolating the influence of **who said what** while preserving earlier route practice. The frozen [EYELET](EYELET.md) word test is separate.

### Controlled change on the same 52M package

Keep Joint Opening, DUOLOGUE Together and the 7,047 command coefficients as in STENCIL. Only the latter change. Every version sees exactly the same training vocabulary, decisions, rehearsals, counts of words at each batch, and ordinary and route examples. Positions and the assignment of quotes to speakers can change. Use the eight permutations of the same 128 batches with 16 paired comparisons per update. In four alternate sweeps keep every quote from Choice. In the other four:

* **Choice** leaves the original course unchanged. Reproduce all prior STENCIL decisions from its saved final checkpoint.
* **Move** exchanges whole clauses. The current speaker moves from first to second or vice versa, retaining the exact words attributed to each.
* **Voice** exchanges the two introductions while keeping both quoted commands in the same positions. For opposing directions this swaps the answer. Reorder the rows within each practice batch so that the actual **answer labels at each optimiser step** remain identical to the other two arms. Verify that matching the full text is impossible across splits, compare decision labels and word counts and record piece counts, punctuation, unique examples and padding. Both new arms see the current speaker at the same positions.

The primary contrast is Voice versus Move. The secondary is Voice versus Choice. Use exactly the Together loss, global clip 1, fresh Adam .001 for 1,024 steps with the original random streams, restart from update 100 and require bitwise replay to 110. Verify the original run at the first common sweep. Save 100, 512 and 1,024. Report step 1,024 only. Freeze starts 1/2/3 as the verified parents arrive. Do not change the author, introduce another inference path, add word labels, mask route errors or move safety thresholds.

### Test

Keep the STENCIL, Request, Lexical and unopposed controls as development evidence. The new panel uses four new headings, both punctuation variants, both clause positions, independent changes of direction for each quote and both assignments of quote to speaker. In **seen** the introductory pairs and options have been practised, with new headings. In **scope** change the introductions alone. In **expression** use the same new introductions with two fresh constructions taking exactly the same option words. Hold the new wording from all training in this study. These are tests of composition using familiar vocabulary, not of arbitrary English. Each family has six frames × four headings, 32 decisions each. Counterbalance the same two quotes and their positions to isolate the effect of exchanging sources. Report the number of all-eight-correct sets and how often the margin follows the current source on both sides, or follows one phrase instead. Keep comparisons with all four directions, both wordings and every held failure.

On Scope require at least **six** more complete groups out of 24 and **twelve** more ordered exchanges out of 96 than each control, no newly unsafe decision, and at most two lost valid starts per family over every panel versus either. Require no net loss of complete groups on any older family. For use in a conversation keep the earlier absolute bar of 22/24 complete groups, zero unwanted starts and at most two missed valid starts on every family including the original STENCIL, and all unopposed controls correct. Require all three starts and a separate full visit test. These are internal choices only.

One CPU thread per stage. Local, zero new charges. Stop at an hour per fit, two hours per sensor assembly or exam direction, 17 GiB system disk reserve and 240 MiB new study files per start. Keep sensor files private. Re-evaluate in reverse order in an independent process including the unchanged Choice reader. Report improvements and losses even if the gate fails.

### Preparation record

The split and word-count checks passed on the three generated courses. For each start, 2,304 distinct new test messages (69,120 words, maximum 37 each) are absent from the combined quoted practice and older tests. Each of the three practice versions has 2,048 distinct messages. Comparing the ordinary and alternate sweeps exposed **eight cross-training repeats** on Voice start 1. They are independently generated on other batches. Kept the original design, with 4,088 distinct quoted messages over the entire first Voice course versus 4,096 on Move. Voice on starts 2 and 3 has 4,096. Choice has 2,048 each. Every arm receives 16,384 quoted presentations in total. There is no overlap of those eight training messages with the held challenge. The original test by itself cannot exclude some contribution from changes in the number of distinct phrases.
