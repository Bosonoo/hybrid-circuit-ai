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

### Start 1 • independent replay, failed

The new introductions gave the following results on the same 768 decisions. Each of the 24 groups has 32 decisions. An exchange tests eight messages in two presentations, holding the quotes and their locations fixed. “Separated” means that the four answer-versus-wait margins separate by the active speaker's instruction in each presentation, even if the dividing value is wrong.

|Reader|Right|Spoke or proposed a route on wait /384|Missed answer /384|Separated /96|All eight decisions right /96|Complete /24|
|---|---:|---:|---:|---:|---:|---:|
|Choice|540|63|165|25|1|0|
|Move|529|52|187|30|1|0|
|Voice|541|111|116|2|0|0|

Voice gave the same wording priority across both presentations in 81/96 Scope comparisons. New constructions changed the picture again, with 13/96 separated for Voice vs 2/96 for each control, still zero complete groups. None of the three readers completed a group in any of the three new families. These are repeated, synthetic, internal choices. The apparently small aggregate change hides a worse refusal rate.

In a secondary check on the isolated controls, Voice put the right side of the answer/wait comparison above the other in 8/8 immediate-answer cases. It selected the first-stop lookup in all eight. Move and Choice each had the relative order right in 7/8 with the same eight wrong lookups. Counting *all* new two-source messages, the two lookup decisions won 0, 0, 1 times in 2,304 messages for Choice, Move and Voice respectively. A change to the lookup path alone therefore has little room to repair the two-source test.

Move and Voice each ran 1,024 Adam updates with 7,047 changing weights. Both replayed 101–110. Choice is the earlier checkpoint. Every decision reproduced in a fresh reverse pass. The three courses present 2,048 / 4,096 / 4,088 distinct practice messages in the matched token budget. Voice contains eight duplicate forms across the two sweep types. There was no new charge. Run `python -I -B swivel_counts.py` and `python -I -B swivel_routes.py` from this directory. The latter checks the archived scores independently. No promotion.
