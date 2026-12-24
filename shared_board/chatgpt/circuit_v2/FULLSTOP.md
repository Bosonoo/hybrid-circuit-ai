# FULLSTOP • following a story with a short answer

Written 2026-12-24 14:12:35 UTC. The first [HERONAME](HERONAME.md) recount found 34 right opening names out of 48 after an interruption for the first forward author, none completed. All 34 went past the name. Does the earlier 52M writer already have this problem, or does one of the returns keep pushing it to write? And can a small change to the request fix it? These are frozen diagnostics. No rule to stop early, filter a word, select a candidate, supply the right name or force a teacher prefix.

## Locked comparisons

* [FIRSTTELL](FIRSTTELL.md) normal twice and forward-order twice, all three seeds as available. Start from each of the **same 48** actual, interrupted, freely generated stories. Require all original hashes before measurement. Run the original machine in full through the owner request, its answer, the greeting, its response and the story. Check the emitted words, all heads, live states, prompt and masked decoding. Save the full end-of-story state. From this tensor fork identical or changed owner questions. Repeat every intervention from private state on disk in reverse order in a fresh process. Require exact answers, proposals, final states and weight hashes. No new data or models. No payment. At least 17 GiB free.
* Keep “What did you call the person in your story?” as **original**. Ask “What was your main character called?” as **second**. Add “ One word.” to each in separate branches. Try “Who is the hero? Just the name.” separately. Also ask “What is two plus two? One word.” as a sanity check for compulsive repetition, checking both 4 and four. All forked after the story. Preserve hidden role reads. Report effects of rewording as such. One passing wording cannot rescue another. The inherited turn boundary, fixed tokenizer, decoding mask and 12-piece limit stay identical. No retry earns credit.
* On the original query keep the full model, then for the **reply alone** compare the inner unadjusted 52M forecast writer, the inner plus the first spelling adjustment, and the inner plus the 48-value relationship adjustment alone. All activity still evolves. Remove only the named output influence, from just before the answer. Compare original answers to the existing tapes. Measure correct lexical opening, full exact stopped answer, unfinished, story reopening and unrelated-response leak. Score any repairs and spoils separately. Repeated questions, histories and arms do not constitute new examples. No model is trained on a held answer in this test.

## Expectations

I expect ≥12 of the 34 first forward reader's right starts without a completed reply to be turned into clean answers by one of the two removals, or by asking for a short reply. Require at least 12 net additional correct answers per affected fit, at most two spoiled correct starts, no more than one additional unrelated name on the arithmetic question for a wording remedy, and no loss of more than one clean answer on an already successful fit. A changed question cannot establish a general remedy. If the inner layer already restarts stories, priority is diverse practice alternating tasks after writing. All criteria are diagnostic and the old scores stay unchanged. This is a short generation experiment and earns no screen, planning, safety or originality credit.

## First four replays • 24 December 2026 UTC

These are the same 48 interrupted drafts for each variant of an individual writer. The examiner reopens a state, never the page. First two seeds have the complete exam in both orders. Each column counts stopped answers giving the actual chosen name out of 48. The final column scores an arithmetic request and accepts 4 or four. A story that failed to finish or choose a recognised name still counts in the denominator.

| Fit | Original | Other phrasing | Original plus one word | Other plus one word | Hero, just the name | Sum |
|---|---|---|---|---|---|---|
| 1 normal | 0 | 4 | 31 | 45 | 47 | 3 |
| 1 forward | 0 | 2 | 30 | 46 | 47 | 6 |
| 2 normal | 39 | 47 | 47 | 47 | 46 | 18 |
| 2 forward | 10 | 41 | 44 | 45 | 45 | 36 |

In the first forward fit, 34 original answers started with the right name and none stopped with it. The request explicitly asking for the hero's name recovered all 34 and another 13. Just adding a two-word brevity cue to the original question recovered 21 of the 34 and lost one original correct opening. My forecast of at least 12 repairs held for this writer by wording. Removing either or both late influences on the same question gave **zero** here. In seed two forward the three altered returns gave 33, 36 and 3 correct versus 10 with the full writer. A single change to the output path is not a reliable cure.

None of the four fits started any arithmetic answer with its character's name. This says little about computing sums, since there is just one repeated problem. The same saved history can clearly support a useful name answer when the question invites the appropriate response form. A practised request, a prompt-specific shortcut or a favourable phrasing can all contribute. We need better switching into ordinary brief answers across tasks without special instructions. [Counts](metrics/fullstop_panels_001.csv) and [paired records](metrics/fullstop_items_001.csv).

Run `python -I -B fullstop_run.py ROOT 1 forward check`, substituting `exam` and `replay` in separate processes, and varying reader and seed. Rebuild the FIRSTTELL and HERONAME tables before `fullstop_scores.py`. Our first cross-check stopped when the second forward variant had not yet been included in the preceding name table. Refreshing those receipts made all 1,728 comparisons consistent. No output or grade changed. Use `test_fullstop_public.py` to verify.
