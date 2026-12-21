# How much of the writing appeared in the lessons?

[Register](LEDGER.md) · [Reader](schoolbook.py) · [Results](metrics/schoolbook.csv) · [Practice](autograph_course.py)

This is an examiner check after the first small [AUTOGRAPH](AUTOGRAPH.md) result. For each seed regenerate all 6,144 episodes of the new course and match the SHA-256 of the ordered episodes including both versions of the owner questions. Regenerate all five original test reports directly from the saved answer tapes and require equality. Compare the unchanged Fade control with the list from the matching **future** practice. The two taught versions use the same answer targets. The list contains 93 names.

For each valid free choice count exact membership in the names used to start a practice reply, exact replies, the number of distinct choices, the immediate and later successes and the number of those outside the list. For assigned names membership describes the supplied word. **New** only means absent in these new exercises. The base weights have their own history. We have no complete count of what they saw over their lifetime.

An exact opening or continuation is the same text after stripping end spaces. A form matches if the same case, words and punctuation remain after allowing one contiguous alphabetic word per slot. All attempts count even if the first name was missing. These two checks do not require the right item or a proper end signal. They describe resemblance. Keep the earlier task grade.

## First circuit

Seed 1 on the 24 fresh name-only attempts. Independent produced 21 valid choices, 18 distinct, all from practice. Reminded produced 20 valid, 20 distinct, all from practice. Independent recalled all 21 after the interruption, Reminded zero. The old control had five valid, one from that list, no delayed recalls.

On the 24 fresh sentence attempts, Independent had 12 valid starts, nine distinct names. All 12 came from the practice pool. It recalled nine. Seventeen first lines, counting invalid starts too, matched a supplied form. Zero matched an exact practice sentence. Six of 16 wrong item answers and 17 of 22 wrong jobs on the fresh name-only request were other practised words. It replied OK to all 24 genuine changes and got none of the new names right. Eleven errors began with at least the first three correct letters. [AMEND](AMEND.md) separates difficulty producing these new spellings from treating the change as real.

Use `python -I -B schoolbook.py ROOT --build` then `python -I -B schoolbook.py ROOT`. The first command adds any complete sets of five panels. Previous rows must survive exactly. The verifier restricts itself to the panels in this snapshot. The output omits free prose and does not authorise a new decision.
