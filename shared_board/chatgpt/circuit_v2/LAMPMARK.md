# Is the evidence for a useful inspection there at all?

[Plan](LEDGER.md) · [Timing sweep](lampmark_rank.py) · [Trials](lampmark.py) · [Reports](lampmark_scores.py) · [Tests](test_lampmark.py)

Use only supplied prefixes, at the weights and activation scale of [SIDELIGHT](SIDELIGHT.md). Regenerate the practice, threshold and blind scores. Match the frozen signal hashes. On each paragraph set compare the learned current to the mass of likely spaced capitals and one minus maximum probability. No fitting. Count average precision with ties grouped, pairwise area with half credit for ties, targets stronger than every other position, and targets stronger than every earlier position. The last rules out a false alarm before the intended name at some threshold on that passage. Then try every possible common threshold, using the answers to determine which would have caught the most target sites at most two false inspections. This is an examiner's upper bound on this particular timing rule.

For the 24 marked sentences in the blind set the examiner also orders a look at the exact right time. Ask whether an ordinary sampled continuation says the right name with a leading space, including the following word boundary. Count moving on to at least one more letter before the 16-piece cut separately, and a stop right away. Keep the full visible prefix and change only its opening name in the swap. Never change the internal language state for this contrast. Empty must equal denied. The optical choice and teacher-supplied prefixes make this **ineligible for a self-directed reading claim**. Keep it separate from the unsupervised use of the inspection at test time.

From this folder run `python -I -B test_lampmark.py`. After fitting the corresponding contact, use `python -I -B lampmark.py $h onceballadlarge 1` then the same command with `--restart`. Repeat with the small circuit and small residual GRU and all three seeds. Run the ranking code once and the optical test twice. The first launcher had a stale import of the decoder. No result, writer or settings had been created. It now imports the same function directly from REFRAIN.

## First diagnostic with the large writer

At the 24 marked sites the learned score was stronger than all earlier positions **zero** times. Even an examiner choosing the threshold from the test answers could get zero hits with at most two false alarms. The polarities and ranking had some information. The learned score had average precision 2.21% at 0.80% prevalence, with area under the ROC curve 0.7143. Probable spaced capitals alone got 1.33% and 0.6146. Inverse maximum probability got 0.73% and 0.4713. An earlier peak blocked the right site in every held positive. Six of those earlier peaks were at sentence capitals and three at the other name, using the coarse tags in the code.

Ordering an inspection at the exact target gave 14/24 correct insertions with a space and 11 followed by more letters. Denied and blank 0/24. Changing only the visible opening name produced the new one in 16 cases, with 13 successful transfers requiring correct behaviour on both visible versions and a miss under denial. All visible prefixes were read exactly. Both processes agreed. This is evidence that the returned spelling can be useful if the right time is known.

An important qualification comes from a [spacing check](metrics/lampmark_spacing.csv). The original unspaced contact had **16 correct letter sequences**, but every one of them ran into the previous word. Correct spacing brought valid insertions from zero to 14, while two fewer letter sequences were correct. This distinction was examined after seeing the first result. Run `python -I -B lampmark_words.py $h --build` to add new fits and rerun without `--build` to verify.

## All three seeds

[Recorded outcomes](metrics/lampmark_scores_01.csv) and [rank comparisons](metrics/lampmark_ranks_01.csv). Each triplet follows seed order. Use 24 marked sites per fit.

| Writer | Learned score above every earlier site | Best hits under two false calls | Forced correct name and space | Correct and then more letters | Both-way page transfer |
|---|---|---|---|---|---|
| Small | 6, 4, 0 | 1, 0, 0 | 14, 4, 17 | 14, 4, 17 | 12, 3, 16 |
| Small GRU | 2, 1, 4 | 0, 0, 1 | 15, 11, 14 | 14, 9, 13 | 13, 8, 13 |
| Large | 0, 0, 7 | 0, 0, 2 | 14, 7, 10 | 11, 7, 9 | 13, 6, 7 |

Even allowing the examiner to optimise the threshold on these very cases, the best large result was 2/24. Forced timing puts the same writers in a much better position. All nine match on repeat. Recurrent state, spelling, marker selection, request timing and full prose have different failure modes.
