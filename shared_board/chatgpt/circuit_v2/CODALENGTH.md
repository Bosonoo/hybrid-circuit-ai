# A name can survive in memory and still be cut off

[Registered intervention](LEDGER.md) · [Frozen probe](codalength_run.py) · [Receipts and counts](codalength_scores.py) · [Tests](test_codalength.py) · [The writing experiment](CODA.md)

In the first small fit no four-piece opening reached the editor correctly. Yet on their separate Chat branches all twelve names were recoverable. The probe separates the stored word, the phrase contribution and the decision to write. It does not press a button or step the hand.

## Method

Restore the matched CODA parent, lesson and seed. Look at exactly the same first request and reconstruct the read just before the final phrase contribution. Confirm the unmodified action probabilities, bank and mixed read. Compare the eventual unmodified greedy text with the private typed tape wherever a submission was made. Check the entire sentence and stop. The two exchange lessons, the two electrical sizes and the small comparison GRU retain their original seeds 1, 2 and 3.

1. Leave all twelve currents as they were.
2. Translate the learned phrase contribution beginning at the fourth location one place later, retaining the retrieved current alone in the newly open position.
3. Translate that contribution earlier instead.
4. Compare the alignment of locations four and five of the retrieved word with the existing stop code. Shift later only if the fifth wins. Compare signed target alignments separately for inspection.

Only the examiner uses the known proper spelling and end for scoring. These are diagnostic edits. Knowing the name comes first and choosing between two specific offsets are both supplied assumptions. The cases are reused from CODA. Treat the four-way comparison as an explanation for an error on these examples.

## First small circuit, seed 1

| Lesson | Name length | Original | Later | Earlier | From the end signal | Also chose Write |
|---|---:|---:|---:|---:|---:|---:|
| Aligned | 3 | 21/24 | 0 | 0 | 21/24 | 15/24 |
| Aligned | 4 | 0/12 | 9/12 | 0 | 9/12 | 6/12 |
| Shuffled | 3 | 19/24 | 0 | 0 | 19/24 | 18/24 |
| Shuffled | 4 | 0/12 | 8/12 | 0 | 8/12 | 7/12 |

All 72 opening routes matched. The 57 submitted openings all matched the unaltered diagnostic. On both lessons every name had the right signs at every letter piece before mixing. The end comparison chose the correct location in every case. For example the aligned fit had nine correct phrase endings out of twelve before the intervention and zero intact full names in those sentences. The later placement preserved all twelve names and the same nine correct phrase endings. Moving it later indiscriminately spoiled all 21 initially correct shorter sentences. The first predicted changes were borne out. These are short, tightly constrained examples. See [the trained revision](CODAR.md) for a test that removes the two-location assumption.

## Reproduce

```powershell
& $py -I -B -u codalength_run.py $h barebriefbase 1
& $py -I -B -u codalength_scores.py
```

Repeat for `barebriefbase`, `bareequalres` and `onceballadlarge`, seeds 1–3. Each requires the earlier paired weights. Run the scorer after the corresponding desk attempts to get all the physical agreement checks. Only hashes of content and numerical evidence are exported.

## Matched residual GRU, first seed

The aligned GRU read 16/24 standard openings at the spelling interface, 0/12 longer ones at the normal boundary and 7/12 under the diagnostic shift. Five of those seven also had a ready hand. The exchanged control scored 17, zero, six and five respectively. Both had zero lost short spellings under the diagnostic. As with the small circuit, a direction cue supplied by the examiner cannot be credited as an actual change to the deployed author. [Per-arm checks](metrics/codalength_decisions.csv)

## Further checks

In the [spelling probe](metrics/codalength_decisions.csv), every version recorded so far failed all twelve longer openings at the ordinary boundary. After the supplied shift, the additional aligned vs reassigned counts were seven vs five for large seed 2, five vs three for small seed 2, eight vs seven for GRU seed 2, and eight vs eight for small seed 3. No loss on the existing short spelling probe. This is still an examiner demonstration.
