# Does the circuit know which part of an instruction “not” applies to?

[REMIT](REMIT.md) decides whether the document may contribute a spelling. [HAVEN](HAVEN.md) decides whether the writer may replace what it was doing. Both earlier contacts add the contributions of observed pieces. Give them the very same words in different orders and the input to that decision is identical. This experiment trains two currents together and compares the effect of preserving the order. The whole-sentence follow-up is [TURNBACK](TURNBACK.md).

## Transition

The same printable alphabet recovers up to 32 letter groups with up to ten contacts in each. Drop unused values, delimiters, stop marks and the visual features, keep the ordered word pieces and reject requests beyond 64 pieces. The longest group of contacts in the first training and test ran to 31. The meaning of a word, an answer, an action tag or the identity of the desired output never enters the cell.

Each piece drives fourteen learned signed values through tanh. Two provide a direct contribution to the two outputs. At each of three decay rates 0.50, 0.80 and 0.95 each output also receives an ordered pair of currents `a,b`. Before updating the traces `A,B` with `A' = rate × A + a` and `B' = rate × B + b`, add `A × b − B × a` times a learned scale to that output. Divide the accumulated output by the square root of the length and add a bias. Positive current requests a read or allows the proposed update. Zero favours preserving state. Only the current question drives this contact. It can respond to order without retaining a transcript.

The [cell](polarity_cell.py) computes the same recurrence with a strictly lower triangular matrix for training. The test compares it to stepping one contact at a time on every held question. Signs must agree. The largest absolute difference across the first ordered fits was below 0.000012. The numerical check uses absolute tolerance 0.00003 and relative tolerance 0.00001. Sorted runs the exact circuit after sorting the contacts. Shuffled uses the order-sensitive circuit with reassigned teaching labels within each task, keeping blanks inactive. GRU reads the same fourteen values in order through eight recurrent units and a linear readout. It is a separate comparison. The circuit allocates 57,352 coefficients and GRU 57,938 including the same 4,096 × 14 lookup. Neither is the 52M writer.

## Practice

The [frozen deck](polarity_cases.py) includes the 4,096 paired reader examples with 384 inactive blank rows, the earlier 1,024 action examples, then 768 new paired contrasts in each of the two tasks. A positive and negative differ only in word order on those new pairs. Signed binary cross entropy observes only the requested output in the loss. The training mask, source and action labels are supplied. Ten seeded permutations, batches of 64, 1,280 AdamW updates, constant learning rate 0.01, moments 0.90 and 0.98, weight decay 0.002 and clip norm 1. Initial contact weights have normal standard deviation 0.04 with reserved rows at zero. [Training](polarity_fit.py) restores the model, stream offset, optimizer and random state at 100. It checks steps 101–110 against the original losses, gradients, decisions, parameters and optimizer. [Scoring](polarity_scores.py) reloads the final weights and checks every panel again.

The original contract, predictions and exact revision are in the [ledger](LEDGER.md). Three seeds use the same held requests. Pair counts are repeated combinations of a smaller number of sentences and values. The 128 original source pairs reuse sixteen leading contrasts with eight endings. All sixteen equal-word source tests use one common request frame. The equal-word update panel has two templates with 32 names each. The extra first and last sets vary four frames with 32 values each. Require both directions correct. No description of confidence or emitted answers follows from a correct sign alone.

## Initial results

All twelve fit and fresh-process checks passed. None met the performance gate. Scores below are counts for seeds 1, 2 and 3. See the [currents and exact signs](metrics/polarity_pairs_01.csv) and subsequent parts.

| Both correct | Ordered circuit | Sorted | Reassigned | GRU |
|---|---|---|---|---|
| Earlier source wording /128 | 84, 84, 79 | 71, 75, 71 | 13, 4, 5 | 54, 48, 92 |
| Equal words, source /16 | 16, 16, 16 | 0, 0, 0 | 0, 0, 0 | 16, 12, 16 |
| Earlier updates /256 | 152, 112, 111 | 184, 198, 190 | 30, 61, 79 | 182, 149, 155 |
| Equal words, updates /64 | 0, 0, 0 | 0, 0, 0 | 3, 3, 9 | 4, 0, 15 |
| New source, approved first /128 | 40, 36, 57 | 0, 0, 0 | 0, 2, 0 | 58, 61, 32 |
| New source, approved last /128 | 96, 64, 73 | 0, 0, 0 | 7, 8, 10 | 48, 124, 38 |
| New update, approved first /128 | 3, 59, 77 | 0, 0, 0 | 22, 21, 17 | 30, 32, 17 |
| New update, approved last /128 | 93, 91, 89 | 0, 0, 0 | 12, 20, 24 | 20, 36, 33 |

For the earlier equal-word update pairs the median **approved minus rejected** update signal was −4.71, −8.93 and −7.36. Every single difference was negative. No threshold adjustment can give even one correct pair on this contrast. Recompute by taking the median of `positive - negative` for the ordered `edits_equal` rows by seed. On the new approved-last update panel the correct signal ranked higher on 126, 128 and 115 pairs. There, calibration matters as well. My prediction of a useful gain for the earlier update reversals was wrong. See [the one practice revision](POLARITYR.md).

## Commands

Use the V2 environment, private data root and [HAVEN](HAVEN.md) decks. Keep an unrelated destination root for a fresh fit. No download, rental, host input or publication is performed by these programs.

```powershell
python -I -B test_polarity.py
python -I -B polarity_cases.py $h
python -I -B -u polarity_fit.py $h 1 2 3
python -I -B -u polarity_fit.py $h 1 2 3 --verify
python -I -B polarity_scores.py
```

The fixed deck signature is `d5407718e77e802da55964b90faf3815a9f61d9461eee6a79340a998e79c57b1`. Keep `v2polarityfit` plus seed in the private root. Only digests, numerical training checks and decision metrics go to Git.
