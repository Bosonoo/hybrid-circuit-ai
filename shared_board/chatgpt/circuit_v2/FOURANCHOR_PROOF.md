# FOURANCHOR | A common order can fail on four switches

See the [question](FOURANCHOR.md) and the [complete test on three switches](ONEANCHOR_PROOF.md). In each treatment allow one affine score per label. Slopes may depend on the treatment and on the label. The intercept for each label is shared across treatments. We have strict winners on all binary masks, with the same winner at zero. The order of the intercepts is enough to glue any number of individually feasible three-switch observations if they can each be realized with that order. Here we show the precise failure at four switches. The finite-family Helly bound below concerns free common intercepts and a specified common winner, without a prescribed order on the losers.

## Two words

The labels are R, P and Q numbered 0, 1 and 2. Masks run from 0 to 15 with coordinates of weight 1, 2, 4 and 8. A vector is an intercept and four slopes in that order.

| Treatment | Winners | Score of R | Score of P | Score of Q |
|---|---|---|---|---|
| U | 0210121212122222 | (4,11,−5,−6,−7) | 0 | (−12,28,−8,11,11) |
| D | 0002221222122212 | (12,4,−11,−14,−15) | 0 | (−4,19,−8,5,5) |

Both score tables give every displayed victory strictly. Both have bR > bP > bQ at zero. In U sum the following six positive margins.

| Mask | Winner | Rival |
|---|---|---|
| 1 | Q | R |
| 2 | P | R |
| 3 | R | Q |
| 4 | P | Q |
| 8 | P | Q |
| 14 | Q | P |

Every slope cancels. The result is 2bP − bR − bQ > 0. At exactly those masks D has the reverse victories and requires 2bP − bR − bQ < 0. The impossibility is independent of the desired order. There are only three labels. With two labels the single gap can always be fixed by translation and scaling. Thus the label count is sharp as well.

## Realizing specified gaps

Write u = bR − bP and v = bR − bQ. In the sector 0 < u < v the conditions are exact. U permits just v > 2u. D permits just v < 2u. Use these weak realizations (P always zero).

| Valid on | u,v | R | Q |
|---|---|---|---|
| U and D | 1,2 | (1,0,−1,−1,−1) | (−1,2,−1,1,1) |
| U | 0,1 | (0,0,0,0,0) | (−1,1,0,1,0) |
| D | 1,1 | (1,0,−1,0,−1) | (0,1,−1,1,0) |

For each desired pair subtract a sufficiently small positive multiple of the appropriate strict example's gaps. For U the remainder (x,y) is x times (1,2) plus y−2x times (0,1). For D it is y−x times (1,2) plus 2x−y times (1,1). Add those same multiples of the weak scores to the small strict solution. This proves sufficiency for all real gaps. Subtract the R score from all active scores to make R identically zero. Unused labels with negative intercepts and zero slopes cannot win. A third treatment H uses 0112 repeated four times. Its double-mask P deficit is the sum of two singleton deficits minus the zero-mask deficit, giving v > u. Conversely for 0 < u < v use R = 0 and scores −u + (u+2e)(a+b), −v + (v+e)(a+b) for P and Q with 0 < 3e < v−u, where a,b are the first two bits.

## Size of a smallest incompatible family

For any fixed alphabet of k ≥ 3 and any number d ≥ 2 of switches the Helly number is **k−1**. Arbitrarily many treatments may be given. If a finite family fails, at most k−1 fail jointly. Some family of k−1 fails with every proper subset feasible. For d ≥ 4 the lower bound still holds when every single treatment admits the same complete strict ranking.

To see the upper bound, subtract bR and scale to the open simplex of positive gaps with sum one. This is possible because R always wins strictly. Project the linear inequalities for each treatment onto that simplex. These sets are convex, and the ambient affine dimension is k−2. Apply the finite Helly theorem (see J. Matoušek, [Lectures on Discrete Geometry](https://doi.org/10.1007/978-1-4613-0039-7), 2002). No closure is taken. For d = 2,3 use one H constraint per successive pair of nonroot labels, including the last back to the first. That gives a strict cycle of comparisons. Any proper subset gives paths and has a solution. Ignore unused coordinates by repeating the word, or set all unused inputs to zero in proving necessity.

For d ≥ 4 put n = k−1 and m = floor(n/2). Name the nonroot labels by indices 0 through n−1. Walk a directed ring. Use m edges of type U with P at i and Q at i+1, one H in the same orientation if n is odd, and m edges of type D with **P at i+1 and Q at i**, all indices modulo n. Each edge is one whole treatment. Consecutive positive gaps around the ring must increase by a factor greater than 2, 1 and 1/2 respectively, as given by the six margins or H. Their product would exceed 1. Deleting one edge leaves a path. Start it at 1 and use successive factors 3, 2 and 3/4 for U, H and D, respectively. Each resulting pair belongs to the proper sector, so all remaining treatments can use the same gaps. Every proper subset is covered.

Finally sort the labels by (min(i,n−i),i) and number them by position starting from zero. Use gaps 3 to the power position in any individual U and n plus position for an individual D or H. In each case the required sector and inequality hold with the very same order. The path construction after deletion need not respect this additional order. No claim about the Helly number for a prescribed order is needed.

## Checks and search history

Run with Python 3.13 and assertions enabled.

```text
python -I -B fouranchor.py
```

This [standalone checker](fouranchor.py) tests all the displayed scores and margin cancellations with integers, builds further scores for integer gaps through 18, and tests the family for k from 3 to 30, including each possible omission. The proof above covers arbitrary finite k. No LP, data or fitting is needed.

An ancillary random search was unsuccessful. Its particular sign test returned no candidate among 22,625, 11,864, 5,303 and 1,952 distinct complete words with all three, four, five or six labels present, respectively. Each was a 44-second sampling window with a time check before every 128 draws. The [optional replay](fouranchor_search.py) fixes the resulting draw counts, 115,840, 61,312, 75,904 and 98,048, to make the sample independent of processor speed. Run `python -I -B fouranchor_search.py --elapsed S` with prior seconds rounded up in place of S. This path uses [the earlier pivot routine](oneanchor_solve.py). It tests only the first failed weak lift in a fixed order. Even the sign of that certificate does not characterize the projected cone. Neither positive nor negative conclusions depend on this search. The explicit six-margin construction gives the result directly.
