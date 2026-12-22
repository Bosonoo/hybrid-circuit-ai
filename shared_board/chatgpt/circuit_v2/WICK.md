# Recent output and repeated names

[Registration](LEDGER.md) · [Counting program](wick_scores.py) · [Trace](wick.py) · [Unit checks](test_wick.py) · [Why this question arose](PROSELINE.md) · [Test while generating](WICKLIVE.md)

Could the writer notice a pattern in its own output, without anyone telling it the name or where to find it? This first test measures which symbols would encounter an opposing current on *unchanged* drafts. There is no intervention in the text.

## Trace

At the first piece of the story turn each of 4,096 values is zero. On producing symbol y, update v ← (63v + onehot(y))/64. These values are all nonnegative and bounded. Let p be the frequency of each piece among completed assistant turns in the same seed's 16-stream practice pack. The next opposing current is clamp((64(v − p) − 1)/2, 0, 1). The first 32 pieces build the trace without opposition. The eight special contacts including stop never receive a penalty. Compare the same function with p equal to zero and with the output addresses randomly permuted once using seed 767241. Practice rates are held fixed throughout evaluation. The profile does not use words from these test pages.

The examiner joins the recorded trace to the first piece containing a letter of each word, using exact byte-level reconstruction, even for split words. The names come only from an evaluation of what the writer chose. All other starts include the object and job. We also count those two categories separately and retain the actual sample counts. The sparse calculation matches a dense update on a test tape. No generated words or participant data are shared.

## First comparison

For naturally stopped long held drafts above the 5% name limit, after piece 32, these are word starts with positive current. Differences are percentage points. Starts repeat within drafts and under related prompts.

| Early 52M | Drafts | Name starts | Name % | Other % | Difference | No frequency profile | Shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17 | 2,632 | 82.71 | 12.44 | 70.27 | 60.41 | −0.06 |
| 2 | 15 | 3,453 | 87.58 | 11.32 | 76.25 | 66.74 | −0.13 |
| 3 | 12 | 1,777 | 78.50 | 13.32 | 65.19 | 57.14 | −0.26 |

The profile separated the two populations better than either control on all three seeds. The small circuit produced only one qualifying draft per seed and the GRU none. Their sample sizes cannot support the same conclusion. Even in the 7/7/7 early 52M long drafts *within* the limit, 57.20%, 46.29% and 57.10% of the name starts would see opposition. This signal follows recent repetition. It has no access to whether repeating that word makes sense. It may weaken the requested object too. [The controlled rollout](WICKLIVE.md) counts both benefits and costs.

Run `python -I -B test_wick.py` for the synthetic replay. With local signed course and generation outputs in the configured data root run `python -I -B wick_scores.py`. Counts use `own` for eligible name starts, `own_prior` for the number receiving positive activity using the frequency profile and `own_prior_micro` for the summed activity in millionths. Divide `gap_prior` by `denominator` to recover the separation as a fraction when both categories are populated. Only the held excess group of each early large fit is primary. Status in the remaining groups is descriptive.
