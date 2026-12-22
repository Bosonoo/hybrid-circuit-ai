# What did the writer decide for itself?

[Protocol](LEDGER.md) · [Examiner](backdrop_scores.py) · [Checks](test_backdrop.py) · [Inputs](metrics/backdrop_inputs_01.csv) · [Counts](metrics/backdrop_summary_01.csv) · [All drafts including misses](metrics/backdrop_cases_01.csv)

The owner supplied the object and occupation in [SCRIPTORIUM](SCRIPTORIUM.md). The writer supplied a name. What else could distinguish two stories produced in response to the exact same request?

Use the four original open panels for each fit and separate the 48 held starts from the 48 earlier ones. This is an audit of opportunities. No new writer, model decisions or answers. Keep both attempts at each prompt regardless of the length, subject, quality or formatting. Check the source, grades and restored records before counting. Require a terminated opening of 4 to 32 words and at most 288 characters with a verified chosen name. This is the requested opening if written separately, else through the first terminal punctuation.

The examiner removes the name, occupation, object and all words from both applicable requests. The place test requires one distinct surviving member of a 37-word list. It means the word occurred. We do not know if the character visited it. Separately test the literal closing word of length 3 to 15, or the first other word in that range outside a fixed function-word list. The latter can be an ordinary verb. Two differing answers on the same request are needed to make a useful pair. A fit needs twelve usable starts and four such pairs per target before using this archive as a primary paired test.

| Writer | Valid openings /48 | Single place words | Different place pairs /24 | Eligible endings | Different ending pairs /24 | Other differing detail pairs /24 |
| --- | --- | --- | --- | --- | --- | --- |
| 52M | 40, 40, 34 | 15, 21, 15 | 1, 2, 1 | 25, 28, 20 | 3, 7, 4 | 14, 16, 13 |
| Small | 11, 7, 10 | 5, 4, 3 | 1, 0, 0 | 8, 5, 6 | 2, 1, 1 | 4, 1, 2 |
| Small GRU | 3, 5, 4 | 0, 0, 1 | 0, 0, 0 | 0, 4, 2 | 0, 0, 0 | 1, 1, 1 |

The first 52M missed the predicted ending minimum by one pair. The second and third cleared it. Only two of 73 eligible closing words across these three fits appeared in the first eight words. The fixed early window that helped with names would miss all of these. Only three, four and four distinct places qualified. The [next reader test](LIMELIGHT.md) needs balanced pages as well as a separate transfer check on these real outputs. Earlier panel aggregates have been inspected, so this is an exploratory transfer set.

```powershell
& $py -I -B test_backdrop.py
& $py -I -B backdrop_scores.py
```

Use the verified open SCRIPTORIUM drafts and private root. No answer, screen or story text is included in the public tables.
