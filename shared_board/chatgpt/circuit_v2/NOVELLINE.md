# What did the continuation add?

A useful name repair might still come from a familiar line. [FLYDESK](FLYDESK.md) gives a writer the same request twice. It can choose different names and can open the actual earlier document to continue. Here we grade those same outputs again. The intervention with the other page is important. Replacing a name in the same sentence can pass the identity check.

## First 52M writer

Of 24 starts, 23 reached the continuation, 16 produced a related sentence led by the right name and 11 of these were exact practice constructions when filled with that name, job and item. Ten were from the eight NEXT patterns. None repeated its opening verbatim.

Seven strict repairs depended on the page, four after a full opening and three after a name alone. In all seven the leading word changed correctly on a page exchange. In two the remainder was identical. Four real-page answers and three alternate-page answers used a supplied frame. One pair did so on both sides, six on at least one. **Zero of seven** passed the separate two-sided novelty check. This includes the four with full openings. We expected more identical tails and more real-page matches than we found. We have evidence for keeping a character's name. We cannot infer development of an original plot.

## Scope and reproduction

[Registration](LEDGER.md) · [Code](novelline_scores.py) · [Tests](test_novelline.py) · [Summary by start](metrics/novelline_summary_01.csv) · [Paired cases](metrics/novelline_cases_01.csv) · [All five controls](metrics/novelline_answers_01.csv)

Keep each model and seed separate. Count all initial attempts including missing openings. Require the original strict page effect first. Check all 18 [AUTOGRAPH practice sentence forms](autograph_course.py) with the right terms filled in. Also mark role-normalised matches. Count distinct new words outside those terms. Apostrophes inside words count. Ignore punctuation and case. Compare the fraction of three-word runs against each single role-normalised form, counting each answer position once. Require at least two extra words and at least one trigram, with at most half the trigrams shared with any one form, no repeat of the opening and no exact or normalised form match. Both sides must meet these requirements on the same draft. Require two pairs per writer including one after a sentence. Passing this narrow check could reflect nonsense, a different training text or recombination. It is no test of general originality, consistency or literary quality.

Use the same private data root as FLYDESK and [FLYDESKR](FLYDESKR.md). The scorer rechecks every available saved display receipt and case and exports only counts, indices and hashes. It never gives the writer a candidate or correct answer.

```powershell
& $py -I -B test_novelline.py
& $py -I -B novelline_scores.py
```
