# Can we ask about words the writer put there itself?

[Registration and result](LEDGER.md) · [Selection](chaptermark_cases.py) · [Counting](chaptermark_run.py) · [Tests](test_chaptermark.py) · [Reconstruction](chaptermark_scores.py) · [Counts](metrics/chaptermark_totals_01.csv)

The person's job and object could be remembered from a request. A different test starts from two stories the same writer sampled for one request. Find a phrase occurring just once in each version, followed by **different** words. Keep the question the same for both drafts. Neither answer is a supplied name, a job, the requested item, a word from the assignment, a word from the cue or a member of a fixed exclusion list. A solver relying entirely on the request cannot give both answers. Finding an answer would show access to wording. An understanding of events needs separate evidence.

## Opportunities per 24 transfer assignments

Each entry is in seed order. Both whether the writer managed to produce enough text and the absence of a suitable prompt count. No denominator was reduced to successful generations. These assignments recur across conditions and seeds. The large writer has no equal-size GRU here.

| Prior writing course | Two-word phrase | Both stories >1,024 pieces and eligible | At least one eligible pair beyond word index 299 | Selected that late | Three-word phrase |
|---|---|---|---|---|---|
| Large open | 20,18,14 | 17,14,13 | 16,14,12 | 5,5,5 | 17,13,13 |
| Smaller open | 15,14,10 | 2,5,3 | 5,6,3 | 2,2,2 | 8,13,5 |
| GRU open | 19,11,7 | 6,4,0 | 7,9,0 | 0,3,0 | 7,8,1 |
| Large early | 20,17,16 | 19,13,14 | 18,13,15 | 10,3,5 | 18,13,15 |
| Smaller early | 15,16,11 | 4,2,6 | 6,5,4 | 3,0,1 | 4,13,6 |
| GRU early | 16,8,8 | 6,4,2 | 8,5,4 | 2,1,2 | 11,4,5 |

The large open writers all cleared the expected 12 and the minimum eight. I badly underestimated the number of three-word phrases, predicting fewer than six on each. All 18 counts reproduced, including the extra one-word and broader 3–12-letter definitions. The first eligible answer wins by maximum of the two indices, then their sum, then the cue itself. Require index 32 or later, continuous words with intervening whitespace and lower-case intact targets 4–10 letters for the primary comparison. There are 3,456 measurement rows across two development and two transfer sets, two courses, three writer families, three seeds and four definitions. Multiple possible phrases do not add assignments to the score.

The examiner has privileged access to both original manuscripts. It must keep the target, page, location and availability flag from any solver. All manuscript digests, positions and counts are retained, with no quotations or saved state in the repository. This study estimates whether a test can be run. No neural circuit was asked for an answer here.

```powershell
& $py -I -B test_chaptermark.py
& $py -I -B -u chaptermark_run.py $h first
& $py -I -B -u chaptermark_run.py $h again
& $py -I -B chaptermark_scores.py
```

Use the same private SCRIPTORIUM inputs and interpreter as the measured writers. The second invocation enumerates questions in reverse order and checks every row. The exporter rechecks all parent digests and reconstructs each row from the private manuscripts. Incremental paid cost zero.
