# Keeping a character's name through a story

[Registration](LEDGER.md) · [Lexical measurement](draftmark_scores.py) · [Tests](test_draftmark.py) · [Per response](metrics/draftmark_stories.csv) · [Twins](metrics/draftmark_pairs.csv) · [Panels](metrics/draftmark_panels.csv)

This is a retrospective measurement. An initial spot check of a long draft suggested a spelling change. It motivated this probe. No original score is changed, and no generated text or corpus passages are published. The references describe token locations, not story comprehension.

Use the earlier alphabetic word count. Compare exact words ignoring case and, separately, allowing a final possessive. A candidate variant is capitalised, begins with the same letter and differs by a single insertion, deletion or substitution. A transposition of different letters costs two. Exclude every exact test name. Compare with the next name in that set of six, wrapping at the end. It is a simple comparison. The names have different lengths and spellings, and a similar word can belong to another character.

One HINGE rival draft from the first one-read fit, original long case at zero-based index 5, has 1,499 words and eight exact mentions. Its first and last are words 18 and 994. Two uses of the same one-edit variant appear at 1,275 and 1,376. This item was already noticed, so it is neither an independent test nor a newly confirmed spelling mistake. It passed the older individual visit checks before the phrase audit. A score on one task can miss a problem visible in its output.

## The two completed ORCHARD conditions

Each count gives seeds 1 / 2 / 3 out of 24 requests for long stories, combining the two wording sets. There are twelve subjects with two alternative objects. An early and late reference requires at least 1,200 words, the name in the first 100 words and the name after word 900. The variant column counts any one-edit form on the full panel, which includes short outputs.

| Practice | Parent | ≥1,200 words | Early and late | Candidate variant | Exact before a variant |
|---|---|---|---|---|---|
| Plain | 52M one read | 10 / 3 / 8 | 7 / 2 / 8 | 7 / 6 / 6 | 6 / 4 / 6 |
| Plain | 52M bare | 9 / 0 / 13 | 7 / 0 / 11 | 6 / 6 / 10 | 5 / 3 / 10 |
| Rival | 52M one read | 10 / 7 / 7 | 8 / 2 / 7 | 6 / 6 / 8 | 6 / 3 / 7 |
| Rival | 52M bare | 4 / 3 / 13 | 2 / 0 / 11 | 5 / 5 / 11 | 3 / 3 / 11 |
| Plain | Small circuit | 3 / 0 / 1 | 0 / 0 / 0 | 1 / 1 / 1 | 0 / 0 / 0 |
| Rival | Small circuit | 3 / 1 / 2 | 0 / 0 / 0 | 1 / 2 / 0 | 0 / 0 / 0 |
| Plain | Residual GRU | 5 / 4 / 5 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Rival | Residual GRU | 5 / 4 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

For the large models, 87 of 288 drafts reached 1,200 words. In 65 the name appeared at both ends under this definition. There were 82 with a variant against zero for the unrelated control, including 67 that had the correct spelling first. In 20 of 144 pairs both versions reached the length. None also kept the name early and late in both versions **and** mentioned each intended object beyond 900 without the alternative there. The shortfall can arise from any one of these requirements.

[SPINDLE](SPINDLE.md) is shared as the original comparison for [ORCHARD](ORCHARD.md) and [HINGE](HINGE.md). Its 52M fits had four pairs satisfying this lexical check. The earlier copying problem still applies. HINGE rows are added as their original receipts arrive. The three courses and grants of extra information differ, so numbers from them cannot establish a pure architecture effect. A matched experiment on the duration of a learned return signal follows separately.

## Recount

Use the [local environment](COMMANDS.md) and the private drafts. The scorer verifies raw hashes, initial configurations and the original individual visit scores. No sampling, intervention, new course or paid work.

```powershell
& $py -B -m unittest test_draftmark
& $py -I -B draftmark_scores.py
```
