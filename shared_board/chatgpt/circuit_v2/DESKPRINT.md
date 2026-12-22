# How much of the typed draft matches earlier text?

The [physical study](AUTHORSDESK.md) measures the writer through a simulated keyboard. This audit takes the words that arrived in that field. It verifies the exact bytes against the recorded interaction. A missing submission, early stop and opening a document during the first response remain visible even when a useful substring can already be measured.

[DESKPRINT](deskprint.py) checks eight consecutive normalised words against the private sources available for REFRAIN, ORCHARD, LONGVIEW, AUTOGRAPH and SCRIPTORIUM. It also tests a broader union adding the books and SPINDLE streams. Source boundaries stay separate. Coverage counts each output position at most once in a union even where several spans overlap. We separately check an earlier nonoverlapping passage in the same draft and the alternate draw for that request. A completed low-overlap draft requires submission without opening Files, at least 1,200 words, at most 15% of words in matches and longest match under 32. A longer phrase implies overlapping eight-word windows. Absence of such a match says nothing definite about shorter patterns, recombination, semantic copying, grammar, adherence to the brief or plot quality. Streams can overlap one another and are a limited comparison set.

## First large writer, seed 1

| Request and draw | Words | Active coverage in words | Wider coverage in words | Longest wider run | Within draft | Twin overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 2039 | 33 | 49 | 8 | 36 | 0 |
| A2 | 1215 | 0 | 0 | 0 | 17 | 0 |
| B1 | 1115 | 17 | 17 | 8 | 11 | 26 |
| B2 | 2037 | 36 | 52 | 8 | 42 | 42 |

118/6,406 words in the wider union, 1.84%. B1 missed length. The prediction of heavy overlap failed. The same four drafts failed the comprehensive task in AUTHORSDESK. This table is about repeated words only. The first, pair and full cuts contain nested drafts. Never add their counts. See [source receipts](metrics/deskprint_sources.csv) and [coverage](metrics/deskprint_overlap.csv).

## Replay

`$h` is the private root. The smaller cuts `first` and `pair` use the start of the large writer set. `full` covers both large writer requests, `final` adds both comparison families after all starts are available. Repeat for available seeds. [Tests](test_deskprint.py) check the stream accounting. No manuscripts or source passages are included.

```powershell
& $py -I -B test_deskprint.py
& $py -I -B -u deskprint.py $h 1 full
& $py -I -B deskprint_scores.py
```
