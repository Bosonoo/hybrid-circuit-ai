# Can it finish a word if the beginning is right?

[Registration](LEDGER.md) · [First-contact analysis](firstsound_scores.py) · [ROLLCALL](RECALL_TESTS.md) · [Actual reader](book_rivet.py) · [Aligned electrodes](book_affix.py)

The answer was **no for every new job and object** in the interrupted, post-course 52M one-read histories. Even after a correct opening, at least one later word piece lost on every one of these traces. Supplying a start does not resolve the failure. This is an examiner's analysis of existing ranks.

| Fresh field | Initial pieces unmatched after aligning, of 24 | Starts wrong | Later piece wrong | Stop wrong | Free answers | Added by one-piece diagnostic |
|---|---:|---:|---:|---:|---:|---:|
| Name | 0 / 0 / 0 | 8 / 4 / 6 | 22 / 24 / 20 | 7 / 0 / 15 | 2 / 0 / 3 | 0 / 0 / 0 |
| Occupation | 14 / 14 / 14 | 23 / 23 / 20 | 24 / 24 / 24 | 3 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Object | 14 / 14 / 14 | 24 / 23 / 24 | 24 / 24 / 24 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Counts are seed 1 / 2 / 3. Each repeats twelve values under two questions. The same values recur across seeds. All 24 targets in each panel have multiple pieces. One answer can have several errors. Each of the two predictions held on every seed for both occupations and objects. Even immediate unaided results on new occupations were 0 / 2 / 0 and objects 1 / 1 / 1. Restoring the previous memory still gave 0 / 0 / 0 and 1 / 1 / 1 respectively. There is a problem already at first use. The closing decision can be a major problem for names. Fixing only the closing decision would leave many other errors.

## How to reproduce

Run `python -I -B firstsound_scores.py` with the private V2 root set as for ROLLCALL. The V2ONSET analysis uses a new script name because `onset_scores.py` is an earlier motor audit. It checks the same vocabulary, original contact masks, six source streams, source receipts and hashes of all 24 private answer sets. These cover four frozen bodies, three seeds and before/after practice. No additional training or generation takes place. The original smaller bodies and GRU receive the same descriptive check. An input pair is counted as aligned if the isolated answer starts with an identical token or its fixed, space-aligned partner in the 423-pair RIVET wiring. This describes available contacts, including for controls which do not have that wiring.

The examiner locates the labelled word span by offsets in the original statement. It compares the taught subwords with those of a stand-alone answer. For each possible prefix the recorded ranks are conditional on all earlier correct pieces. The minimum prefix is the last wrong position plus one, counting from zero, or zero for a completely correct answer. A miss on the required stop makes success impossible even if every piece is supplied. We check the unmasked and printable vocabularies separately. A one-piece gain requires a free error, only the first visible contact wrong on the guided trace, all following contacts including stop ranked first, and at least one word piece still left. We never count showing an entire answer as a repair. This is an exact conditional rank pattern. No answer or prefix was inserted into the freely responding companion.

See the [word spans](metrics/firstsound_inputs.csv), [full panels](metrics/firstsound_panels.csv), [conditional prefix table](metrics/firstsound_prefix_01.csv), [per-history diagnostics](metrics/firstsound_history.csv), [initial-contact breakdown](metrics/firstsound_contacts.csv) and [prediction checks](metrics/firstsound_predictions.csv). The next useful test is a learned way to retain an arbitrary complete word for later use, with non-memory questions, cancellations, corrections and earlier skills alongside it.
