# POSTSCRIPT • when a story request gets a note

**The order of the same messages changed the form of the reply.** On the first Register start, a full match to a practised note rose from 9 to 31 of 48 requests when the demonstration moved earlier. On the second it rose from 2 to 21. The requested purpose remained visible in the last message.

This is a retrospective analysis of two starts of [CARGOLIVE](CARGOLIVE.md) and [HAWSER](HAWSER.md). It leaves the original training, scores, thresholds and failures unchanged. The published records cover direct text and synthetic histories. There is no optical or physical-device test here.

## What changed

The first comparison places the target account first and changes the position of its demonstration. The second varies the position of the account. Recent puts the demonstration last before the request. Remote puts it beside the account. Some histories coincide. Each row uses 48 trials built from 12 accounts, two demonstrations and two goals. The two starts and two comparisons reuse cases.

| Start and Register comparison | Exact notes, recent → remote | Demonstrated effect, recent → remote | Complete histories, recent → remote |
|---|---:|---:|---:|
| 1 · Four → Early | 9 → 31 | 33 → 10 | 17 → 5 |
| 1 · Scatter → Crowded | 8 → 29 | 35 → 15 | 18 → 7 |
| 2 · Four → Early | 2 → 21 | 37 → 22 | 23 → 13 |
| 2 · Scatter → Crowded | 3 → 17 | 40 → 27 | 24 → 16 |

In all four comparisons every reply that was an exact note in Recent was also an exact note in Remote. The [paired table](metrics/postscript_paired_001.csv) includes the Balance and Source controls. For example, Balance on the first Four → Early comparison had 13 new notes and four changes back. The direction was less consistent there.

## Did the facts survive?

For a narrower check, keep only pairs where both orders had the correct internal triple, the three written facts and the later answer. This conditions on outcomes. The full-deck comparisons above remain primary evidence about these records.

| Start and comparison | Eligible pairs | Effects lost / repaired | Lost effects with a new note | Lost effects with a shorter literal prefix |
|---|---:|---:|---:|---:|
| 1 · Four → Early | 34 | 18 / 0 | 14 | 1 |
| 1 · Scatter → Crowded | 39 | 19 / 0 | 17 | 0 |
| 2 · Four → Early | 41 | 16 / 2 | 13 | 1 |
| 2 · Scatter → Crowded | 42 | 12 / 0 | 10 | 1 |

On start 1, the 18 lost effects in the first row went from a median of 30.5 words to 7. All 18 Remote responses proposed their own stop. Only one was a shortened token prefix of the Recent response. The change therefore often involved choosing different wording before the stop. Forcing the writer to continue would leave that earlier choice untested.

## What happened when the examiner exchanged state?

HAWSER transferred either the writer activity **including its native memories** or the separate association, reference and protection state just before the common request. These are diagnostic interventions. The comparison holds the global weights fixed.

| Start, Four vs Early, 48 trials | Remote | Recent writer only | Recent association only | Both recent |
|---|---:|---:|---:|---:|
| 1 · exact notes | 31 | 10 | 32 | 9 |
| 1 · correct effect | 10 | 34 | 8 | 33 |
| 1 · complete histories | 5 | 14 | 4 | 17 |
| 2 · exact notes | 21 | 3 | 18 | 2 |
| 2 · correct effect | 22 | 38 | 24 | 37 |
| 2 · complete histories | 13 | 23 | 13 | 23 |

The larger changes followed the writer state on these trials. The exchange moved multiple fields together. It cannot tell us which field mattered, whether a particular memory was destroyed, or whether the result transfers to unfamiliar requests. The four natural endpoints are repeated in the two studies. Count each once.

## Definition and reproduction

[The original analysis](postscript.py) tested whether the entire text matched one of eight [BROCADE note patterns](brocade_cases.py), including punctuation, with one alphabetic word in each slot. It also counted nonempty replies of at most 12 words outside that form and outputs with five periods ending in a period. Those are descriptions of form. They do not certify narrative quality. A token prefix is measured before detokenization. Median fields store twice the word count. A value of −1 denotes an empty comparison.

Run these commands in the project directory with standard Python. No model or raw history is needed.

```sh
python -I -B postscript_counts.py
python -B -m unittest -q test_postscript_counts
```

[The public verifier](postscript_counts.py) checks both parent studies' item hashes. It joins 1,920 [archived observations](metrics/postscript_items_001.csv) to their recorded outputs and verifies 1,152 [paired changes](metrics/postscript_changes_001.csv), 40 [summaries](metrics/postscript_summary_001.csv) and 48 [conditional and full comparisons](metrics/postscript_paired_001.csv). The item and change links open the first numbered tables. The program reads all parts. The text classifications, stop observations and exact common-prefix lengths are inputs to the recount. Hashes alone cannot reconstruct those details. Repeating the original classification requires the private run records, the matching tokenizer and both original replays.
