# DICTION • the writer starts correctly and loses a word

A follow-up to [MASQUERADE](MASQUERADE.md). That comparison found that 57 of 144 held accounts with two correct sets of spelling currents lacked a delivered pair. Here the unit is one short answer, with two asked per account from the same saved state. The earlier counts represent **accounts**. Below we count **answers**.

## Archived evidence

Recompute all 576 actual replies from the three [PATCHWORK](PATCHWORK.md) Mixed models, 48 Familiar plus 48 Values accounts per start. Verify the recorded and replayed output tapes, their original digest, model and exam source hashes, tokenisation and the previous score on each. These are warmed development panels. There is no new model, request, fitting, spending, substituted prefix, teacher, desktop or target direction. Compare each answer with the target including its end. Keep accepted variants as correct. In these trials all accepted answers also exactly match their tokenisation. Rank the first disagreement by the winning branch of the existing soft mixture. The highest-weight branch need not cause the output on its own.

|Start|Values correct /96|Signals present /96|Wrong given signal|Stops early|Another source|Wrong position in source|Extra after correct word|
|---|---:|---:|---:|---:|---:|---:|---:|
|1|70|96|26|14|6|6|0|
|2|62|88|26|22|0|4|2|
|3|84|96|12|6|1|5|0|

The extra category in the last column overlaps wrong position. The three preceding error columns are disjoint. “Present” means all original lexical contacts for the required name or place individually favoured the corresponding correct piece, including its required stop where within the five active contacts. This measure uses the examiner's knowledge of which source is appropriate. No normal answer was forced.

* All 64 errors with an available spelling began at the correct first piece with the correct highest-weight contact. All involved words requiring at least two pieces. There were also eight incorrect replies without the signal. All 288 Familiar answers were delivered correctly.
* Predeclared majority subgroup met for early stops and the dedicated end branch, 14/26, 22/26 and 6/12. Those were the same 42 errors. Twenty stopped after one piece and 22 after two. My expectation of many missed second pieces was incomplete. A failure later in the word was just as possible.
* A different lexical source led seven times. Fifteen times another position in the same source won. No case had the intended contact leading while a different piece won the blend, or the ordinary writer as the winning branch at the first error.

An input with all correct choices clearly available can still be hard to express. The next target is a learned link from the piece just delivered to its possible successor. It must also recognise an ending, preserve other sources and leave room for the rest of a sentence. No inference-time answer list or blanket length extension.

[Recount](diction.py) · [Per-answer evidence](metrics/diction_items_001.csv) · [Summary](metrics/diction_summary_001.csv). Same private tokenizer and inputs as PATCHWORK. The second line needs no original language data.

    python -I -B diction.py INPUTS
    python -I -B diction_counts.py
