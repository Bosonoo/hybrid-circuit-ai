# NARROWCAST • the shape of a wrong answer

What replaced normal conversation after long practice on routes? [Registration](LEDGER.md) · [counts](metrics/narrowcast_counts_001.csv) · [receipts](metrics/narrowcast_receipts_001.csv). This offline replay reads the actual pieces the original writer emitted or suppressed. No candidate selection or new model use. Separate 300 requests for an answer from 84 requests for silence in 192 earlier visits per seed. The same visits are used repeatedly.

## The initial prediction failed

I expected ≥90% of incorrect replies to positive requests to start with either immediate stop or one of the 23 station letters on all three Open fits, and ≤10% on the parents. The three fits gave 239/300, 233/300 and 300/300. The parents gave 148/214, 63/192 and 163/217. Many whole words happen to start with a station token. This test is a poor marker of behaving like a route solver. The stricter count below is retrospective. Keep the original mark failed.

## An observation about whole replies

|Pretrained Open|No reply|Just one station letter and stop|Any other answer|Different emitted pieces excluding station letters and stop|
|---|---:|---:|---:|---:|
|1 before|0|0|300|169|
|1 after|235|4|61|22|
|2 before|0|0|300|168|
|2 after|134|95|71|8|
|3 before|0|0|300|156|
|3 after|132|168|0|0|

The earlier writers started a word with a station letter frequently. None gave one as their entire answer. After 32,000 updates on the narrow course all three have a much smaller spoken repertoire on the same ordinary requests. These items do not ask for a train destination. This finding is about behaviour on those requests only. For example, the first writer can still emit many different pieces in a failed story. There is no evidence here that all knowledge of English has disappeared from its weights.

## Checks

Include the original, later releases and duration or rehearsal controls as their exams finish. NARROWCAST reads both repeated exams, requires identical proofs and hashes of the actual private replies, separates upper-case station tokens from all other pieces, distinguishes an initial letter from a one-letter response with an actual stop, and checks every ordinary length and termination flag. Counts of first or later include only requests with a nonempty goal. Cancellations in the story test are a different panel. Same model identifiers can recur in several records. Parents are not additional independent seeds.

```
python -I -B test_narrowcast.py
python -I -B narrowcast.py INPUTS TRIALS
python -I -B test_narrowcast.py public
```

The public test checks corrupted and very short tapes, recombines correct, wrong, first and later replies and checks the original prediction from public counts. Only numeric results and hashes leave the private data volume. No new data, charge or device access.
