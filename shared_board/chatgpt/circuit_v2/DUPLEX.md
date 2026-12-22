# Whose words answer this question?

AUTHORSDESK identified a concrete error. A writer could recover the protagonist from the first screen of its own manuscript. When asked for the requested object it could give that very same name. A visit to a relevant document can still produce the wrong kind of evidence.

## Test

Start with two statements in identical formats, each naming a person, an occupation and an object. Exchange the values between the initial owner pane and the document in a second history. Ask six questions on copies of each state. To complete a pair all twelve answers must be right through the stop. The examiner knows the answers. The reader sees the two ordered inputs followed by one question at a time. No list of alternatives, question class, target location or answer prefix.

Each surface refreshes a fixed half of a 32 × 192 bank. The first 16 words in the other half survive. The two halves share a learned five-word key maker and a single read over all 32 positions. Each row contains 32 learned key currents and ten sets of 16 fixed signed spelling currents for the actual tokens and stop. We replace one position signal with +1 on an occupied request word and −1 on an occupied page word. Compare leaving the position signal alone, giving each pair an independent random sign, reversing the two signs after fitting and setting the marker to zero. Word order, slot allocation, display calibration, tokenisation, vocabulary, stop, answer length cap, update on presentation and source to surface mapping are supplied. Input uses INSET's calibrated character convention. There is no physical lookup, actuation or language generation by the writer here.

The frozen writer contributes its embedding and vocabulary. We train 15,956 coefficients in the local reader. The separate 16,116 coefficient GRU contact uses the same five observations and the same small circuit inputs. The local reader is also run on the large writer and on the small GRU writer's inputs. Those change representation and history. There is no size-matched 52M GRU in this comparison.

## Frozen criteria

See the [ledger](LEDGER.md) on 22 December at 09:23, 09:27, 09:31 and 09:33 UTC. Seed 1, 2 and 3 each have 768 opposing practice pairs shown four times. Every update has four pairs × two histories × six target spellings. Adam rate 0.003 for 768 updates, gradient norm cap 1, mean square on non-padding answer currents including stop. Fixed salt 6317432. [Cases](duplex_cases.py), [transition](duplex_cell.py), [order and scoring](duplex_run.py), [revised cases](duplexr_cases.py) and [revision](duplexr_run.py) pin the inputs, initial values and parents.

A word needs an unambiguous lead over the full vocabulary of more than 0.000001 at every scored position. No post-selection among plausible names. Per panel require 36/64 complete pairs in ordinary frames or 24/64 with changed questions, accounts or both. Every role needs at least 80% of 128 answers. Each tally must beat both untreated and random controls by at least 12 complete pairs. Swapping polarity must transfer at least half the initially correct answers. Longer and stylistically distinct accounts are stress tests. DUPLEXR keeps all ordinary criteria and adds a blind panel with a further 12-pair improvement over the original. Only teaching diversity changes. Questions alone, statements alone and both are crossed at the same exposure to examples and answers. Actual input lengths differ. Every original comparison is replayed against its receipt.

## First restarted large writer embedding

Original complete pairs were 64 ordinary, 9 different questions, 4 different accounts and zero changing both. The untreated and random controls got zero ordinary pairs. All 768 originally correct ordinary words followed the polarity swap. A distinctively worded owner line made 64 pairs possible even without the marker. Language style can give away the source.

More varied teaching gave 64, 53, 35 and 26 respectively. The fresh blind test improved from 4 to 10 pairs. There were 535 correct blind words of 768 and 452 tracked the exchange. The regular test passed. Changed accounts missed the page object requirement at 101/128. On the blind panel even with new lessons the two job scores were 61 and 68. Neither version passed the full test. Both retained zero complete long pairs. No claim of general role comprehension or unaided rereading.

See [original summaries](metrics/duplex_summary_01.csv), [revised summaries](metrics/duplexr_summary_01.csv) and matching work and pair tables in metrics. Repeated frames, six questions per state, both manifestations of each pair, seed reruns and comparisons of the same fit share evidence.

## Reproduce on private fixtures

Run in this directory. `$h` is the external research root with the verified SCRIPTORIUM parents. Change the family to `barebriefbase` or `bareequalres` and seed to 2 or 3 as applicable. For the matched reader use `barebriefbase` and `gru`. Scores are generated from receipts and numeric counts. No source pages or weights are published.

```powershell
& $py -I -B test_duplex.py
& $py -I -B test_duplexr.py
& $py -I -B -u duplex_run.py $h onceballadlarge 1 local
& $py -I -B -u duplex_run.py $h onceballadlarge 1 local --restart
& $py -I -B -u duplexr_run.py $h onceballadlarge 1 local
& $py -I -B -u duplexr_run.py $h onceballadlarge 1 local --restart
& $py -I -B duplex_scores.py
& $py -I -B duplexr_scores.py
```

## All original fits and the first ten revisions

Independent restarts verified all twelve original fits. Counts below are complete pairs out of 64 when the question and both accounts change. No original or revised fit has passed the full test. All have zero on longer inputs. The two smaller comparison types change different components.

|Writer / key computation|Original seeds 1 / 2 / 3|Revised seeds 1 / 2 / 3|Revised blind panel|
|---|---|---|---|
|52M / local|0 / 0 / 3|26 / 9 / 25|10 / 5 / 12|
|Small / local|4 / 3 / 9|29 / 12 / 31|11 / 6 / 9|
|Small / GRU|0 / 3 / 3|3 / 13 / pending|12 / 8 / pending|
|GRU / local|12 / 7 / 11|21 / 19 / pending|11 / 8 / pending|

The increased variety helped on the crossed condition in the first ten matches. The separate blind cases remain far below the standard and on 52M seed 2 ordinary pairs regressed from 64 to 53. Do not substitute better training scores for that result.
