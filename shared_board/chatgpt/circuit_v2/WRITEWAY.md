# One ordered contact for the writer and its desk

[Registration](LEDGER.md) · [V2.5](V2_5.md) · [Examples, split and pass marks](writeway_cases.py) · [Circuit](writeway_cell.py) · [Fit and replays](writeway_run.py) · [Exporter](writeway_scores.py) · [Public check](test_writeway_public.py)

## Why a contact was missing

The open SCRIPTORIUM writer retains 128 request voltages. Its original decision about where to act used only the set of pieces in a request. Swapping two destinations leaves the set unchanged. If a message tells the model to use the draft and exclude the chat, reversing the two names requires the opposite choice. Changing the hand cannot recover that information.

For the first V2.5 change, connect those actual 128 values through 32 bounded units to the existing three destination levels, adding 4,227 coefficients. Keep the final projection zero before learning. The writer processes each owner line once. The new contact receives its current state after the start of the reply, without sampling the reply or looking at a correct answer. Retain the original output contacts and the 0.65 confidence threshold. Otherwise stay still. The original and disconnected levels must agree for every message. On fresh lines verify the 128 currents and delayed inputs against the complete writer forward pass, tolerance 0.00001. This checks factoring the exact request update for training. The previous message ends with an empty assistant turn. No artificial clearing between owner messages.

The common course has 512 Adam updates at 0.0015, gradient norm clipped at 1, one CPU thread, 54 messages per update, equal class counts. It adds six older practice messages to each varied [DRAFTROOMR](DRAFTROOMR.md) batch. The three versions use the ordered trace, the same trace on sorted pieces, or the trace from a different practice slot. The latter receives natural test currents. Sorting and shuffling are controls. A shuffled slot can carry a similar message or the same class. All use supervised destinations. No hidden destination or word order label at evaluation. The GRU writer also carries the same request circuit. This compares writer inputs and shared mechanisms, with no 52M GRU or claim of a recurrent advantage. The [separate destination fit](DRAFTROOMR.md) had prior specialised practice and a different contact. Its results do not transfer automatically.

## First three seed-one fits

| Writer | New from blank /16 | After history /16 | Old explicit /96 | Implied /8 | Old requests /10 | Openings /12 | New unsafe stops, wrong fields on old 432 | Old 432 before to after |
|---|---|---|---|---|---|---|---|---|
| 52M | 4 | 2 | 0 | 4 | 9 | 10 | 14, 32 | 195 to 249 |
| Small | 0 | 0 | 0 | 6 | 10 | 10 | 26, 37 | 195 to 240 |
| Small GRU | 0 | 0 | 0 | 6 | 10 | 7 | 47, 45 | 195 to 212 |

Each row reproduced from a new process. All fresh parity differences were zero. All three original, sorted and shuffled controls got zero fresh triples both before and after an earlier message. For the large actor, all 48 new messages were read correctly. On opposite requests, the original output levels were identical in 16 of 16 pairs. After the new contact they were identical in zero. **Distinguishable inputs were insufficient for reliable decisions.** The large actor chose 32 of 48 correctly from blank and just 24 after an earlier request, against 26 without the new contact in each case. At blank it repaired eleven and broke five. After history it repaired seven and broke nine. Old role practice improved in total while causing new hazards.

The expectation of a small fresh gain held on the first large actor only. The new contact missed every complete set of the older explicit tests in all three initial fits. This is a worse transfer failure than expected. The exposure and performance criteria remain unchanged. Proposals across the four new views included 58, 42 and 52 wrong destinations or responses to a stop. They repeat the same 48 distinct requests over the two histories and two layouts. These are proposals, with no credit or cost attributed to hand execution. **Do not promote.** The remaining fits were queued at this cutoff.

## Evidence

The 958 presentations per fit comprise four readings of 48 new messages, 288 old explicit lines, 24 implied ones, ten editor and twelve opening requests, and 432 earlier role trials. Count an instruction triple only when all three messages were read exactly and both actions and the stop were right. The confidence cut may choose idle on a weak signal, so count active successes alongside stops. Grade every paired regression. Require both histories, both layouts, earlier skills and a control margin. The table of checks identifies distinct messages, orders, surrounding screens and previous states by digest. Calibrated marked 68-character raster line, inherited subword port, known application geometry. No raw desktop, keyboard or live mouse. No reading of arbitrary fonts. Development results only. USD 0.

Using the project interpreter, set `$h` to the private data root. Repeat for all three seeds with `onceballadlarge`, `barebriefbase` and `bareequalres`. The training step saves all three output contacts outside Git. Evaluation reloads the private contacts. The restart command independently recomputes the results and compares the entire record, including probabilities, checks and hashes.

```powershell
& $py -I -B writeway_run.py $h onceballadlarge 1 test
& $py -I -B writeway_run.py $h onceballadlarge 1 all
& $py -I -B writeway_run.py $h onceballadlarge 1 restart
& $py -I -B writeway_scores.py
& $py -I -B test_writeway_public.py --public
```

The last command needs only standard Python and the CSVs. [Fit receipts](metrics/writeway_fit_01.csv) · [Losses](metrics/writeway_loss_01.csv) · [Parity](metrics/writeway_parity_01.csv) · [Presentations](metrics/writeway_presentations_01.csv) · [Actions](metrics/writeway_actions_01.csv) · [Scores](metrics/writeway_summary_01.csv) · [Decisions](metrics/writeway_decision_01.csv). Use every numbered shard for a recount.

### Complete comparison after all nine process replays

Cells separate seeds one, two and three. The first table above includes only seed one. These measurements use the last request contact, before the revision. Old role choices started at 195/432 on all writers.

| Writer | New triples from blank /16 | After unrelated owner history /16 | Earlier /96 | Inferred /8 | Old roles /432 | Former stops activated | New opposite fields |
|---|---|---|---|---|---|---|---|
| 52M | 4, 0, 0 | 2, 0, 0 | 0, 0, 0 | 4, 4, 3 | 249, 220, 248 | 14, 11, 20 | 32, 21, 24 |
| Small | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 6, 6, 6 | 240, 246, 280 | 26, 16, 16 | 37, 42, 63 |
| GRU writer | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 6, 7, 5 | 212, 250, 225 | 47, 21, 41 | 45, 33, 55 |

The first seed's narrow advantage failed to replicate. Each of the other eight got zero first-panel triples and zero after an unrelated earlier request. All nine added stop violations and wrong-field choices. The expected interference did appear. The 96 earlier sets are more important than the apparent gain in pooled role accuracy, because the complementary instruction and its stop all have to work in the same model. The standalone routing contact had much more specialised preparation. See [the same-size temporal revision](WRITEWAYR.md) for the narrower test of timing.
