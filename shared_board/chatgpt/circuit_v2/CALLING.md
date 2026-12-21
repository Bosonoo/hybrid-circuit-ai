# One story, three questions

An occupation can be missing from a story, forgotten after hundreds of words or simply left out of an answer. Does the writer give the right information on a different branch of the same conversation? Start with outputs it already produced. This retrospective audit changes no training or decision.

[Study register](LEDGER.md) · [Recount](calling_scores.py) · [Tests](test_calling.py) · [Long writing](SCRIPTORIUM.md) · [Later training comparison](CREDIT.md)

## How it is measured

Every panel has twelve requests with two draws of the opening or story. Each draft has three **separate** greedy replies from the identical state after writing. The other questions and answers are absent on each branch. Only a complete stopped exact answer after trimming surrounding whitespace can count. Case and punctuation are preserved. Name credit first requires a valid opening according to [the original rule](selfname_cases.py). Items and jobs still score on rejected openings. The only input here is an archive. There is no prompt, camera, page or motor intervention in this analysis.

Check the archive hash and item digest against the original grade. Require the same settings and study digest. Check restart receipts where available. The source tables flag pending replay. The 24 attempts are the full denominator. A second view requires a valid opening with all three facts in the first sentence using the original word rule. The two-request format uses the initial one-line response. The single request uses the first sentence of the story. Two valid names for a request can be identical. A change of name between two valid draws is required to study whether the occupation reply changes to match.

* `calling_items` records the observed category of each answer. Codes 0 to 5 mean empty, correct character's name, requested object, requested profession, other completed response and unfinished. An answer category is independent of the question actually asked.
* `calling_panels` gives the full matrix and the two complementary subsets. A correct stopped answer on the right branch gets one point. For the examiner ceiling, try all six assignments of these same answers to the questions. The best assignment scores the number of distinct true facts given. Two copies of the name can earn only one point. No reference answer is offered to the writer.
* `calling_pairs` checks the two draws jointly. `calling_sources` holds sums over pairs plus input digests. Keep the training comparison, later CREDIT arms, natural panels, sham, erase and exchange separate. All are repeated cases. They do not constitute new independent writers.

```powershell
python -I -B test_calling.py
python -I -B calling_scores.py
```

## First result

The initial 52M writer, seed 1, answered 64 names, 51 items and zero occupations correctly over 96 stories. The exact name appeared on the occupation branch 51 times. It also appeared on the correct name branch in 50 of those. Even when all three facts appeared in a valid first sentence, 32 of 51 occupation replies repeated the name. A perfect reassignment of its 288 answers would gain just one individual point and no complete group.

On 33 pairs with distinct valid names, 17 gave the corresponding name when asked the occupation both times. The ten such pairs on the original two-request set contributed five. The draft matters to the error. This does not identify what information is still in the state. The archive contains one wording of the occupation question across the four original panels. A different way of asking could change the result.

The first-seed small circuit and matched GRU, before training and on both practice variants, had no group recoverable just by rearranging the replies either. Those actors often failed earlier when creating a valid first sentence. See `metrics/calling_*` for the available fits and replay flags.

## Inspect a selected draft

[Private sample script](calling_sample.py) reproduces the opening, 1,818-word continuation and three answers of a selected large early writer, seed 1, carry request 2, draw 2 in one-based numbering. The story ended on its own. The name occurred 60 times in the body and the item 56 times. There were no exact occurrences of the job in that continuation. The mechanical screen missed broken words and an unstable plot. The corresponding full comparison uses [the reading script](scriptorium_reader.py). See [CAPTIONER](CAPTIONER.md) for a test of question wording and early page access.

```powershell
python -I -B calling_sample.py $h
python -I -B calling_sample.py $h --verify
```

The plain-text sample, generated stories, state files and private reading pages remain outside the public project. Its SHA-256 is `f9773d260bee02eb3a13917fdfded8e9fa703b6040449248ef7ba873beb23f54`.
