# A current for spelling the answer • KNOTWORK

[Earlier reasoning test](TOWLINE.md) · [Lessons](knotwork_cases.py) · [Currents](knotwork_cell.py) · [Training](knotwork_run.py) · [Scoring](knotwork_scores.py)

The owner asks about a flood. Two people have different warning devices. Only one device works. Swap their equipment and the person who can help changes. Switch which device works and the way to warn the village changes too. Could a circuit find the person, device and consequence, then **spell** each answer in the same word pieces as the 52M writer?

The small mechanism learned to do this with known question forms. Wording remains brittle. This test has **no 52M writer**. No experimental answer has been handed to the story author.

## Three independent training seeds

Each form starts with 24 groups of four worlds. Each has three questions. The same four worlds use the same words. A group requires all twelve exact spellings and stops, with no ties. All methods saw the same 2,160 practice targets per fit. All test pairings of jobs and devices were withheld. The words themselves occurred during practice. Several forms and worlds recur between panels. Counts run in seed order.

| Reading | 1 | 2 | 3 |
|---|---:|---:|---:|
| Recent question, familiar exact replies / 288 | 285 | 288 | 284 |
| Recent question, familiar complete groups / 24 | 22 | 24 | 21 |
| Same after swapping the stored links, scored against donor / 24 | 22 | 24 | 22 |
| Remove the second step, familiar complete groups | 0 | 0 | 0 |
| Same words pooled, misassigned training, or GRU, familiar complete groups | 0 | 0 | 0 |
| Uniform question, familiar complete groups | 20 | 19 | 13 |
| Change the question only, uniform → recent | 18 → 8 | 13 → 12 | 10 → 8 |
| Change question and facts wording, uniform → recent | 0 → 8 | 3 → 6 | 4 → 8 |
| Both changed, recent exact replies / 288 | 249 | 243 | 252 |
| New explicit request with profession, item or result at the end | 7 | 6 | 1 |
| New explicit request with job, tool or signal at the front | 0 | 6 | 1 |
| Indirect wording about making money, safety and what people notice | 0 | 0 | 0 |

The first prediction on question wording was wrong on all three seeds. Weighting the recent words more heavily was supposed to gain four groups per fit. On the isolated question change it **lost** ten, one and two. We predicted 16 familiar groups with uniform contacts, missed by seed three. We expected fewer than eight on indirect questions and got none. Every version failed the new-language bar of 16 complete groups per transfer panel. Both cleared the narrower threshold to try coupling to the author. Each needed at least 80% exact familiar responses and at least 15 percentage points above its own misassigned training control. The recency controls for wrong training achieved 176, 181 and 172 of 288.

### What the second pass did

The familiar device stayed at 96, 96 and 93 correct out of 96 with or without a second pass. The occupation changed from 0, 0 and 3 without it to 96, 96 and 95 with it. In the matched-parameter GRU those occupations scored 3, 17 and 26. Unlike the GRU, the electrical reader has a purpose-built matrix of simultaneous word occurrences. The comparison matches practice and roughly matches coefficients. The large difference in state and the known spelling contacts matter. There is no claim of general superiority.

## Electrical and hand-built parts

* Start with all 131 practice word contacts, prompts and responses together. Lowercase and split alphabetic runs by punctuation. An unseen word has no active row. A word contributes once per sentence. Update the symmetric link bank by the outer product of that sentence's activity, capped at 16. Retain ordinary presence. Ignore diagonal links during the two bounded passes. The second passes through a learned relay at each word. A learned mixture selects among eight paths at each depth and spreads current to other words.
* For the new question weighting, carry the last activity for every known word. Multiply the whole trace by 0.88 on each known input word and raise the current word to one. For the question contact add 0.1 times ordinary presence, then match its total magnitude to ordinary presence. No extra task, answer category, list of allowed completions for this problem or question boundary. Only the query changes. Opposite working-device swaps leave the receiving question intact.
* The spelling prior is substantial. Each known contact has fixed connections to the author's ordinary encoding of its spelling and a stop, up to five pieces here. Assign word mass with softmax. Add twenty times the mass supporting each next piece, retaining only contacts consistent with the **previously emitted** pieces. An unpowered output has zero added current. Use all 4,096 outputs and let the generated prefix determine the rest, at most 12 steps. Only 175 different outputs have wires in this small exercise. Unpowered pieces participate in the denominator but are unlikely to win here. No invalid spelling, tie or missing stop was measured, making the semantic choice the challenge. This cannot demonstrate spelling outside the fixed inventory or knowing when to end a paragraph.
* Practice uses ordinary next-piece supervision with true previous pieces, averaged per reply. The compact normaliser includes every unpowered output and was checked with its derivatives against full cross-entropy. No role labels. Each arm ran 360 Adam updates, rate 0.02, batch 24, clipping at one, four sweeps. Electrical weights 21,353 vs GRU 21,619. The electrical bank has 17,292 floats including presence, plus 131 for recency and a pending sentence. GRU hidden width 34. Both have the same spelling connections. Current measurements separate known lexical wiring from learned weights.
* Replayed each actor in a fresh process with reversed batch order. Compared the word-by-word update and batched state on practice examples. Raw per-case numerical predictions and weights stay local. Public tables include coded emitted spellings, learned peak, exactness, ties, stops, all steps, fit receipts, per-question scores, swaps and controls. The public checker originally read negative differences as strings. Recounted after correcting that reader, with unchanged model evidence.

## Reproduce

Use the isolated local CPU environment with the verified 4,088-entry author tokenizer, eight reserved channels and the dependencies in [the command guide](COMMANDS.md). Set `H` and `CIRCUIT_V2_HOME` to the same local data root. For each invocation use the CPU environment with the project dependency path as in the training log. The public test has no such dependency.

```sh
for P in check fit replay
do
  python -I -B -u knotwork_run.py "$H" "$P" 1 2 3 || exit 1
done
python -I -B knotwork_scores.py
python -I -B test_knotwork_public.py --public
```

[Fit receipts](metrics/knotwork_fits_01.csv) · [Results](metrics/knotwork_totals_01.csv) · [Decisions](metrics/knotwork_gates_01.csv). The item and update tables are split into numbered parts. Read all parts. No cloud spend for this test.
