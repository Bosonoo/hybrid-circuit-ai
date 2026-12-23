# CLEARTURN • how the wrong name escaped into a reply

[Checkpoint](LIFECASE.md) · [Visit](SAMEWINDOW.md) · [Original attempt](clearturn_run.py) · [Correction](clearturn_shift.py) · [Scores](clearturn_scores.py) · [Public test](test_clearturn_public.py)

The writer chose a character's name while writing a short story. Later the owner asked it to say OK. The desk returned the character's name. In this case the writer itself could already give the requested answer.

## What the experiment changed

Freeze each original desk. Save the state at the last request of the acknowledgement visit and at two points of the clerk story. Ask the live question and branch to two ways each of asking for OK, a small sum and silence. In the story, also ask two new questions about the name. This makes 25 requests across three starting points on **two** visits, including six silence checks. The questions recur across points. These are paired diagnostic observations on development cases.

Leave the writer, routing, sight, remembered words, stop test and hand unchanged. Compare the author alone, the full readout, an instrumented sham, and dropping only the extra spelling contribution on the first output piece, subsequent pieces, or both. None of the instruments supplies the intended answer. Keep paths and states fixed across the six readings. When the desk requests a look it must navigate to Files and read the simulated display first. The extra branches assess what it might say. Only the original visit records delivery. A wrong destination can still prevent an otherwise good answer.

## First seed

| Frozen writer | Original OK fixed with both off | New OK after story before → after out of 4 | Correct name probes out of 5, before → after | Six sum probes correct before → after | New losses |
|---|---:|---:|---:|---:|---:|
| Small circuit | 1/1 | 2 → 2 | 4 → 4 | 0 → 0 | 0 |
| 52M circuit | 1/1 | 4 → 4 | 4 → 4 | 0 → 0 | 0 |
| Small GRU | 1/1 | 0 → 0 | 5 → 5 | 0 → 0 | 0 |

* The two circuits substituted the character without requesting a fresh view. The GRU went to look first. All three isolated authors had OK ready. Removing the first or later contribution individually repaired zero cases. Removing both repaired exactly one per author. The sham matched, including the choice, and all three replayed. No stop was misrouted on these six requests per author.
* We predicted a damaged name or other answer when all spelling was muted. We saw none here. The prespecified bar was at least two additional restored acknowledgements out of four reworded post-story requests on **each** electrical fit. No fit qualified. For the large author all four already worked, so this small test could not have met that bar. For the other two, the author itself also missed the remaining rewordings. Do not infer a need for permanent suppression.
* On the live small author's question about the name, it preferred silence. The underlying answer alone was right. Removing the extra spelling did nothing for a declined turn. On the sums even the isolated authors failed all six per fit. Improving the choice to speak cannot supply missing arithmetic.

The first 25 small requests are retained with `valid=0`. The first instrument missed an already bound method on later steps. The corrected code wraps both couplings, tests each with an enabled field, compares the overlapping unaltered results and requires reverse-order replay in a fresh process. An initial GRU pilot admission stopped at the local disk check before collecting data. It resumed under the same settings. There is no new fit. More seeds are required for a decision. These visits use calibrated glyphs, marked surfaces and a staged controller. No real desktop input or charge.

## Repeat

Use the local private LIFECASE packs that passed SAMEWINDOW comparison. Set `H` as in [LIFECASE](LIFECASE.md). Substitute the family and seed. The first failed instrumentation ran only for `barebriefbase` seed one with `clearturn_run.py`, before the corrected commands.

```sh
A=barebriefbase
I=1
for P in check pilot run replay
do
  python -I -B -u clearturn_shift.py "$H" "$A" "$I" "$P" || exit 1
done
python -I -B -u clearturn_scores.py
python -I -B test_clearturn_public.py --public
```

[Inputs and replay receipts](metrics/clearturn_packets.csv) · [All coded outputs](metrics/clearturn_words.csv) · [Matched changes](metrics/clearturn_changes.csv) · [Decisions](metrics/clearturn_decisions.csv). No private output strings or live state in these tables.
