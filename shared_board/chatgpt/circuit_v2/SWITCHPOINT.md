# SWITCHPOINT • does saying the answer change the next decision?

The [CARRIAGE](CARRIAGE.md) teaching test takes a route, names the person at the destination, then asks for a story with that person. The first After comparison produced the *same helper output* on all 48 changes to the preceding station in each question format. The matched Before version changed 34 times on one form and 24 times on the other. Similar overall scores can hide that contrast. Keep all CARRIAGE scores and requirements unchanged.

## Measurement

Each of three 52M Before and After fits has two existing panels, each with 12 quartets of paired journey and name assignment changes, on the independent journeys only. The prompts in the known panel resemble practice but the pairings and journeys are held. The novel panel changes wording and pairs. Within each original history, supply either the correct station and stop, or the other station and stop. Both have a single station piece. This is an examiner intervention into the circuit's history. It confers no credit for solving the route. Require the unchanged parent prompt, state fingerprint, and exact generated helper records from both original branches before comparison. The user questions, permitted vocabulary and 12-piece limit are the original ones. No user facts change.

Freeze just after the route answer including stop. Freeze again after the ensuing user question, before the assistant start. In each snapshot replace just one group of live voltages with its counterpart from the opposite assignment of the **spoken station**. Process the remaining inputs normally. All history, including the correct-person target used for reporting, belongs to the recipient. The intervention happens independently in both directions. Use the following groups.

* Layers 1–4, 5–8, 9–12 and all twelve together, including the recurrent voltages and the one-tick lag in each.
* The circuit's writing trace, including the active side and power.
* Other memory together, comprising the mutable links, rolling record and request trace.
* No change and all states. Check both against reproductions of the two supplied replies including every subsequent output, logit distribution and score. Rebuild from a new process with branch order reversed.

The two apparently competing helpers are scored again by exact candidate likelihood including stop on the complete 4,096-way softmax in double precision. Evaluate the candidate's subsequent pieces on a different cloned state. Never provide these pieces to spontaneous answer generation. Define the gap as log probability of the original person's canonical spelling minus log probability of the alternative. The reported odds measure is the difference in **log** odds between receiving the two station replies. For a partial donor exchange the effect is measured from the recipient towards the donor with the same sign convention. Positive means closer to preferring the person at the donor station. Also measure total variation of first-piece distributions, unnormalised state distance and distance divided by mean state magnitude. All such diagnostics are distinct from producing a correct name.

Judge evidence for a signal by median difference in log odds >0.25 and positive direction on ≥32/48. Judge an effective carrier by a different output matching the donor's answer **and** the person at the donor station on ≥24/48, in each direction. Require all seeds and both forms for transfer. A changed answer alone can be wrong for both histories. The earlier station sometimes conflicts with the generated history. Partial exchanges can be off the familiar state distribution and multiple pathways can compensate for one another. Do not infer sole causation or general conversational ability. The controls are identical 52M networks before and after a different prior education with the same final 1,024-step lesson. No new fit, GRU comparison or expense.

## Replay

Start with fully checked CARRIAGE files for each pair and set the same local variables as there. The operator uses CUDA for the observed comparisons. The tests and rescoring need only local files and CPU. No model, transcript or raw assignment text is exported by the scorer.

```
python -I -B test_switchpoint.py
python -I -B switchpoint.py INPUTS TRIALS 2 before
python -I -B switchpoint.py INPUTS TRIALS 2 after
python -I -B switchpoint_scores.py TRIALS
python -I -B switchpoint_scores.py test
```

The first test uses synthetic tensors and mocked logits with unequal spelling lengths. Repeat the middle two commands for 1 and 3. The scorer checks both readings against the parent and compares stored controls with the published CARRIAGE outcomes. The final test uses just the numeric and fingerprint tables.

## Following the station through the writing trace

In [TRACELEVEL](tracelevel.py), replay one complete station reply from a blank owner question and a nonempty one, then read the next owner marker. Verify the actual stored differences against the SWITCHPOINT pairs. Same 12 contrasts in both orders of training, plus the full set of 253 station pairs. Distance means Euclidean distance between 640 returned currents, **not** an answer probability. Relative distance divides by the mean length of the two currents. A smaller cosine distance means that even after length is removed their directions are more similar.

|CARRIAGE seed|Order|Median separation at next owner turn|Relative|Cosine distance|All 253 separation|
|---|---|---:|---:|---:|---:|
|1|Before|4.387|0.327|0.05244|3.942|
|1|After|0.1397|0.0334|0.000362|0.1222|
|2|Before|3.735|0.248|0.03076|3.683|
|2|After|0.05487|0.0254|0.000154|0.05648|
|3|Before|0.22772|0.0334|0.000516|0.21592|
|3|After|0.08414|0.0345|0.000105|0.07758|

Both adapted parents have smaller contrasts already at input and deposit. Scaling alone would leave cosine distance unchanged. The association with weak use of the preceding station in [SWITCHPOINT](metrics/switchpoint_items_001.csv) needs a causal test. [PENSTOCK](PENSTOCK.md) tests both aligned and disrupted changes. This result cannot assign responsibility to the trace alone. Run after the matching SWITCHPOINT exams in the CARRIAGE environment.

    python -I -B tracelevel.py INPUTS TRIALS 1/before 1/after 2/before 2/after
    python -I -B tracelevel.py test

## The three independent pairs after the final restart

Both endpoint groups received exactly the same short assignment lesson. Before began from the earlier writer and After from the writer with 32,000 steps of route practice. The branch starts with a *supplied* station and the experimenter exchanges only the history of the model's own writing, before the next question. Give credit for switching to the donor's name only when that name is right for its station. Each cell shows transfers in the two directions out of 48 opportunities each.

|Seed|Before familiar|Before changed|After familiar|After changed|
|---:|---:|---:|---:|---:|
|1|26 and 24|17 and 22|2 and 2|0 and 1|
|2|30 and 28|20 and 21|0 and 0|0 and 0|
|3|0 and 1|1 and 0|0 and 0|0 and 0|

Swapping the same state after the question changed at most one answer correctly in each cell and direction. The early history carried a useful signal for two Before writers on familiar examples. Seed 3 already failed *before* the long course, so there is no uniform loss to explain by training. Giving the actual station to After, with the entire state intact, got both opposite replies right on 2, 0 and 0 familiar pairs, out of 48, and no unfamiliar pairs. The diagnostic cannot show where the other 46 to 48 pairs fail upstream or downstream. All six results replayed. [Counts and effects](metrics/switchpoint_scores_001.csv) · [stronger trace control](PENSTOCK.md) · [training comparison](MIDLINE.md).

Updated with TRACELEVEL 3. The third pair is an informative exception. The gap at the next owner marker fell 0.22772 → 0.08414, but after normalising by current amplitude the value rose slightly from 0.0334 to 0.0345. The raw distinction was already weak in this seed's Before writer, as was the effect of switching it. At the later reply marker the third seed actually gained separation (0.0583 → 0.2723). A single small gap does not localise the entire failure. [All layers of this diagnostic](metrics/tracelevel_stats_001.csv).
