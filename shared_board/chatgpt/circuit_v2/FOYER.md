# FOYER • does the request lose too much detail before the writer begins?

## Decision before fitting

[LIBRETTO](LIBRETTO.md) first found an observer trained on simple word counts could identify many more of the requested problems than the same type of observer using the writer's live reply signal. Giving the writer more of that existing signal in [STAGECALL](STAGECALL.md) had little benefit on the first start. A longer-lived mixture of the **same** lexical contacts may help. It might also lose the effect of “not” or “instead”. The old request memory and causal ordered processing will stay active.

Add 128 changing values to the end of the existing goal component of one continuously evolving 52M author. In the same tick, use the 128 real contact drives already produced by the writer as an owner word piece arrives. For a valid owner piece set

    value ← (1 − rate) value + rate tanh(front)

Zero this new trace at the beginning of a new request or an actual reset only. Hold on the response and on pauses. Do not erase the other memories. Couple the trace to layer 12 while producing the answer through the same neutral-initialised 128 to 640 projection and scale as STAGECALL. Normalise the retained evidence before the projection. Keep the established stop and ranking. The sender sees no task class, question index, candidate need, correct word, external tool readout, future input or text lookup. There is no ridge model or observer fitting in this experiment. This current can keep influencing the writer while it decides how to start and finish.

### One controlled change

1. **Fast** updates halfway to each new piece. **Slow** moves 1/64 of the way, giving weights much closer to even over a short request. Fit both. Both have 52,713,110 total parameters, 4,734,929 adjustable and 28,325 values in the writer state, plus the existing bank and current subject. No difference in exposure or optimised parameters. Run each fitted writer with this connection disconnected too. Verify exact original logits and inherited state under neutral coupling, expected evolution of the additional values and agreement across saved chunks, finite gradients, no lookahead, reset and hold. Require nonzero movement of the trained connection. Verify the live one-tick graph against a direct call with activity in the new trace. No teacher in any scored reply.
2. Keep all six STAGECALL courses and labels paired. Seeds 1, 2 and 3 begin from the same KEYSTONE Before as in that experiment. Exact practice receipts, same optimiser and stream order as STAGECALL. 640 updates of eight whole conversations, padded to the next 32 pieces up to 384. Adam .0001 for the earlier writer and .0003 for relay and inlets, norm clip 1, 24 steps of warmup, cosine to one tenth. Preserve the entire history gradient. Retain ordinary chat and prior tasks. Verify the step 100 restart through step 110. No panel selection by result.
3. Keep the PROMPTBOOK tasks, checks and earlier KEYSTONE exams including the 12 withheld uses. In each start require Slow to beat Fast by ≥6 whole account successes out of 72, at least one of new wording or opposite instruction groups to improve, and the cut to cost ≥4 groups. Require the same absolute and retention gates as STAGECALL. Also require at least four more correct individual needs in each held wording than Fast and no fewer complete reversed pairs. Report damaging changes including any loss of permission, restricted proposals and lost earlier answers. A gain only on picking the topic does not qualify. The reader that sees lesson labels stays out. Require new tests for meaningful transfer and for the complete simulator before adoption.
4. Local only. CPU and GPU numerical tests, one hour per fit and one per variant per exam direction. Stop above 6.5 GiB peak GPU allocation, at the existing thermal boundary, or below 17 GiB free. Max 2.5 GiB new study files. No charge. Repeat each exam in a separate process in reverse order, compare all turns and state hashes. First start is a development comparison. Retain failed starts.

I predict stronger transfer to a simple description under Slow with more errors on changed instructions. If retaining the unselected alternatives hurts, the next distinction is **which evidence survives**, a separate question from how long a trace lasts.

## First start • development only

Both 640-update courses replayed through step 110 and the four evaluations reproduced, 864 question branches plus the earlier conversations. Of 192 positive requests, Fast gave 24 complete strict story and follow-up responses, or 17 disconnected. Slow gave 26 (3/72 short cues, 14/72 reworded, 9/48 when both options were named), or 16 disconnected. Against Fast, Slow repaired four and spoiled two overall. Against its own cut it repaired 12 and spoiled two. Complete sets of three in both single-purpose formulations were **zero** with both clocks. Of 24 reordered pairs, Fast completed zero and Slow one. The cuts completed one and zero respectively. [Comparison](metrics/foyer_changes_001.csv) · [decisions](metrics/foyer_gates_001.csv).

The 24 withdrawals were all respected. The slow author still made three restricted proposals. On the separate older set it gave 48/48 ordinary chat answers and 40/48 earlier completions, but 0/48 new purposes solved. Automatic checks only. Slower accumulation alone missed the criterion. Preserve starts two and three. [FIRSTBAR](FIRSTBAR.md) will ask when the trace already favours one possible story over another.

## Replay and read actual replies

In the original deterministic GPU environment, H is the private study root, P the original v2inlet27 directory. Requires the parent receipts, tokenizer, course and original author as in STAGECALL. Use a working copy keeping all earlier studies. Run one start as below, then repeat with 2 and 3. One process per command. The cuts run alongside each intact reader. A second report after fitting supports interrupted work.

```
python -I -B test_foyer.py
python -I -B foyer_train.py H P check 1
python -I -B foyer_train.py H P pre 1/fast 1/slow
python -I -B foyer_train.py H P fit 1/fast 1/slow
python -I -B foyer_report.py H
python -I -B foyer_read.py H P exam 1/fast 1/slow
python -I -B foyer_read.py H P repeat 1/fast 1/slow
python -I -B foyer_report.py H
python -I -B foyer_counts.py
python -I -B foyer_viewer.py H 1
python -I -B test_foyer_viewer.py H FILENAME
```

Counts runs from shared numerical tables alone. The reader requires the original synthetic generations on the private drive. Use its printed filename, including its digest, for FILENAME. Add completed starts as separate arguments to the reader to include them. It shows one account with two or three alternative requests and the follow-up to each. Automated decisions remain hidden until requested. The reader test reconstructs every turn, verifies the file digest and exercises the controls offline with Node and a simulated page. No generated answers go back to the author.
