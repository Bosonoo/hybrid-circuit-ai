# BUCKLE • can a verb influence the next few contacts?

[PIVOT](PIVOT.md) and [WICKET](WICKET.md) left most cases with two opposite choices unresolved even after training a nonlinear read on the last 32 fast values. The learned read could miss which verb occurred near which ordinal. Test that timing hypothesis in a continuous current, with no explicit word boundaries or rules. This is a circuit experiment on selecting one of two retained proposals, separate from actual storytelling and device permission.

### Freeze before fitting

* Use the **same** three frozen 52M surfaces, Full writing rules and two 128-value sums. Keep all 288 prior values. Add eight real values in four slow/fast pairs and 1,042 trainable coefficients. Every new piece x enters two learned four-dimensional projections a and b with bias and tanh. First form p from the previous fast value f and this piece. Then advance f ← .65 f + .35 a and s ← .96 s + p. Silence holds both. A real clear drops all prior contributions before the current piece. Read logits are the original two plus Ws + bias, initially exactly unchanged. Learn only the new path.
* Compare **Sum** with p = (f+b)/2, **Now** with p = a b, and **Bind** with p = f b, componentwise. Sum has nonlinear processing of pieces and ordering through fading. Now computes the same product without letting the prior piece interact with the current one. Keep its fast state for timing parity. Each sees exactly the same raw 128 values without identities or past prompts. Compare final scores with WICKET’s slightly larger terminal Mix separately. That comparison changes both processing and state.
* Cross with the Deal and Weave courses, 5,760 lessons each, all labels and intermediate targets as in PIVOT. Retain the earlier 4,096 soft targets, even when the earlier answer is poor. Same order, Adam .01, clip 1, eight epochs × 180 updates and batch 32. Matched start 2847911 + 71 × seed for seeds 1–3. Reproduce updates 101–110 in a fresh process, identical initial effect and later gradient, and original bank/hold/write receipts on **all** exam prompts. Test arbitrary chunking, actual pauses, clear, no future dependence, a shuffled examiner and serial execution within 4e-6. Reproduce all 3,096 decisions in reversed batch order.
* Primary comparison is Weave Bind. Require ≥6 more strict 16-decision groups (Both, out of 48) than **each** of Weave Sum and Now and terminal Weave Mix, on **each** start. Also record Deal, paired gains/losses and the four separate command families. To advance require the original PIVOT absolute criteria including the earlier panels and ≤2 net losses on any original or revision panel vs Full. Report losses on prior withdrawals, even when gains elsewhere look promising. A trained timing path could still be learning a surface association. Require a fresh transfer test before integrating. No downstream actions.
* Local CPU, one thread per job, ≤1 hour per phase per seed, ≥17 GiB reserve, ≤1 GiB outputs and no rental. Use HOME and ROOT from PIVOT.

```
python -I -B test_buckle.py
python -I -B buckle_fit.py HOME ROOT check 1 2 3
python -I -B buckle_fit.py HOME ROOT pre 1 2 3
python -I -B buckle_fit.py HOME ROOT fit 1 2 3
python -I -B buckle_run.py HOME ROOT exam 1 2 3
python -I -B buckle_run.py HOME ROOT repeat 1 2 3
python -I -B buckle_report.py HOME ROOT grade 1 2 3
python -I -B buckle_counts.py
```

## All starts • temporal product alone fails

Eighteen fits, 1,440 updates per fit. All ten steps after restart and all 3,096 prompts in reverse batch order reproduced per arm. Maximum serial differences stayed below the registered tolerance. Matched holding, writing and memory hashes passed. Both requires all 16 decisions. Quiet requires successful withdrawal on all four branches of a previous choice. All counts out of 48.

| Start | Course | Both Sum | Both Now | Both Bind | Both terminal Mix | Bind on familiar | Bind on immediate cancel | Bind on Quiet |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|1|Deal|0|0|0|12|0|47|48|
|1|Weave|0|0|0|2|0|47|48|
|2|Deal|0|0|7|10|41|21|0|
|2|Weave|0|0|4|12|45|28|26|
|3|Deal|0|0|0|0|47|47|48|
|3|Weave|0|0|0|0|47|44|41|

In the one start where interacting currents did help, the less diverse fit also lost **all 48** continued withdrawal groups relative to Full. This is a failure of internal selection and suppression. No hand or writer acted. Neither the most promising isolated result nor an average justifies integrating this version. [Counts](metrics/buckle_gate_001.csv) · [relative tests](metrics/buckle_compare_001.csv) · [paired changes](metrics/buckle_changes_001.csv) · [fits](metrics/buckle_fits_001.csv).

### Where the signal failed

A retrospective replay of the trained filters on the practice material and held questions isolates the two raw logit corrections, the original preference and their sum. The corrections are examined by themselves only for diagnosis. Compare the higher logit with the intended topic number, then require a positive requested logit and a negative other logit. Both comparisons ignore the subsequent evidence threshold. Verify the latter comparison against the original read-sign counts on held branches. The code scores the same requests in the usual causal order. The soft imitation set is separate.

| Weave Bind | New term alone ranks right /1536 | Combined rank | Old signs → combined signs | Both opposed practice cases /768 | Median signed contribution |
|---|---:|---:|---:|---:|---:|
|1|766|1,037|767 → 709|193|−0.0018|
|2|1,403|1,530|960 → 1,435|673|3.1630|
|3|810|1,166|960 → 1,066|356|0.2913|

Start one had barely any directional contribution even on lessons it had seen eight times. An ordinal read above chance on an individual example still need not decide a pair correctly, release a choice in time or select evidence above threshold. This motivates comparing direct supervision of the **difference** between opposing decisions against matched loss on unpaired decisions. [Post hoc table](metrics/buckle_trace_001.csv) · [HASP](HASP.md).

Use `python -I -B buckle_trace.py HOME ROOT` then `python -I -B buckle_trace.py` to rebuild and check. All four logit magnitudes are medians scaled by 10,000. The ordinary subset is the unlabelled-topic examples among the first 4,096 rehearsal prompts. Read both logits below zero only as an internal sign check. The original cancellation threshold still applies.
