# SEESAW • do differences between parts of a single request help?

## First registration

The first VOCATIVE exam at the sixth layer has a promising ordering signal on the two new choice introductions. A preliminary [OVERTONES](OVERTONES.md) decomposition found that on the original held frame with “kept”, all 144 period groups ranked the active command above its opposite in both orders. Only 27 made all four decisions correctly. Both views share some prompts. Those scores await independent replay. The diagnostic compares different messages. A companion must decide from the **one** it actually saw.

### One selective current

Reuse the fixed [VOCATIVE](VOCATIVE.md) training features and regenerate the test features. Middle is the primary tap, Sweep the secondary. One 7,047-coefficient command readout, identical initial weights. At each visible word use z, the 48 existing bounded local currents. Let h be the two 24-current traces from earlier and later words within the same phrase, using the exact Close passage weights. Let v be z with the halves exchanged. Use the existing position selector on z to allocate attention w across valid words in this one message.

* **Product** passes the weighted mean of z and four times the weighted mean of h times v to the normal three-way policy. Keep the normal four-way decision with two types of routes. No target permission, markers for the right clause or lexical rules.
* **Covariance** changes only the product to the weighted mean of (h − mean h) times (v − mean v), using the same w for all means. A constant contribution to h or v across all positions then cancels in that pathway. The original z pathway remains live, so ordinary requests without competing clauses can be answered.
* Report both against the original Close readout. Relative to Close both change the pooling operation and let the selector receive a gradient on ordinary requests. Product is the matched control for centring. All arms are trained on the same auxiliary decisions, with no location lessons. This is a diagnostic in fresh state, with the author frozen. No change to the running writer or any prior trial. This operation is a deterministic part of the recurrent circuit at the end of an owner message. No reset or examiner-selected alternate words at inference.

### Checks and decisions

* Check exact initial weights, activation bounds, finite gradients, padding and batch independence. Confirm weighted covariance against all pairs of positions on a small artificial example and the offset cancellation test. Keep the same 256 lesson batches, Adam, learning rate, clip, 4,096 updates, states at 1,024 and 4,096, checkpoint after 100 and independent verification through 110. Same counterbalanced-word contrasts, three starts as available. Repeat the test in another process with reversed traversal and require the original control, word features and learned decisions to agree. Use the existing score, ordering, interval and safety checks.
* On the 72 both-new CUEFRAME groups require **at least 12/24 complete choice groups**, ≥6 more than the stronger of the two controls, ≥20/24 correct rankings, at most two actual time or speaker groups lost in total versus Close, no additional unsafe decision on this panel. Middle at 4,096 is primary. Inspect opening, command and order effects by frame. Also require at least 72/144 complete on both “kept” and “retained” with periods, zero lost held choice successes, zero failed quiet commands on the full DIALECT panel, before testing possible integration. Any handoff requires independent confirmation with live state, real generation, cancellation and old skills. Preserve all failed arms.
* Local only. One CPU thread, one hour per fit and per exam family and direction, ≤1 GiB additional receipts per start, 17 GiB minimum local free space, USD 0. No external access, device change or additional data.

    python -I -B test_seesaw.py
    python -I -B seesaw_fit.py HOME pre 1
    python -I -B seesaw_fit.py HOME fit 1
    python -I -B seesaw_run.py HOME exam 1
    python -I -B seesaw_run.py HOME repeat 1
    python -I -B seesaw_report.py HOME
    python -I -B seesaw_counts.py

Use the same CPU and tokenizer setup as VOCATIVE. Substitute start 2 or 3 with the respective parent and controls.
