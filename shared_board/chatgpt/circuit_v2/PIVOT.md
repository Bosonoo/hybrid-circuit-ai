# PIVOT • does a small nonlinear mixing step help when words change roles?

Registered after STAYSTITCH. The protected Full bank could support either choice in both final states for 96, 92 and 93 out of 96 opposed pairs. The natural read gave very different results. Is selection limited by the form of the read or by the examples it has seen?

### Crossed test

Keep all three frozen Full fits. Each uses its original frozen 52M surface and unchanged 32-value short activity z plus two 128-value sums. The two old final logits L(z) are affine. Add a small parallel path to the logits and train only this path. The new values affect the read and no write. During inference compute the same read on every tick with the ordinary two sigmoids. No permission flag, old utterance, object identifier, ordinal index, future information, repeated evidence or label enters the forward path.

    delta = B f(A z + a) + b
    new read = sigmoid(L(z) + delta)

A is 32×32 and B is 2×32. Use either identity (Line) or tanh (Mix) at f. Both have 1,122 new coefficients and the same two matrix multiplies with no new retained state. B and b initially zero. Keep the original ordered processing, timing and piece representation. This is a test of nonlinear mixing at readout, not a claim that an affine read of a nonlinear dynamical state can never solve such a problem. Check zero-influence parity and gradient flow.

* Old uses the same 5,760 lessons. Cross reverses the two command clauses on half of the 1,536 post-choice examples. This preserves the named topics, token multiset, labels and sentence order within each clause. Each set of command words now occurs with both clause orders and both assignments of first and second. A single positive verb or simply preferring the last option cannot solve the crossed test. Keep original withdrawals, original first 4,096 lessons, stream order and seed-specific frozen bases. Verify exact token exposure, including punctuation, across curricula.
* Teach the final two read logits only. For a post-choice lesson, the original span labels determine which ordinal to select. Set both targets to zero for a full cancellation. On other lessons imitate the old Full read probabilities on the same input to discourage collateral changes. Use binary cross entropy averaged over outputs and examples. No answer practice on held cases. Cache frozen z for training only. Starts 1,2,3 use matched initialisation (2847911 + 71 × start), .01 Adam, global clip 1, 1,440 updates each, eight exposures in the original order, batch 32. Save at 100, replay 101–110 exactly after a fresh process. Recompute full causal state from pieces for examination, repeat backward by batch, check original initial memory hashes, serial parity and no movement of old weights. One CPU thread, one hour per start per stage, 1 GiB local receipts, 17 GiB floor and $0 extra.
* Retain all 1,944 original questions and 576 continuations. Add 576 unseen comparisons. Standard is Syntax. Flipped reverses its clauses. Bridge combines different verbs and modifiers. Reserved reverses Bridge. Use the same 48 sets of topics. For each command family, a strong success requires choosing correctly on each of eight trials per group, crossing goal, topic order and clause order. Also report paired choice of the two read logits without the bank, actual strict attribution of the result, and the complete 16-trial group. Report old tasks and chronological reversals separately. The known forms remain development comparisons. Do not treat repeats as independent worlds.

### Decision

Before considering a writer test require ≥36/48 strict groups on After, ≥30/48 each on Standard+Flipped and Bridge+Reserved, ≥24/48 on the 16-way intersection, ≥24 on Delay, and ≥46 withdrawals both immediately and after the first decision. Demand ≥36 repeats, ≥30 switches, ≥24 together including the initial answer. Require all earlier TWINLAMP count thresholds and no panel losing more than two groups against the corresponding frozen Full fit. Keep separate reports of new losses. Prefer Line if the better matched Mix does not gain at least six 16-way groups on every start. Count a course gain only if ≥6 on each start within the same architecture. Verify prior conversation, typing, refusals and spontaneous story content separately before considering promotion. A working internal choice is one component.

```
python -I -B pivot_cases.py
python -I -B pivot_fit.py HOME ROOT check 1 2 3
python -I -B pivot_fit.py HOME ROOT pre 1 2 3
python -I -B pivot_fit.py HOME ROOT fit 1 2 3
python -I -B pivot_run.py HOME ROOT exam 1 2 3
python -I -B pivot_run.py HOME ROOT repeat 1 2 3
python -I -B pivot_report.py HOME ROOT grade 1 2 3
python -I -B pivot_counts.py
```

Use HOME and ROOT from STAYSTITCH. These comparisons stay in the language circuit and do not claim OS permission or physical motor performance.

### Results • all 12 fits, replayed

All 17,280 Adam steps, exact steps 101–110 on every fit. The separate forward and backward ordering passes matched, all earlier write, hold and memory hashes stayed fixed, and the largest reported serial difference rounded to 0.000000477. See [receipts](metrics/pivot_fits_001.csv), [replay](metrics/pivot_runs_001.csv), [groups and retention](metrics/pivot_gate_001.csv), [paired gains and losses](metrics/pivot_compare_001.csv).

Numbers below are groups of 48, each requiring all decisions. Revision includes the initial four choices, reaffirming, switching and withdrawing. Read only requires the two final read signals on opposite sides of half, with the intended ordinal high, on all 16 branches. Strict instead scores each piece's contribution to the actual output. Different successes are possible.

| Start | Course and read | After | Standard + Flipped | Bridge + Reserved | All 16 strict | All 16 read only | Revision |
|---|---|---:|---:|---:|---:|---:|---:|
|1|Old Line|0|0|0|0|0|0|
|1|Old Mix|48|0|14|0|0|48|
|1|Cross Line|0|0|0|0|0|0|
|1|Cross Mix|48|12|21|12|11|48|
|2|Old Line|44|0|5|0|0|34|
|2|Old Mix|45|3|17|3|12|44|
|2|Cross Line|44|0|0|0|0|33|
|2|Cross Mix|45|14|28|10|12|43|
|3|Old Line|47|0|0|0|0|29|
|3|Old Mix|47|0|0|0|0|30|
|3|Cross Line|47|0|0|0|0|22|
|3|Cross Mix|47|0|0|0|0|16|

On Cross, the nonlinear path repaired 12, 10, 0 strict 16-way groups vs Line, spoiling none. With Mix, crossing the practice clauses repaired 12, 7, 0 vs Old, also spoiling none. Both comparisons miss the requirement on start three. Gains are concentrated by command family. Among the four Standard families of 48 individual decisions, the read-only sign score for Cross Mix on start 1 was 48, 48, **0**, 48. On start 3 the comparable scores on Flipped were 48, **0**, 48, 48. Changing topics inside those families gave little relief.

Net losses on at least one original or continuation panel reached 18, 12, 24 respectively on Cross Mix. The Full parent itself failed several of these. Earlier withdrawal on starts 1 and 3 fell 18→0 and 24→0 despite quiet after a full decision remaining 48/48 on both. The first 4,096 practice histories used soft imitation targets and some held withdrawals have different phrasing. Do not use this path to issue a reply. No pass. Isolate coverage of combinations before increasing memory width.
