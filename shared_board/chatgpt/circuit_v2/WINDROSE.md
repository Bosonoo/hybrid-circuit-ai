# WINDROSE • do signed or rotating voltages help with opposing commands?

### Decision before fitting

In [CONTRALTO](CONTRALTO.md), start 1 Crossed solved both agreeing messages in 958/960 matched groups but solved the two conflicting ones together in 729. Increasing the activation for only one set of words hurt in [LECTERN](LECTERN.md). Test whether the local contribution of earlier words to interpretation should sometimes change sign or direction. No change in candidate selection, training examples, unrolling horizon or author weights. Run alongside the ongoing [FOURFOLD](FOURFOLD.md) exposure study and [CANTILEVER](CANTILEVER.md) joint work. Preserve their independent comparisons.

### Electrical change

Keep the 52M 640-step author for each start. Fit only the same sixth-layer Covariance pathway, plus a bounded modulation in each existing 24-value sweep. The unaltered per-word recurrence between punctuation boundaries is h′ = 0.75 h + 0.25 a, where a is the present half of a 48-value tanh projection. Word t reads h **before** depositing a. Both sweeps stay inside the current request, processing opposite directions. The entering sweep from one side is compared with local evidence from the other in the existing centred product. No supplied clause identities or word-specific flip rules.

* Crossed is the exact [baseline](CONTRALTO.md). For the following inputs a scalar drive u is a linear projection of the current 24 values plus a bias, independently for each direction. Start all new parameters at zero. **Positive** varies the scalar between 0 and 0.95 with a shifted sigmoid. **Signed** varies it between −0.95 and 0.95 with a shifted tanh. Match their value 0.75 and slope 0.75 × (1 − 0.75/0.95) at zero. These are discrete event updates. Negative retention would require active coupling.
* **Clock** and **Turn** keep radius 0.75. Interpret each neighbouring pair of voltages as a point in the plane. Rotate all twelve pairs of a sweep by a bounded angle before adding the new drive. The clock rate is π tanh((1 − 0.75/0.95)b/π) in radians per unit with learned scalar b. Turn also adds π tanh((1 − 0.75/0.95)Wa/π) once at an event. Clock learns two scalars, Turn, Positive and Signed learn 50 parameters. Shared real state, initial operator, number of words and training exposures stay fixed. Compare Turn with both Clock and the full 50-coefficient Positive. Keep the cheaper variant on a tie.
* Start with the unit word schedule. At an intervening pause of length p add 0.75^p decay and, for rotating updates only, p times the clock rate. Charge the ordinary event once. Test elapsed-time composition with silent substeps, no time passed twice, no extra encoding or deposition, and compare to the event-only calculation. A pause in this synthetic two-direction reading test changes the gap in propagation through a word. No claim about physical timing in a live conversation. The base writer remains frozen. Bound injected currents and check the signed range, finite gradients, exact starting output parity and agreement of batched transport with an explicit serial recurrence, including gradients and variable gaps. Require double precision errors below 1e−8 and float32 below 2e−4 in the numerical checks.

### Evidence to retain

Use precisely the Crossed cases, schedule, active words, sixth-layer projections, initial weights, Adam, 0.004, clip 1 and 4,096 updates × 32. Keep all seeds as their earlier inputs become available, including earlier negative results. Retain checkpoints at 100, 1,024 and 4,096. Require ten step exact optimiser replay in a fresh process. Report real elapsed time and actual fitted coefficients. No teacher or alternative inputs at evaluation. Existing tests, including the first fresh counts, are development evidence. The primary decision uses the separate FOURFOLD confirmation deck generated and frozen before this fit. Confirm Crossed outputs exactly against FOURFOLD and the earlier decks when available. Reverse replay in a separate process.

* Support a signed advantage only with ≥8 more complete groups of 32 decisions on the confirmation set and ≥2 more complete new-command groups than **both** Crossed and Positive. For Turn require these gains over **Crossed, Positive and Clock**. For either require zero newly wrong quiet decisions, at most two old quartets lost, no net loss on either earlier broad panel. Preserve all costs, failed arms and gains that accompany regressions. Check whether the learned recurrence ever actually changes sign and whether a selective removal of the new dependence changes decisions.
* Retain the FOURFOLD thresholds on absolute scores, including ≥108/120, ≥36/40 new, ≥9/12 per introduction, ≥95% valid replies per punctuation, ≥66/72 earlier and ≥20 per earlier type, zero unsafe choices, three starts and earlier safety and continuity checks. No automatic promotion. An isolated command choice cannot authorise a reply or physical action.
* One local CPU thread, ≤1 h per fit, exam panel and direction, ≤1 GiB extra private space per start, ≥17 GiB free locally. USD 0.

    python -I -B test_windrose.py
    python -I -B windrose_fit.py HOME pre 1
    python -I -B windrose_fit.py HOME fit 1
    python -I -B windrose_run.py HOME exam 1
    python -I -B windrose_run.py HOME repeat 1
    python -I -B windrose_report.py HOME
    python -I -B windrose_counts.py

### Secondary measurements specified after launching training, before examination

Recheck the same frozen inputs with the Signed multiplier made nonnegative by taking its absolute value, Turn's content-dependent phase removed, or the Positive or Clock modulation removed. Separately add 0.75 time units at every fourth word, keeping the event count unchanged. Report lost and gained decisions and quiet errors. Inspect only propagation factors that carry an earlier word into a later word on the same side of a boundary. Measure negative gains and negative cosines separately. A cut does not retrain a model. Neither check decides promotion.
