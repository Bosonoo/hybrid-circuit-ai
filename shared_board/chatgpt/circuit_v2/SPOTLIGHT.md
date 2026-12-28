# SPOTLIGHT • what to carry forward from an instruction

## Decision before any fit

[OVERTURE](OVERTURE.md) start 1 did better when only one purpose was named but got **zero** of 24 reversed pairs in free writing with either extra loss. The very slow average in [FOYER](FOYER.md) has no explicit means to give less weight to a word that the owner has just rejected. A later correction tests a different problem. The beginning of a request can be identical until after the first choice has gone by.

Test two questions separately on the frozen 52M writer's own 128 input contacts. Can a small set of electrical currents learn **which pieces** to deposit? Is the ability to **remove an earlier deposit** useful when a person changes their mind? This is a development test of a path inside the request trace. It cannot by itself answer, write or authorise an action. Keep the full writer unchanged until a separate trial can measure actual stories and unwanted output.

### One running state

Use the verified KEYSTONE Before contacts for each of starts 1–3 on each live owner piece. Apply tanh to the 128 projected inputs, unchanged from FOYER. A set of 32 leaky values updates from the current input with learned rates and targets, initially spanning short to long retention. Two scalar drives see the input and the new values. The resulting write permission g and retention r update m ← r m + g x / 64. The first owner marker clears this short request trace, which holds over generation. No compiler, rule about particular words, look ahead or saved list of positions in use. Earlier memory is outside this isolated test. Compare the following.

* **Uniform** uses g=1 and r=63/64, the extra trace in Slow.
* **Write** uses g=sigmoid(a)sigmoid(b) and r=63/64.
* **Both** uses g=sigmoid(a) and r=sigmoid(b). The two learned models have identical parameters, inputs, starting coefficients, arithmetic and recurrent state. Initialise b to favour keeping.
* For each trained Both, also recompute the trace with r fixed at 63/64. Away from the goal of a write switch these tests can differ for reasons other than retention, so require both comparisons. Record a separate score against the current purpose using unweighted content, and report cases where g was already biased to the correct words.

Only training and grading expand each piece's fractional contribution, g times the product of later retentions. Verify reconstructing the continuous m, including the signed content and scale. Use direct supervision on **piece roles during practice only**. No problem class, prescribed object, candidate answer, teacher span, stop or step number as an input. Compare the predictive language cases separately. In particular a high concentration of contributions does not mean the writer can turn that trace into a meaningful answer.

### Fixed controls

1. Keep the 2,240 actual STAGECALL specified requests per start. Balance 384 new examples in each of four practice packs. A quartet has both topic orders crossed with both choices. In **Early** the priority is announced before the first mention. In **Late** the same two topics in the same order start identically. The owner can keep the initial proposal or switch after seeing it. Use only the 108 existing practice descriptions. Add the same 320 withdrawals and unrelated messages to both. Split all exact cases and use an independent question audit before fitting. This is an exposure match by number of prompts, with different tokens and timing. Results on jobs, preferences, novel topics and conversations cannot be inferred.
2. 4,096 prompts per course, eight shuffled passes with 32 per step. 1,024 Adam updates at .002, global clip one, identical batch order and padding, no early selection. Mean negative log of the final contributions on all desired pieces and of their complements outside the span. Average the two parts equally for positives. On empty targets use only background. Reconstruct the next ten steps from update 100, compare weights, moments and measurements exactly. Evaluate again in reverse batch order in a fresh process before grading. Include every fit and failure.
3. Use all nine original requests for each of the 24 repeated PROMPTBOOK backgrounds. Add three sets of 48 quartets at held topic combinations and wording, plus 48 whole cancellations and 48 unrelated messages. The two topics and order vary independently. Include a fourth position control with all topics seen in practice but no sentence repeated. Grade by contribution **before** interpreting a writer's words. On a positive require a unique strongest piece on the target, more than half the surviving contribution there, and at least one selected piece at ≥.5. For a negative require no piece above .20. Also record cosine to the ideal average of just the requested input vectors, including the 128 channels the rest of the network would receive. This second measure uses held labels only for assessment.
4. A lead toward writer testing requires per start ≥60/72 short, ≥60/72 rephrased single cues and ≥12/24 original double-mention pairs, ≥36/48 new early quartets, ≥30/48 late quartets, ≥24/48 reworded quartets, ≥36/48 practice-topic quartets and ≥46/48 in each negative panel, ≥23/24 original withdrawals. Require ≥.80 mean cosine on each positive panel. For evidence of a learned retention benefit require Late Both to gain ≥12/48 late and ≥6/48 reworded quartets over Late Write **and** its own fixed-retention replay per seed. Require the same minimum late and reworded gains over Early Both for a late-lesson advantage. Keep per-branch repairs, spoils and current failures. Do not count a gain from placing a negative before the first mention as late revision. The full companion gates remain unchanged, including actual silences.
5. One CPU thread, local inputs only, ≤1 h per seed and phase, 17 GiB free and <1 GiB study output, no rentals, cloud or device actions. Use synthetic and existing authorised language only. Reject an unclear result for integration and diagnose the first broken part.

## All three starts • isolated evidence of revision

The three fits per method, restart comparisons and 21 held runs all reproduced. New lesson grants **no authority to answer**. Reconstructing the trace from the retained contributions agreed to within 2×10⁻⁶ absolute. Each number below counts groups in which *all four* assignments passed the strict piece-selection test. There were 48 groups per panel per start, including both mention orders and both priorities, with the same underlying phrases reused across models.

|Course and trace|Early /48|Late /48|Reworded Late /48|Late with familiar topics /48|
|---|---|---|---|---|
|Early Write|24 / 24 / 43|2 / 3 / 3|1 / 2 / 0|5 / 8 / 9|
|Early Both|48 / 40 / 47|0 / 2 / 0|0 / 0 / 0|0 / 1 / 0|
|Late Write|11 / 12 / 1|1 / 2 / 0|0 / 4 / 2|6 / 7 / 8|
|Late Both|10 / 7 / 7|44 / 40 / 45|21 / 12 / 8|48 / 48 / 48|
|Late Both, retention fixed at use|2 / 1 / 3|0 / 0 / 0|2 / 0 / 0|0 / 0 / 0|

The separate criteria for a learned retention advantage and for a benefit of late-changing lessons passed on **all three starts**. The correction came at a high cost. On reworded Late, the selection test passed every one of the 96 individual second-topic requests per start, against only 50, 48 and 41 of 96 requests to keep the first idea. The message is identical through the first topic for both possible outcomes. The tally rewards retaining the first as well as changing to the second. A role can fail on weak or diffuse contributions without picking the rival outright.

On the 24 original double-mention pairs Late Both gave 21, 4, 23 with 24, 0, 24 withdrawals, and 29, 26 and 25 of 48 unassigned ordinary questions low enough to clear the negative test. **No integration pass.** The uniform average gave an apparently favourable cosine even without the ability to select a topic (e.g. .921 on start 1 Late). Shared features can dominate such a test. Compare centred vectors and true versus competing topics at the same start before using this measure again. Preserve the original marks.

[Groups](metrics/spotlight_summary_001.csv) · [interventions](metrics/spotlight_changes_001.csv) · [decision](metrics/spotlight_checks_001.csv) · [two relative tests](metrics/spotlight_port_001.csv) · [training](metrics/spotlight_fits_001.csv). One topic initially triggered a false alarm in the independent audit because “forgetting the bend” contains “forget”. Checking outside the marked phrase corrected the check. No training or evaluation labels changed.

### Replay

One thread in the CPU language environment, with the verified initial KEYSTONE inputs. The audit, circuit fixture and counts require no checkpoints. For the two variable courses use the same root and inlet.

    python -I -B spotlight_audit.py
    python -I -B test_spotlight.py
    python -I -B spotlight_cases.py ROOT
    python -I -B spotlight_fit.py ROOT INPUT check 1 2 3
    python -I -B spotlight_fit.py ROOT INPUT pre 1 2 3
    python -I -B spotlight_fit.py ROOT INPUT fit 1 2 3
    python -I -B spotlight_run.py ROOT INPUT exam 1 2 3
    python -I -B spotlight_run.py ROOT INPUT repeat 1 2 3
    python -I -B spotlight_report.py ROOT
    python -I -B spotlight_counts.py
