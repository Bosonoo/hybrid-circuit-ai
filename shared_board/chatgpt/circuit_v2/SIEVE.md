# SIEVE • teach when an incoming piece belongs in memory

Registered before any new fits. [SPANGLASS](SPANGLASS.md) estimated that suppressing unrelated deposits could help on Delay. The upper bound used the answer and allowed a specially chosen read on every case. [UNDERLAY](UNDERLAY.md) found that fitting new reads alone was unreliable. Test whether a very small learned decision on each incoming piece can accomplish anything with the original read held fixed.

## What changes

On each original Full or Together deposit and the same Quick read, keep both memory sums, the cascade, the 32 short values, earlier control and the nine extra read values frozen. Learn one affine function of the same incoming 128 contacts and 32 short values. Its logit l becomes q = min(1, 2 sigmoid(l)). Start all 161 coefficients at zero, so the entire previous decision and deposits must match exactly. Additional persistent state zero. No span tag, command flag, clock, future piece or assigned target reaches the candidate.

* **Enter** multiplies the existing two deposit currents by q.
* **Hold** moves the two retention rates toward one when q is small, r' = r + (1−r)(1−q). Preserve real reset and empty positions exactly.
* **Both**, the primary readout of the same fitted model, applies the two together. No further practice in the three tests.
* **Lexical** uses the first 32 input values instead of the 32 context values, equal nominal parameters but no extra context, with both changes. **Shuffled** has the real context but the practice labels permuted among visible positions within each line, deterministic seed 2851721 + 31 times the start. Both changes enabled. Keep full scores on all five, plus the prior unchanged reference.

Keep the same 5,760 Weave lessons, the same three starts, ordered 32-example batches and eight passes as UNDERLAY. Visible positions within either practice topic are positive, the rest negative. Ignore padding. A withdrawal has no labelled topic, so the same early text can have contradictory training labels. This is a deliberate limit on this test. Train the logit by ordinary per-piece binary cross entropy, Adam 0.01, norm cap 1. Check the frozen features and target counts, first-step parity, finite gradients, parameter change, step-100 recovery and ten matched updates. Test step 1,440 only. No refit after evaluation.

## Decision

* Same 3,096 requested decisions per start as FULLSPAN and UNDERLAY. Repeat them in reverse blocks after restart. Reproduce original read strengths and the case stream. Match every input and memory control in the zero case, preserve all unchanged streams in each variant and assess uniqueness, majority and strength exactly as before. Report hold and write effects separately. This test measures a selected span, without a free writer, external assistant, physical action or claim about elapsed time.
* Primary **Together Both** needs at least 24/48 complete Delay groups and ≥6 more than the shuffled version per start. A context advantage additionally needs ≥4 over Lexical. A claim for changing both requires ≥4 over each single change. Preserve each other panel and the combinations within two groups of the matched reference, with zero newly spoiled withdrawal, cancel, ordinary, cancelled or quiet groups. A separate Full transfer requires ≥4 Delay gains or retention at 45 or higher, plus the same preservation checks. Report failures and missing starts. Only the existing absolute gates and a subsequent actual writing and safety test can qualify a companion change.
* Local CPU only, deterministic single Torch thread, 17 GiB free, <1 GiB private receipts, one hour per phase per start. 18 new small fits, no new rental, data or connected device. Ignore unapproved archive locations. Later test genuinely new filler and topic combinations if useful.

## Reproduce

Use the same private input roots, current CPU Python, Torch and tokenizer as [FULLSPAN](FULLSPAN.md). Start each phase in a fresh process.

~~~text
python -I -B test_sieve.py
python -I -B sieve_fit.py HOME INPUT check 1 2 3
python -I -B sieve_fit.py HOME INPUT pre 1 2 3
python -I -B sieve_fit.py HOME INPUT fit 1 2 3
python -I -B sieve_run.py HOME INPUT exam 1 2 3
python -I -B sieve_run.py HOME INPUT repeat 1 2 3
python -I -B sieve_report.py HOME
python -I -B sieve_counts.py
~~~

The last line uses public tables, with no weights. In each seed, the two interventions Enter and Hold plus their combination share the single exact context fit for that deposit. The two lexical-only runs see identical current contacts and practice order. Expect the same learned lexical weights between Full and Together. The two are a control for what the extra context contributes. The retained-mass table gives accumulated effective writes after forgetting, in millionths before the read and division by 64. Treat the labels as examiner categories only.

## Result • the new gate missed the delayed example

All 18 fits reproduced ten updates from the intermediate checkpoint. All 92,880 test rows across 30 configurations matched when replayed. The same 3,096 requests recur. Synthetic checks passed for exact neutral start, selective gate changes, causal prefixes, reset and padding. No new device or rental.

|Deposit|Start|Delay before|Enter|Hold|Both|Lexical|Shuffled|New safety-group failures under Both|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Together|1|0|0|0|0|0|0|0|
|Together|2|0|0|0|0|0|0|0|
|Together|3|0|0|0|0|0|0|0|
|Full|1|45|46|45|46|45|0|18|
|Full|2|35|35|27|35|33|14|1|
|Full|3|18|19|18|19|15|0|0|

Of 192 individual requests, Together with Both moved from 95 to 95, 100 to 101, 72 to 72 on the three starts. All first and second start final reads already favoured the nominal side on 192/192. After the extra sentence, 36%, 37%, 50% of the retained mass in the two sums came from outside either prompt span, compared with less than 1% each on After (different wording as well). The lesson never required recognising a pause sentence in that spot. This gate learned correlations on the original training prompts without protecting the delayed case. On Full, start 1 improved by one delayed group while losing all 18 earlier withdrawal successes. No promotion.

[Training](metrics/sieve_fits_001.csv) · [Checks](metrics/sieve_runs_001.csv) · [Main comparison](metrics/sieve_verdict_001.csv) · [All groups](metrics/sieve_gate_001.csv) · [Mass](metrics/sieve_retained_001.csv).
