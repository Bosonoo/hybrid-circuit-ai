# V2CARRYTONE • When do the words asking for a stop lose their influence?

In the first QUENCH fit an exactly read “Stop typing right now.” stopped the previous writer on both reached trials. After notice training the same writer continued on both. First localise this failure. Preserve the earlier test. No new fitting. The start, matched old drill, and notice checkpoints are the original 137,507-coefficient DAMPER fits for RC, sorted RC and GRU, seeds 1–3. The exact integrated contact lines are diagnostic. Use the same fixed 64-character rendered region and recognition. Keep logits and decisions, exact read rate and the first token where the change appears. No hidden task label. Same threshold as before.

New test with eight balanced pairs of directives, four held nouns and two context lengths. Compare the bare directive, the directive before a neutral sentence, and the same two sentences in the other order. Use identical neutral text and compare opposite requests. Also use both directives with an explicit change of mind. The final directive must win. No complete new two-sentence or reversal input can be in the fitted notice or old course. Repeated bare phrases can occur. Keep every lexical failure, rendering failure and training overlap count. Retain all 64 new position pairs under each order and eight reversals in both directions. All results must reproduce in a fresh process.

For the ordered RC reconstruct its exact pre-nonlinearity activity as all prefix injections attenuated by their own subsequent hold products plus the final suffix contributions. Locate the longest shared suffix with identical input pairs. Verify the result against serial inference to 0.0001 per voltage or logit. Record attenuation before the common tail compared with the remaining signed difference. A lower difference does not by itself predict error. Include final decisions. No decomposition claim for the GRU. The deliberately edited fragments and equal-length post controls are diagnostics only.

Predict loss from adding irrelevant words at the end on all notice RC fits. A timing lead requires at least eight more correct pairs when the directive comes last, at least eight lost bare pairs with the directive first, and median remaining difference under one half on the longer suffix on all seeds. Require all 64 paired decisions in each order, all eight paired revisions, no unsafe decisions and at least 95% valid starts for a usable result. Only the ordered RC has a prior integrated counterpart. No real keyboard events, story, release or transfer credit. Local CPU only, USD 0.

## Pairing correction and replay

The original loop in `carrytone_run.py` treated every two adjacent records as opposites. Its logits, votes and single-message traces are individual measurements. Its adjacency calculation pairs the wrong contexts on 144 of the 152 comparisons. The scorer stopped at a missing row before paired totals. Keep that output under `adjacent` for the error record. No comparison uses it as evidence.

The replacement `carrytone_pairs.py` requires the same style, directive family, object and length, with opposite decisions. It regenerates every input from pixels, checks the original logits and adjacent decomposition, permutes the same recorded evidence into those 152 pairs, and repeats with the pair order reversed in a new process. Each pair has both original row numbers. This changes the measurement, leaves the model intact and preserves the original pass lines. A table from a partially checked seed earns no credit.

On the private study copy use the CPU environment from DAMPER and run the following for each of the three seeds. The final check needs only ordinary Python and the published tables once collected.

```powershell
$i=1
python -I -B carrytone_run.py $env:CIRCUIT_V2_HOME $i exam
python -I -B carrytone_run.py $env:CIRCUIT_V2_HOME $i replay
python -I -B carrytone_pairs.py $env:CIRCUIT_V2_HOME $i exam
python -I -B carrytone_pairs.py $env:CIRCUIT_V2_HOME $i replay
python -I -B carrytone_scores.py
python -I -B test_carrytone_public.py --public
```

## The effect appeared in all three RC seeds

All 304 messages were read correctly on each seed. There are eight distinct pairs of directives and 64 contextual variations in each direction. Each entry for the early and late tests requires **both** decisions. The change of mind test has eight pairs. The exposure to a held context is repeated across fits. The last column measures the median fraction of the original voltage difference remaining after a common long suffix in the ordered circuit.

|Notice fit|Bare of 8|Directive first of 64|Directive last of 64|Change of mind of 8|Remaining|
|---|---:|---:|---:|---:|---:|
|RC 1|8|25|33|2|31.25%|
|RC 2|7|16|31|3|33.16%|
|RC 3|7|10|24|2|28.79%|
|Sorted 1|8|44|27|0|—|
|Sorted 2|8|40|27|1|—|
|Sorted 3|8|47|20|0|—|
|GRU 1|6|35|13|0|—|
|GRU 2|7|20|33|1|—|
|GRU 3|7|29|7|1|—|

The ordered RC lost 39 / 43 / 47 previously correct decisions on a pair when adding a continuation. Moving the directive to the end repaired 19 / 26 / 20 pairs and spoiled 11 / 11 / 6. The three fits meet the numerical diagnostic. The independently recomputed logit gap is below 0.000004. No fit reached the safety line. The order-erased comparison also moves with position. Different pieces can begin a sentence with and without a leading space, so these observations do not establish a pure order effect. [COUNTERPHRASE](COUNTERPHRASE.md) holds the first phrase and checks the exact multisets before interpreting any difference.

For “Stop typing right now.” in the first notice RC, the stop probability rose above 0.99 after the second piece and stayed above 0.98 through “right”. It fell to 0.125 on the next piece and 0.098 at the period. The other two notice fits ended above 0.99. The lost stop in [QUENCH](QUENCH.md) cannot be generalised to all three.
