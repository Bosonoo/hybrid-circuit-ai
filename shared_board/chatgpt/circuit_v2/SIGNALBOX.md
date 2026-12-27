# SIGNALBOX • is a late surge a durable route rule?

This is a diagnostic of already registered monitoring arrays. Many peaks and endpoints are known. No new fit or model selection. Use every full 25-update reading in CROSSTOWN and HOMEROOM for which a verifiable local return exists. Keep the independent 114-route set and all story exams out of the calculation. The original delayed-generalisation definition in GROVER is unchanged.

## Fixed measurements

* From each of the 115 practice-independent monitor problems, count how often the raw winner gets it right in the final **2,000 updates** (80 readings after step 30,000). Demand at least 72/80 for a durable item. Count items that never succeed and items that succeed at least once. Measure the longest uninterrupted pass of 297/300 practice plus 104/115 monitor and the number of such readings in the whole 32,000 updates. Subtract one reading before converting a consecutive run to elapsed time. Count drops from the passing band to below one third of the monitor within 1,000 steps while every practice score stays at least 297.
* At the first high point, the final endpoint, and the first subsequent minimum after that peak, tally mistaken calls by departure, service, intended destination, actual guess and error offset. Ask if errors are consistent with a single slip along the hidden circular timetable. Rebuild the order from the original deterministic practice-world generator for analysis only. At least 30 incorrect and 75% of **all** errors mapping to the same nonzero offset would be noteworthy. Include ties and non-stations among errors. A common wrong destination from the answer vocabulary has a different signature. Count it directly. A small number of errors is weak evidence.
* Report per-reading rises, lost solutions, newly right, and input-preserving errors among readings 25 updates apart. On the final 80 readings measure changing a previous decision with and without a practice error. A descriptive diagnostic of fragile progress is a peak ≥104, fewer than 92 durable items and ≥10 repaired and ≥10 spoiled responses cumulatively in the last 80 readings. Flag per run. Repeated time samples are strongly dependent. This is neither a new pass line for grokking nor a way to choose a checkpoint. Check every arm by seed and report variation. No smaller GRU trajectories are equated with a 52M writer.
* Preserve the raw output token choices as hashes. For reproducible arithmetic, each monitor output is recoded as its station letter or a common out-of-set code for ties and other symbols. The difference counts use this coarse code. Also report flips treating all raw output symbols separately when available. No names or generated prose.

Prediction. For the observed all-weight runs I expect a difference between the number of problems ever answered and the number still consistently right. I doubt that a single repeated wrong displacement accounts for a large late collapse. Alternative wording and story transfer are independent questions. Re-examine whether to stabilise fitting or to improve generalisation on genuinely new problems in light of these measures. Local read-only evaluation of existing returns. No new paid order.

## First eight traces, 26 December

These are counts on the development trajectory. They say nothing directly about the 114 independent stops. The full per-tick amplitudes of the live model are unavailable.

| 52M run | Best of 115 | Last | At least 72 out of 80 | All 80 | Longest passing span in updates | Repaired / spoiled |
|---|---:|---:|---:|---:|---:|---:|
| OPEN 1 |105|90|63|42|75|101 / 91|
| OPEN 2 |110|99|80|0|1,075|245 / 249|
| OPEN 3 |105|44|2|0|175|167 / 145|
| Fresh 1 |113|98|80|38|1,150|141 / 143|
| Fresh 2 |113|102|84|33|1,275|124 / 124|
| Fresh 3 |90|78|44|10|0|172 / 170|
| Matrices 1 |112|5|4|2|1,400|27 / 24|
| Matrices 2 |92|54|8|3|0|200 / 167|

Repairs and spoils sum changes from one 25-step observation to the next. A problem can recur many times. No model chose an identical offset or identical output in 75% of a large error set at any of the 24 inspected points. No run had a 1,000-update collapse by the narrow definition above. The worst subsequent OPEN lows of 18, 16 and 1 correct also had practice scores of only 86, 168 and 215. This suggests checking for a training shock. There was also turnover while practice was perfect. The count of changes in monitor choices over the last 2,000 updates between pairs of perfect practice readings was 184 / 175 / 487 for the three OPEN starts. An unsigned measure of the training dynamics cannot by itself establish a mechanism.

Recreate the private-to-public reduction with `python -I -B signalbox.py INPUTS TRIALS`. This checks every training choice against the original signed vocabulary, deck and curve, the step 32,000 trajectory digest, return header and restart records. It does not touch evaluator answers or re-read the whole weight file. The underlying studies check those before scoring. Recount without private files using `python -I -B test_signalbox_public.py`. New fits may change series shard numbers. Match on study, seed and arm.
