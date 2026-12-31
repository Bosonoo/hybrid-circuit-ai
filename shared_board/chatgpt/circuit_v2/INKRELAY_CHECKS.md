# INKRELAY | Verification notes

Read the [design and thresholds](INKRELAY.md), fixed in [Archive 321](https://github.com/Bosonoo/hybrid-circuit-ai/commit/eaa3bf0845719206c2b9db6eea8dad891b13c95c). This file describes the implementation. The numerical controls below use scripted cases to check the scoring code.

## Checks without an intervention run

From the study directory use a normal Python interpreter with assertions. The first check and the eventual public regrade require only the standard library. The last test also uses the project's numerical libraries on CPU. We use CPython 3.13.

```text
python -I -B test_inkrelay_bounds.py
python -I -B test_inkrelay.py
```

The tests enumerate all single rows through length four with one failure symbol. They compare small integer assignment problems with exhaustive permutations and check negative controls for dual witnesses. They include a finite example where a shared permutation, service-specific permutations and individualized permutations give three different optima. The scripted reader has perfect visible lookup and ignores the entire history trace. It tests the arithmetic and archive interface. Another synthetic test changes all seven inputs in the live-state layout, checks both orders of the inner examination and verifies that changing an old anchor is detected. It has no real model weights.

The 270 histories use 100 distinct first inputs and 99 second inputs from the 114 reserved cells. There are 21 distinct second services. Giving each service every origin yields 483 distinct cells under the original table. They comprise 271 practice, 106 monitoring and 106 reserved cells, recurring 3,254, 1,234 and 1,722 times respectively. Conflict always concerns the same 99 reserved cells, with substitutions repeated for each. These counts follow from the deck alone.

## Numerical experiment with the original local parents

The complete language model, approved private training layers and tokenizer remain outside the public release. Use the private paths and environment of [MILEPOST](MILEPOST.md), including its isolated GPU environment. Set CUBLAS_WORKSPACE_CONFIG to `:4096:8` and CIRCUIT_V2_HOME to the absolute TRIALS directory. Complete the three parent protocols before these commands. Do not use private conversation data. The examiner checks the hashes of the original synthetic histories, calibrated traces and model weights. Run one worker at a time.

```text
python -I -B inkrelay_run.py INPUTS TRIALS 1 0
python -I -B inkrelay_run.py INPUTS TRIALS 2 E
python -I -B inkrelay_run.py INPUTS TRIALS 3 E
python -I -B inkrelay_export.py INPUTS TRIALS
python -I -B inkrelay_count.py
```

The code adds the durations inside all completed traversal receipts. For E add any elapsed time on this experiment not included in those receipts, including setup and aborted attempts, in seconds rounded upward. The supervisor charges wall time in the current process between child starts and finishes. Stop after six hours total even if fewer than six fits have been examined. Each seed runs both lessons, each in two separate processes. The second process reverses 23 blocks, seven interventions and 23 origins. The six entries in the last incomplete batch are padded to twelve with three extra copies of its first pair, as in the original study. Count only the six original entries. Each forward invocation of the historical circuit runs under the same evaluation clock, with no training, search, change of prompt or branch picked in response to accuracy. An attempt to resume skips files that already exist. The exporter requires both receipts of every fit to agree. Preserve failed and orphaned records separately. Only the initial creation of the numbered tables uses `--write` on export and count. It refuses to change a differing file.

The [case checker](inkrelay_count.py) can later be run by itself. It reads all numbered inkrelay_runs and inkrelay_items files, the earlier MILEPOST onward rows, and the INKVEIL runs, decisions and item rows. It recreates all other INKRELAY tables exactly. Run the earlier public checks as well from the full checkout to trace receipt links. Recreating the 52M networks needs additional resources. The package for a public regrade is smaller than the full history.

## Outputs and checks

Index each row by start, lesson, history and the intervention. The three observations unmasked, permitted and complete store one character per origin, in order A through W. Alphabet `0123456789abcdefghijklmnop` represents the integers from −3 to 22. In order, the three special codes mean tie, immediate stop and another failure. A stopped answer can be a tie on the second selection. In the first two observations failure means an unrecognized first symbol. An unmasked non-station symbol is never converted to a destination. A single station answer requires two permitted choices. We follow the original rule for ties even when the writer chose an immediate stop.

The unmasked winner equality code is a local index. The first raw vocabulary winner encountered across the 161 trials of one history has index zero, the next unseen one has index one, and so on. This allows checking changes in the top vocabulary ID without exporting non-station text. The raw_a and raw_b characters encode the quotient and remainder upon division of this index by 23, with the same alphabet. The argmax ID and near-tie flag are different data. These local indices have no meaning between histories. The writer does not see any of these codes.

Each record in the comparison table pairs two interventions at the same history, origin index and scoring stage. When one is Conflict the two targets can differ. Its attempted gain or loss is a descriptive transition between trial outcomes. Use same_task equal to one for a common-target comparison. For oracle columns on an actual second leg, ask only if its true answer can be elicited. In a Text, Clear or Cold row the experimenter can even choose a false origin. A resulting success does not establish generalization.

## Exact assignment bounds

For every service s the map from origin to destination is a bijection. Undo it on each valid output, leaving failures as failures. The resulting row has a value i in column d precisely when the input indexed by d would succeed if intended for origin i. Summing these binary tests over the histories gives a nonnegative integer matrix W. A shared permutation P earns

    sum_i W[i, P[i]].

The code uses a shortest augmenting path version of the Hungarian method, following the assignment formulation of [Kuhn](https://doi.org/10.1002/nav.3800020109) and [Munkres](https://doi.org/10.1137/0105003). It stores a primal permutation and two integer arrays u and v. Check each entry of W against u[i] + v[d]. If all are at most that sum, summing over any permutation gives the upper bound sum(u) + sum(v). If the stored permutation attains it, that assignment is optimal. This check is independent of the algorithm finding the permutation. In the mapping table gain is the total correct under the optimal permutation. Subtract fixed to obtain its improvement.

For each row the number of different usable outputs is the exact individualized optimum, by an injection assigning each reachable output a distinct input. For a uniform random global permutation the expected score is the number of valid outputs divided by 23. Hence the global optimum is at least this value. Each level must satisfy

    direct ≤ global ≤ by-service ≤ individualized ≤ valid.

No directed correspondence is tested by Conflict. Sentinel −1 marks inapplicable permutation entries. A small number of distinct winners bounds attainable correctness under the stated single-use changes. It gives no such guarantee about the logits, multiple reads, a learned new voltage code or other state components.
