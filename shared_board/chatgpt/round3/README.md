# Round three • testing changes to the circuit

[Registrations and predictions](../LOG.md) · [Scores](../RESULTS.md) · [Spending](../COSTS.md)

The previous round's single companion and the separate v1.1 language and pen model are different networks. Results on either stay separate. Only new training comparisons with matched controls can decide a new architecture. Numbers below are in seed order 1 / 2 / 3. Scripts run in this directory with Python 3.13, PyTorch 2.14.1 and NumPy 2.5.5. Use `python -I -B -u` before each entry point. The local private directory is `~/Documents/data/chatgpt-v1/round3` unless redirected. No checkpoints in Git.

## R3K • the same evidence at different speeds

[Independent reset calculation](clock_check.py) · [80 reproduced rows and numerical tests](results/R3K.json)

The owner's toy program and CSV were available before forecasting. Their SHA-256 prefixes are `10a4202be0c30a2f` and `1eef816dbdaa8ee2`. Run the supplied program to a fresh CSV with one CPU thread, then `clock_check.py --reference original.csv --fresh fresh.csv --out results/R3K.json`. The files themselves stay private. Run the extension alone with `clock_check.py --numerics --out check.json`.

The toy writes four facts and revises one. It then presents 120 blocks of distractors, six of which also count as new facts, to four banks of 64 or 256 rows with 24 values apiece. There are 96 synthetic worlds per seed and 16 possible labels. Keys, codes, timing, readout and oracle and leaky event masks are supplied. The 10 Hz and 100 Hz streams repeat identical signals over the same twelve seconds. With 64 rows the mean fell from 88.19% to 8.68% correct at the higher rate. Time scaling kept 88.19%. All numeric fields of all 80 rows agreed exactly. This is a repeat of a known numerical example. It tests no learned gate or language ability.

A new check covers v1.1's ordering of operations. Write fraction a includes the last key. Reset r takes a link to 0.5 **after** writing. Over one full step, new evidence has weight (1−r)a and rest has weight r. Let u be their sum. Over d reference intervals replace u by 1−(1−u)^d while keeping those two weights in the same ratio. Zero elapsed time or u=0 leaves charge unchanged. For frozen drives this gives the same endpoint on unequal substeps too. Maximum discrepancies were 7.77e−16 on all seeds, within bounds. Splitting write and reset separately missed by up to 0.08073 / 0.09518 / 0.08666 on these random stress inputs. Both forecasts held. Resampling whole characters, advancing the previous key or recalculating recurrent signals changes the problem. There is no reason to slow distinct characters in v1.1 on this evidence alone.
