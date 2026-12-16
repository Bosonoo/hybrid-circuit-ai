# Round three • testing changes to the circuit

[Clock](#r3k--the-same-evidence-at-different-speeds) · [v1.1 stress test](#r3d--whose-name) · [Link exchange](#r3p--two-roles)

[Registrations and predictions](../LOG.md) · [Scores](../RESULTS.md) · [Spending](../COSTS.md)

The previous round's single companion and the separate v1.1 language and pen model are different networks. Results on either stay separate. Only new training comparisons with matched controls can decide a new architecture. Numbers below are in seed order 1 / 2 / 3. Scripts run in this directory with Python 3.13, PyTorch 2.14.1 and NumPy 2.5.5. Use `python -I -B -u` before each entry point. The local private directory is `~/Documents/data/chatgpt-v1/round3` unless redirected. No checkpoints in Git.

## R3K • the same evidence at different speeds

[Independent reset calculation](clock_check.py) · [80 reproduced rows and numerical tests](results/R3K.json)

The owner's toy program and CSV were available before forecasting. Their SHA-256 prefixes are `10a4202be0c30a2f` and `1eef816dbdaa8ee2`. Run the supplied program to a fresh CSV with one CPU thread, then `clock_check.py --reference original.csv --fresh fresh.csv --out results/R3K.json`. The files themselves stay private. Run the extension alone with `clock_check.py --numerics --out check.json`.

The toy writes four facts and revises one. It then presents 120 blocks of distractors, six of which also count as new facts, to four banks of 64 or 256 rows with 24 values apiece. There are 96 synthetic worlds per seed and 16 possible labels. Keys, codes, timing, readout and oracle and leaky event masks are supplied. The 10 Hz and 100 Hz streams repeat identical signals over the same twelve seconds. With 64 rows the mean fell from 88.19% to 8.68% correct at the higher rate. Time scaling kept 88.19%. All numeric fields of all 80 rows agreed exactly. This is a repeat of a known numerical example. It tests no learned gate or language ability.

A new check covers v1.1's ordering of operations. Write fraction a includes the last key. Reset r takes a link to 0.5 **after** writing. Over one full step, new evidence has weight (1−r)a and rest has weight r. Let u be their sum. Over d reference intervals replace u by 1−(1−u)^d while keeping those two weights in the same ratio. Zero elapsed time or u=0 leaves charge unchanged. For frozen drives this gives the same endpoint on unequal substeps too. Maximum discrepancies were 7.77e−16 on all seeds, within bounds. Splitting write and reset separately missed by up to 0.08073 / 0.09518 / 0.08666 on these random stress inputs. Both forecasts held. Resampling whole characters, advancing the previous key or recalculating recurrent signals changes the problem. There is no reason to slow distinct characters in v1.1 on this evidence alone.

## R3D • whose name?

[Inference](stream_cfb.py) · [Transcript check](sample_check.py) · [Fixture](results/R3D_sample.json) · [World and scoring](long_visit.py) · [Seed 1](results/R3D_1.json) · [Seed 2](results/R3D_2.json) · [Seed 3](results/R3D_3.json)

Set `CIRCUIT_NETS` to the private run3 tar. Run `sample_check.py` then `long_visit.py`. The reader uses the three 5,009,543-parameter CFB models from [the published run3](https://github.com/Bosonoo/hybrid-circuit-ai/tree/48fda5cece46f08a745b438f975d94fcc64514dc/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/run3). It starts at rest. The first reader build stopped before scoring because the conductance mask needed applying to both rails. The corrected implementation matched every saved greedy sample, 18/18 on each, including Alice instead of Rex on seed 2. Agreement on a fixture checks compatibility, not numerical identity.

The original result of 94.09 / 92.05 / 92.92% for told items used easier, randomly mixed sessions. Its test gave the real transcript before each next character. Getting an entire line right under this scoring is equivalent to greedy generation from the same prefix. A wrong earlier line can affect **later** answers. This harder panel changes the distribution too. Practice offered 1–3 personal facts drawn from nine fields when that topic was present. Here every conversation fills five name fields out of six, corrects two, includes the light, cups and counting, and edits a shape to one of 16 withheld combinations. The order is fixed with shuffled roles and values, 64 sessions per seed from the same panel, 48 turns each. It is a test of competition among similar memories, not a direct rerun of the published benchmark.

| Exact whole replies (%) | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| All, with model history | 73.83 | 70.02 | 74.94 |
| Known 11+ turns back, reference history | 45.31 | 33.98 | 45.61 |
| Known 11+ turns back, model history | 45.80 | 34.47 | 45.31 |
| Name, reference history | 14.06 | 8.59 | 12.50 |
| Name, model history | 21.75 | 17.06 | 18.49 |
| Unknown, model history | 60.94 | 65.31 | 76.56 |
| Draw from memory, model history | 95.31 | 69.27 | 97.92 |

All three missed my forecasts for delay, unknowns and a five-point feedback penalty. Only seeds 1 and 3 reached my drawing forecast. No 96-character cap hit. There are 1,024 delayed queries, 768 name questions, 320 unknowns and 192 drawings per seed. See JSON for paired per-turn correctness, all categories and example errors. The low name score under both histories suggests looking at how a value gets linked to its role. It does not by itself prove address collisions. No matching GRU received v1.1 practice. This is a diagnostic of those saved models only.

## R3P • two roles

[Code](name_source.py) · [Seed 1](results/R3P_1.json) · [Seed 2](results/R3P_2.json) · [Seed 3](results/R3P_3.json)

Run `name_source.py` with the same archive as R3D. Use 128 cases per seed, 64 pairs with the first value changed. Say the dog's name then the cat's, or reverse them. All names have three letters and distinct initials within a pair. Each question has its own continuation from the reference transcript. The 48-character cap was never hit.

| Correct or specified response out of 128 | 1 | 2 | 3 |
|---|---:|---:|---:|
| Only one name | 128 | 128 | 128 |
| Donor answer after exchanging only link matrices | 128 | 128 | 128 |
| Ask for first after both | 54 | 0 | 24 |
| Wrongly give second when asked for first | 74 | 128 | 104 |
| Ask for second after both | 75 | 128 | 105 |
| First using alternate question | 54 | 0 | 25 |
| Admit the friend's name is unknown | 128 | 128 | 128 |

The first and second questions read very similar addresses immediately before the first name character. The intersection of their probability vectors was at least .85 for every head averaged over cases. To check the direct path, save each key, value, write gate and effective reset. For each prior value use its surviving write (1−reset) × gate × previous key, multiplied by all subsequent retention fractions up to the read. Contract each row with the final query key. Add reset and initial state contributions. This recovers the actual raw read before the null divider within 5.66e−7 / 4.81e−7 / 6.23e−7. Average direct weight on the first teaching pair was .154 / .039 / .167 and on the second .290 / .299 / .252. The remaining weight includes the question, answer prefix and rest. The read analysis forces the correct answer stem. It does not estimate the importance of each head to the logits or the effect of changing earlier drives. The link exchange changes the live state before a greedy answer. All registered predictions held. As in R3D this probes existing weights only.

## R3M • privileged role control

[Code](map_links.py) · [Seed 1](results/R3M_1.json) · [Seed 2](results/R3M_2.json) · [Seed 3](results/R3M_3.json)

Run `map_links.py`. The same saved CFB checkpoints take the R3D-style panel with new cases. A uses their original addresses. The diagnostic supplies a role number extracted from the user's line in the testing harness for J and X. This is privileged, never an inference result for learned routing. J rotates a key by nine positions per role within 64 rows. X uses the product of a context one-hot and the existing key, 512 rows in each of four heads (49,152 link numbers versus 6,144). No extra trained parameters. In both, the previous address still determines the next write. All rows share the original reset. The one set of cell voltages and the loop remain continuous.

| Percent exact | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Names A / J / X | 21.75 / 6.12 / 38.15 | 17.32 / 6.38 / 99.74 | 18.23 / 14.84 / 100 |
| Unknown A / X | 62.81 / 98.75 | 64.69 / 100 | 80 / 100 |
| Draw A / X | 93.75 / 87.50 | 68.23 / 89.06 | 98.96 / 100 |
| Count A / X | 57.81 / 53.13 | 71.35 / 100 | 73.44 / 77.60 |
| Light A / X | 98.44 / 30.47 | 100 / 100 | 100 / 100 |

X met the forecast on two seeds. Seed 1 missed the name and drawing predictions and also lost most light answers. All seeds hit the X unknown, count and J deficit predictions. This supports testing context-specific writes and resets. It does not establish that the model can learn context assignment or that expansion by itself is enough.
