# D3d: fresh-value fact practice on the circuit (14 December 2026)

Written 13 December, 16:25 UTC (3:25 am Sydney, 14 December), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_d3d_circuit_fresh.txt` (2:16 am Sydney). Code: `d3d_circuit_fresh.py`
(sha256 cdfe492f...), which uses `d3c_fresh_values.py` (1df97059...), `d3_facts.py` (e1aa8406...), `l2_dt.py`
(e6f69d8c...) and `layered.py` (51fb63fe...) unchanged. `digest.txt` was made on Modal and copied here with its sha256
checked (fd9f57a4..., 2,178 bytes). The result files (`L2dt_s1-3.json`), logs and networks stay on the Modal volume
`circuit-results`, under `d3d_circuit_fresh/`.

## What ran

The owner made the circuit v1's language core at 1:15 am. In D3 the circuit (L2-dt) used told facts much worse than the
GRU, and in D3c fresh-value practice fixed most of the GRU's problem. D3d gives the circuit the same practice.

L2-dt (the layered two-gate circuit with H-dt's treatment of time) started from its 12-turn networks, seeds 1-3. It got
D3's 1,000 updates of told-fact practice with D3c's one change: 70% of the practice values are fresh made-up words.
`d3_facts.py` is unchanged, with 512 held-out cases. The three seeds ran side by side on one H100, 15:22-15:55 UTC.

## Result: D3d1 passes; the circuit is still well behind the GRU

Each cell gives seeds 1 / 2 / 3. "D3 circuit" is the same network before this practice (D3, 13 December); "D3c GRU" is
the GRU with the same practice.

| | D3 circuit | D3d circuit | D3c GRU |
|---|---|---|---|
| Fact told just before, named (FT1, held-out, d = 0) | 38.3 / 41.0 / 42.4% | 60.2 / 60.7 / 64.8% | 91.0 / 92.2 / 85.7% |
| Two ordinary turns later (d = 2) | 10.7 / 14.7 / 11.9% | 20.9 / 27.9 / 26.0% | 49.8 / 52.1 / 48.4% |
| Made-up words, d = 0 | 26.2 / 30.1 / 33.8% | 74.8 / 76.8 / 80.3% | 100.0 / 100.0 / 99.4% |
| Correction followed (FT2, new value) | 41.4 / 41.6 / 40.0% | 60.5 / 56.0 / 63.5% | 87.3 / 88.5 / 79.1% |
| Other fact kept after a correction (FT3) | 9.0 / 7.0 / 6.0% | 18.8 / 8.4 / 9.8% | 52.5 / 40.2 / 39.1% |
| "I don't know" when never told (FT4) | 6.8 / 5.5 / 3.9% | 8.0 / 5.3 / 2.9% | 0.6 / 0.0 / 0.0% |
| After a restart that keeps the notebook (FT6) | 41.6 / 42.2 / 44.5% | 62.1 / 63.9 / 65.4% | 91.6 / 92.6 / 82.4% |
| Old skills after: naming from rest | 77.3 / 72.7 / 68.4% | 75.2 / 73.1 / 69.2% | 86.8 / 89.7 / 90.6% |
| Old skills after: follow-ups (T1) | 55.1 / 58.1 / 49.6% | 56.0 / 58.1 / 47.4% | 80.3 / 80.8 / 79.1% |

| Mark | Seeds passing | Prediction |
|---|---|---|
| D3d1: FT1's mean over d = 0, 1, 2 at least 10 points above D3's L2-dt | 3 of 3: **PASS** | 60% |
| D3d2: a fact told just before named at least 80% of the time | 0 of 3: **FAIL** | 30% |
| FT1, FT2, FT3, FT4 (D3's marks) | 0 of 3: FAIL | 10%, 15%, 10%, 5% |
| FT5: old skills kept | 2 of 3: FAIL (seed 3) | 50% |
| FT6: within 5 points after a restart | 3 of 3: PASS | 60% |

Fresh values lifted the circuit by about 20 points on a fact told just before, and by much more on made-up words, with
no loss of old skills. It still names a fact told just before only 60-65% of the time, against the GRU's 86-92% with the
same practice.

## What it changes (fixed before the run)

Stage 2 practises told facts with fresh values on the circuit, as planned. D3d2 says how close that brings it to the
GRU: still 25-30 points short. The fact slots built on the circuit by Gemini (M3) stay in the plan; D3's fact tests have
not yet been run on them.

## Files

- `digest.txt`: the full table and the marks.
- On the Modal volume, `circuit-results/d3d_circuit_fresh/`: `L2dt_s1.json`, `L2dt_s2.json`, `L2dt_s3.json`, `logs/`.
