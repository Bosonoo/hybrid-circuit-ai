# F2b: how the GRU core should grow to v1's size (13 December 2026)

Written 13 December, 08:35 UTC (7:35 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_f2b_gru_shape.txt` (07:52 UTC). Code: `f2b_gru_shape.py`
(sha256 080a2ca7...), which runs `scaling_v1.py` unchanged. Ran on two Modal H100s, 07:49-08:29 UTC.
`digest.txt` was made on Modal and copied here with its sha256 checked (73521fed..., 1,217 bytes). The result files,
logs and networks stay on the Modal volume `circuit-results`, under `f2b_gru_shape/` and `work_scaling/`.

## Why

F2 trained the one-layer GRU at three sizes on 400 million characters. Its 28M GRU ended worse than its 7.4M one
(1.0851 against 1.0013 bits a character), with a higher training loss too, so it under-trained. v1's core is the GRU
with the copy path, so the question for v1 was how to build it at 28M numbers.

## Result

| Arm | Shape | Held-out bits a character | At 100M characters | At 200M |
|---|---|---|---|---|
| G1q | one layer (hidden 3,012), lr 0.0005 | **0.9178** | 1.1625 | 1.0329 |
| G1h | one layer, lr 0.001 | 0.9289 | 1.1354 | 1.0266 |
| G2 | two layers (hidden 1,749), lr 0.002 | 1.3422 | 1.6005 | 1.4612 |
| G3 | three layers (hidden 1,357), lr 0.002 | 1.8584 | 3.8084 | 2.6898 |
| F2's | one layer, lr 0.002 | 1.0851 | | |

- **GB1 passes:** a 28M GRU beats F2's 7.4M one by 0.08 bits (0.9178 against 1.0013).
- **The best arm is G1q,** one layer at a quarter of F2's learning rate. I gave it 10%.
- The deeper GRUs were tried only at F2's learning rate, 0.002, which is too high for them: the three-layer one
  stalled near 3.8 bits for its first quarter. A deeper GRU at a lower rate was not tried.

## What it means

- By the rule fixed before the run, v1's core takes G1q's shape and learning rate: one GRU layer of 3,012 units,
  learning rate 0.0005.
- F2's failed SC0 came from the learning rate, not from size: at a lower rate the 28M GRU gains 0.19 bits over the
  2.1M one. F2's 2.1M and 7.4M GRUs also ran at 0.002 and may not be at their best either, so F2's scaling verdict
  (SC2) stays open.
- Speed: two of these runs shared one H100 at 0.054 s an update of 16,384 characters each, about 300,000 characters a
  second per run. Stage 1's 4B characters take under 4 hours.
