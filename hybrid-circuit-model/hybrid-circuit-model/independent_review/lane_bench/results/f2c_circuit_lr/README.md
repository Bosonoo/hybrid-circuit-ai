# F2c: the circuit's learning rate at two sizes (14 December 2026)

Written 13 December, 17:28 UTC (4:28 am Sydney, 14 December), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_f2c_circuit_lr.txt` (2:16 am Sydney). Code: `f2c_circuit_lr.py` (sha256
89fee918...), which runs `scaling_v1.py` (ef868531...) unchanged. `digest.txt` was made on Modal and copied here with its
sha256 checked (65ed3a6a..., 1,485 bytes). The result files (`L2_w3001_s1.json` to `L2_w3006_s1.json`) and logs stay on
the Modal volume `circuit-results`, under `f2c_circuit_lr/`.

## What ran

v1's core is the circuit (the owner's decision, 1:15 am), and F2 had trained it only at a learning rate of 0.02. F2c asks
which rate suits each size before Stage 1 is paid for: does a lower rate help the larger circuit, and does size pay when
each size has its best rate?

`scaling_check.py`'s layered circuit (L2LM) trained on the first 100 million characters of TinyStories through
`scaling_v1.run`, with F2's cosine schedule fitted to 6,103 updates of 128 x 128 characters. One seed per arm, since this
picks a rate.

- A1-A3: width 524 (7,418,002 numbers) at lr 0.02, 0.008 and 0.003, side by side on one L40S.
- B1-B3: width 1048 (28,007,010 numbers) at the same rates, side by side on one H100.

## Result: lr 0.02 is best at both sizes, and the larger circuit gains only 0.009 bits

| Arm | Width | lr | Held-out bits/char at 2,000 / 4,000 / 6,000 / 6,103 updates | Final |
|---|---|---|---|---|
| A1 | 524 | 0.020 | 1.4848 / 1.3840 / 1.3544 / 1.3532 | **1.3532** |
| A2 | 524 | 0.008 | 1.6958 / 1.5658 / 1.5348 / 1.5345 | 1.5345 |
| A3 | 524 | 0.003 | 2.1322 / 1.8896 / 1.8444 / 1.8437 | 1.8437 |
| B1 | 1048 | 0.020 | 1.4718 / 1.3733 / 1.3451 / 1.3442 | **1.3442** |
| B2 | 1048 | 0.008 | 1.6819 / 1.5558 / 1.5254 / 1.5249 | 1.5249 |
| B3 | 1048 | 0.003 | 2.1173 / 1.8739 / 1.8298 / 1.8291 | 1.8291 |

| Mark | Result | Prediction |
|---|---|---|
| LR1: the best 28M arm at least 0.02 bits below B1 | **FAIL**: the best 28M arm is B1 itself | 60% |
| LR2: the best 28M arm at least 0.02 bits below the best 7.4M arm | **FAIL**: 0.009 bits below | 45% |

- The higher the rate, the better, at both sizes. 0.02 was the highest rate tested, so the best rate may be higher still.
- The 28M circuit's lead is small: 0.009 bits here, and 0.012 in F2 on 400 million characters (1.1641 against 1.1523).
- Not explained: at lr 0.02, both sizes ended about 0.04 bits worse than F2's runs had reached after the same 100
  million characters (1.3146 and 1.3031), although F2c's schedule had fully decayed by then.

## What it changes (fixed before the run)

LR2 failed, so Stage 1 trains the 7.4M circuit at lr 0.02, at about a quarter of the cost of the 28M one, and the owner's
USD 500 after v1 goes to more and better text instead of size. Each size uses its best rate from here on. The size is
confirmed with three seeds before Stage 1 is paid for.

## Speed

Three arms side by side were slow. The 7.4M arms took 1.14 s an update on the L40S, and the 28M arms 0.90-0.95 s on the
H100. In F2, two runs per H100 took 0.153 s (7.4M) and 0.263 s (28M). The cause was not measured; the three runs shared 4
CPU cores. The two jobs cost about USD 3.90 (L40S, 1.97 h) and USD 7.00 (H100, 1.63 h).

## Files

- `digest.txt`: the table and the marks.
- On the Modal volume, `circuit-results/f2c_circuit_lr/`: `L2_w3001_s1.json` to `L2_w3006_s1.json` (A1-A3, B1-B3) and
  `logs/`.
