# CH1: the circuit hand on a toy pointer world (14 December 2026)

Written 14 December, 06:00 UTC (5:00 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the script existed: `pass_marks_ch1_circuit_hand_toy.txt` (3:40 pm Sydney, with NOTES 1-3).
Code: `hand_toy.py` (sha256 1f5b893f...). The 18 runs ran on Modal's processors, two cores each, all at once, from
05:34:56 to 05:57 UTC (torch 2.15.0, Python 3.12, the repository at fa50b63 with `hand_toy.py` added). Every run ended
with exit code 0. `digest.txt` was made on Modal (sha256 017822a2..., 2,018 bytes); the copy here was rebuilt from the
reported numbers with the same code and is byte for byte the same. The 18 result files and the logs stay on the Modal
volume (`results/hand_toy/`, `logs/`). No network was saved. Cost: about USD 0.70 of Modal credit.

## What was asked

The circuit failed three times as the pointer's controller (39%, 3.6% and 55% of targets; the GRU 93-99%). CH1 asked
two things on Y8's pointer world with the screen taken away, where the network sees only clean lanes:

1. Does a receptor bank on the wires that carry levels let the layered circuit steer (world LIT, where the slot is
   given)?
2. Can hold cells behind switches keep a flashed place for about a second while the hand moves (world FLASH)?

## Result

| Mark | Result | Seeds 1 / 2 / 3 | My chance beforehand |
|---|---|---|---|
| V-LIT: the GRU reaches 90%, stops within 1.0 px, stays still 90% | PASS | 100 / 100 / 100%; 0.35 / 0.47 / 0.35 px; 100% | 90% |
| V-FLASH: the same in FLASH | PASS | 100 / 100 / 100%; 0.42 / 0.46 / 0.46 px; 100% | 70% |
| A1: the circuit with banks (LB) meets the same three in LIT | PASS | 100 / 100 / 100%; 0.48 / 0.49 / 0.49 px; 100% | 45% |
| A2: the circuit without banks (L0) misses at least one of them | **FAIL** | L0 met all three: 100 / 99.9 / 100%; 0.43 / 0.47 / 0.48 px; 100% | 80% |
| B1: hold cells (LBH) reach 80%, stop within 1.5 px, stay still 80% in FLASH | PASS | 100 / 100 / 100%; 0.46 / 0.45 / 0.49 px; 100% | 25% |
| B2: LBH reaches 20 points more than LB in FLASH | PASS | +28.2 / +30.1 / +24.7 points (LB: 71.8 / 69.9 / 75.3%) | 55% |

My single guesses for seed 1's reach were LIT: G 99, L0 45, LB 90, and FLASH: G 95, LB 15, LBH 65. The results were
100, 100, 100 and 100, 71.8, 100. I was too hard on the plain circuit and on the hold cells.

## What it means

- **Given clean lanes, the layered circuit is a good pointer controller.** With or without banks it reached every
  target, stopped within half a pixel and never moved without a target. That matches the GRU, which no circuit had
  done on a closed-loop reaching task (C2, C2b and C2c reached 39%, 3.6% and 55%).
- **The bank was not what was missing.** L0 reads each level through one gate and still passed everything, so my
  reading of C2b and C2c (that single gates on the level wires explain their failure) is not supported here. By the
  rules fixed beforehand (3 and 5), no GPU run follows from CH1 on that ground. The bank did lower the practice loss
  (move 0.028-0.034 against 0.092-0.096; velocity 0.0006-0.0009 against 0.0071-0.0076), but the marks were already
  at their ceiling without it.
- **So what broke C2b and C2c is more likely what they were fed.** Their few useful lanes (4 for the hand, 5 for the
  slot) sat among 3,072 raw ones, each starting with about 1/700 of a layer's input conductance, and the last pixels
  of a reach had to be read from 1,024 raw brightness lanes. CH1 had none of that. This is now the thing to test on
  the real bench: pixels through small shared front ends, clean lanes into the circuit.
- **Hold cells work.** A latching copy of the 'where' lanes behind learned switches took the circuit from 70-75% to
  100% on every seed. The switches ended 0.991-0.997 open at a flash and 0.001-0.008 open at rest (they started at
  0.00002 at rest, so training loosened them; over one second that still loses little). By rule 4 the hold cells go
  onto the real bench as their own arm, in place of the rule-written slot.
- **Without hold cells the circuit still reached 70-75%**, where I guessed 15%: its slow nodes carry some trace of the
  flash for a second. C2b's 3.6% was therefore not only a missing memory either.

## What it does not show

CH1 has no pixels and an ideal front end; the hold cells start wired (cell k follows lane k) and hold one place for
about a second. A pass shows the circuit can steer and hold on clean lanes. Whether it points on the real bench is
the next test, C2d (`pass_marks_c2d_circuit_pointer_lanes.txt`).

## Files

- `digest.txt`: the table of all 18 runs.
- On the Modal volume: `results/hand_toy/<world>_<arm>_s<seed>.json` (test numbers and the practice log of each run)
  and `logs/ch1_<world>_<arm>_s<seed>.log`.
