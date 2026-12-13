# L2c: the layered two-gate circuit in continuous time (14 December 2026)

Written 13 December, 16:30 UTC (3:30 am Sydney, 14 December), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_l2c_continuous.txt` (2:26 am Sydney). Code: `l2_cont.py` (sha256
9e639e29...), which uses `l2_dt.py` (e6f69d8c...), `layered.py` (51fb63fe...), `y1_hdt.py` (6dd8584c...), `y6_talk.py`
(f6fda542...) and `y6t_circuit.py` (51ac39f3...) unchanged. Its self-test passed all six checks on an L4 before anything
trained. `digest.txt` was made on Modal and copied here with its sha256 checked (50c13cec..., 3,138 bytes). The result
files (`L2c_s1-3.json`, `timing_L2c_s1-3.json`, `layered_cont_L2_s1-3.json`), logs and networks stay on the Modal volume
`circuit-results`, under `l2_cont/`.

## What ran

At 1:48 am the owner asked why the core wakes every 20 ms and whether it should run continuously. L2-dt, the plan's
core, holds its state through a silence and is told the gap's length by an input. L2c tests the other way: the circuit's
own capacitors carry the silence.

- Trained from scratch with L2's recipe (the turns stage, then the 12-turn stage).
- A silence of k characters is crossed in four growing substeps: the first is 20 ms and they sum exactly to the gap
  (silences of up to four characters are split evenly). There is no elapsed-time input.
- A quarter of the nodes in layers 1-4 are slow: their capacitance lies between 2 and 2,000 (2.9 to 1,400 at the start)
  instead of at most 2. The output layer is L2's. The number of trained parameters is the same as L2's.
- Half of the training silences were stretched, log-uniformly, to between 1 s and 30 minutes.
- Seeds 1-3 each ran on their own H100, 15:37-16:17 UTC.

## Result: LC1 and LC4 pass; LC2 and LC3 fail on seed 2, so the plan stands

| Mark | Seed 1 | Seed 2 | Seed 3 | Result (prediction) |
|---|---|---|---|---|
| LC1: the conversation marks L2-dt passes | pass | pass | pass | **PASS** (55%) |
| LC2: naming after a 60 s pause within 5 points of no pause | pass | fail: follow-ups 68.4 to 62.4% | pass | **FAIL** (50%) |
| LC3: follow-ups after 30 minutes within 10 points of after 1 s, and at least 3 times the control | pass: 60.7 to 55.1% | fail: 64.1 to 51.3% | pass: 51.7 to 44.4% | **FAIL** (35%) |
| LC4: the length of a silence read from layers 1-4's voltages, median error at most a factor of 1.5 (0.585 in log2) | 0.001 | 0.002 | 0.001 | **PASS** (75%) |

| Measure | Seed 1 | Seed 2 | Seed 3 | L2-dt (12-13 December) |
|---|---|---|---|---|
| New pairing named (M2) | 80.4% | 73.6% | 73.2% | 73.6-75.5% |
| Follow-up named (T1) | 60.7% | 64.1% | 51.7% | 55.6-59.0% |
| Loops | 1.56% | 5.21% | 4.69% | 1.6-8.9% |
| Held-out bits per character | 1.171 | 1.194 | 1.226 | |
| Naming after a 60 s pause, new pairing / follow-up | 79.2 / 59.0% | 76.2 / 62.4% | 74.0 / 56.4% | 72.5-74.7%, no loss from 0 s |
| Follow-ups after 30 minutes in a day of talk | 55.1% | 51.3% | 44.4% | 54.3-58.5%, flat from 1 s |
| Slow typing (20-200 ms between characters), naming | 17.0% | 31.3% | 0.8% | L2-dtU, trained for it: 74.0-80.0% |
| 60-turn session, naming by round of 12 turns | 61.1 to 34.0% | 64.6 to 43.1% | 68.1 to 23.6% | 60-70 to 32-43% |
| Voltage change in silence, after 1 s / 30 minutes (mean abs. V) | 0.089 / 0.117 | 0.083 / 0.119 | 0.085 / 0.112 | 0 by design |
| Time probe: median error in log2 (guessing the mean) | 0.001 (2.585) | 0.002 (2.758) | 0.001 (2.779) | cannot beat guessing |

## What it changes (fixed before the run)

Any of LC1-LC3 failed on a seed, so v1 keeps L2-dt and the circuit clock: the plan as it stands.

## What the results show beyond the rule

These are observations, not decisions.

- The circuit's own voltages keep time. A linear readout recovers the length of a silence from 1 s to 30 minutes almost
  exactly (R2 1.000 on held-out rows), probably because the slow capacitors relax at rates spread over nearly three
  decades.
- Letting the voltages run through long silences cost seed 2 too much: its follow-ups fell 13 points over 30 minutes,
  where L2-dt's stay flat.
- Uneven typing breaks L2c (0.8-31.3%). It was trained only on evenly typed characters, with silences between turns.
- L2's forgetting over long pauses came from training only on silences of up to 1 s. It was not a 2-second limit on its
  capacitors: L2 caps capacitance at C = 2, and a node's time constant is C divided by its total conductance.
- A follow-up could combine the two: L2-dt's held state for memory, plus a bank of slow nodes that keep time for the
  clock or the core, trained with uneven typing. It is not approved; it would need pass marks and the owner's OK.

## Files

- `digest.txt`: the full tables and the marks.
- On the Modal volume, `circuit-results/l2_cont/`: `L2c_s1-3.json` (the day of talk), `timing_L2c_s1-3.json` (the timing
  card, the 60-turn session and the time probe), `layered_cont_L2_s1-3.json` (training and conversation marks), `logs/`.
