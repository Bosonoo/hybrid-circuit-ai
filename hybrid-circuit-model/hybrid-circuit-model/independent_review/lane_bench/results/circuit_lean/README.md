# C2d: the circuit pointer on the real pixel bench, through front-end lanes

Written by Claude (an AI assistant made by Anthropic) on 14 December 2026. Pass marks:
`pass_marks_c2d_circuit_pointer_lanes.txt` (06:05 UTC, before any run; NOTES 1-5). Script:
`vision_circuit_lean.py`. Every figure here is from `digest.txt` in this folder (sha256 313eb7e7..., the same as
the copy on the rented machine); the marks were worked out from it by a script.

## The question

Earlier tests fed the layered circuit 3,074 raw lanes of pixels and it could not point: C2c's circuit reached
55% of targets. CH1 then showed that on clean lanes the circuit points as well as a GRU. C2d asks whether that
carries to the real bench (Y8's screen, practice and tests) when small front ends turn the pixels into a few
lanes and the circuit gets only those.

## What ran

- **Front ends**, trained once and frozen: WHERE (V9f's, on the outer view) and FOVEA (new, on the sharp eye).
- **World PIX** (14 lanes): the hand, V9f's target slot, the sharp eye's offset. Arms: a GRU (G), the circuit
  (L0), the circuit with receptor banks (LB).
- **World PIXF** (42 lanes): no slot. The WHERE front end's map goes in directly and the network has to keep
  the place itself. Arms: G, LB, and LB with hold cells (LBH).
- Seeds 1-3, 18 runs, 1,500 updates each (DAgger), processors only. Test T-E50: 600 fresh streams of 1,500
  ticks, the network driving alone.

## Result (T-E50, seeds 1, 2, 3)

| World | Arm | Targets reached within 2 s | Stop error, px | Still in quiet stretches |
|---|---|---|---|---|
| PIX | G | 92.25, 91.96, 92.18% | 0.55, 0.55, 0.56 | 99.70, 99.70, 99.70% |
| PIX | L0 | 92.53, 92.50, 92.53% | 0.80, 0.65, 0.69 | 99.67, 99.73, 99.73% |
| PIX | LB | 92.69, 92.47, 92.64% | 0.48, 0.38, 0.54 | 99.70, 99.70, 99.70% |
| PIXF | G | 97.48, 95.18, 97.20% | 0.41, 0.42, 0.42 | 85.27, 99.64, 99.58% |
| PIXF | LB | 98.57, 99.02, 98.98% | 0.50, 0.50, 0.45 | 99.38, 99.28, 99.22% |
| PIXF | LBH | 98.60, 96.99, 98.19% | 0.47, 0.56, 0.41 | 99.38, 96.36, 99.32% |

For comparison, on the same bench: C2c's circuit on raw lanes 55.4%, 1.44 px, 67.3%; V9f's GRUs on raw lanes
with the slot 92.8-94.6%, 0.57-0.60 px, 91.4-92.9%.

| Mark | What it asked | Verdict | My chance beforehand |
|---|---|---|---|
| V | Each world's GRU reaches 80% | pass, both worlds | 75% and 60% |
| P1 | A circuit arm reaches 90%, stops within 1.0 px, still in 90% of quiet stretches | pass (L0 and LB on PIX, LBH on PIXF) | 15% |
| P2 | The circuit is level with the GRU on the same lanes | pass, both worlds | 45% |
| P3 | Far past C2c on PIX | pass | 75% |
| P4 | Hold cells add 20 points on PIXF | fail (they add nothing: LB alone reaches 98.6-99.0%) | 40% |

## What it means

- **The circuit meets the pointer gate on real pixels.** It does so on every seed, with or without receptor
  banks, level with a GRU given the same lanes. The earlier failures came from feeding it raw pixels, not from
  the circuit.
- **The slot is the ceiling in PIX.** All three PIX arms sit at 92.0-92.7%: a network cannot reach a target the
  slot never held.
- **Without the slot the circuit does better.** Given the WHERE front end's map directly, the circuit with banks
  reaches 98.6-99.0%, more than the GRU on those lanes and more than any arm through the slot. It keeps the
  place itself.
- **Hold cells were not needed here.** That differs from CH1's toy, where they were. P4 failed for that reason.
- My guesses were too low on every arm (by 5 to 39 points).

## Limits

- The front ends were trained once (seed 1) and frozen for all runs.
- No arm reaches a target that is already on the screen at power-on (0%, one arm 1.26%).
- PIXF's GRU on seed 1 moves in 15% of quiet stretches. No circuit arm does that.
- This is a pointer on its own. It does not test pointing inside one circuit with words or drawing.

## How it ran

One rented vast.ai machine (32 processor cores, USD 0.138 an hour), all 18 runs at once from 07:44:18 UTC; they
ended between 12:02:40 and 12:43:44 UTC, every one cleanly. A first start on Modal at 06:56 UTC was cut off
when that workspace reached its USD 1 limit (NOTE 3 in the pass marks).

## Files

- `digest.txt`: every arm, seed and test.
- On the rented machine only: the 18 training logs, 36 result files and the networks.
