CROWD PROBE, WHY NAMING FALLS AFTER 12 TURNS: RESULTS FROM MODAL (12 December 2026, 2:40 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe.txt (2:02 pm, before any
run). Code: crowd_probe.py (sha256 bbe4b022...), with l2_dt.py, layered.py and y1_hdt.py. Eval only.

WHAT RAN
- One Modal NVIDIA L4, 2:03 pm to 2:35 pm: the selftest (passed), then nine runs (H, H-dt and L2-dtU, seeds 1-3), then
  the digest. Each run: naming from rest for the 265 new-pairing test questions, and two 60-turn conversations of
  16 takes with 1 s between turns, made of those questions:
    60 different questions in each take, or 12 questions asked five times over in the same order.
- digest.txt was made on Modal and copied here with its sha256 checked (be8a851f093ed2c8..., 1,696 bytes). The
  result files (with naming turn by turn and example answers) stay on the Modal volume, under crowd_probe/.

RESULT
- P1 fails for every network on every seed: with 60 different questions, naming still falls after the first 12 turns.
    first 12 turns -> turns 13-60:  H 76-79% -> 42-71%,  H-dt 75-76% -> 39-56%,  L2-dtU 58-65% -> 34-46%
- 60 different questions and 12 repeated ones give about the same rounds, for example L2-dtU seed 1: 45.3, 43.2, 44.8,
  41.7% against 39.1, 43.8, 44.8, 39.6%. Asking the same questions again is not the cause.
- P2 (the repeated questions fall more than 15 points) holds in 6 of 9 runs.
- Predictions: P1 55% for each network (wrong for all three); P2 70% (held for 6 of 9).
- Read by the rule written before the run: the fall comes from the length of the conversation, or the state built up
  over many turns, not from asking the same questions again.

THE SHAPE OF THE FALL
Naming slides over the first 12-16 turns and then levels off near 40-50%. It is not a cliff at turn 13. Turn by
turn, in blocks of 4 turns, with 60 different questions:
    L2-dtU seed 1  73 53 48 38 | then 38-50 to turn 60
    H seed 1       86 70 72 45 | then 39-61
    H-dt seed 1    84 73 69 53 | then 44-66
Even the first 12 turns name 10-15 points less than the same questions asked from rest (H 76-79% against 86-88%;
L2-dtU 58-65% against 73-80%).

A GUESS TO TEST NEXT (not tested here)
The slide starts after the first 3-4 turns. That is about when the 256-note notebook fills: 256 heard characters are
2-3 turns. With a full notebook, every recall and copy competes with the last 2-3 turns' notes. If that is the
cause, the fix lies in how notes are kept or chosen (recency, paging, clearing at turn boundaries), not in longer
practice. This would explain why L2-dtL did not help. Gemini's notebook tests (notebook_tests.py, the N2/N3 paging of
11 Dec) are the place to start. It matters for v1 because the GRUs and the circuit fall alike: a companion's day is
long.
