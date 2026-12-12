L2-dt, THE LAYERED TWO-GATE CIRCUIT WITH H-dt'S TREATMENT OF TIME: RESULTS FROM MODAL (12 December 2026, 12:50 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dt.txt (11:36 am, before any run;
note added 11:45 am about the first selftest). Code: l2_dt.py (sha256 e6f69d8c...), with layered.py (51fb63fe...).

WHAT RAN
- L2-dt seeds 1, 2 and 3, one Modal NVIDIA L4 each, 11:45 am to about 12:45 pm. Each re-ran the selftest first
  (passed: 64-bit gap between stepping and training's all-at-once pass 7.1e-15 at S = 4 and 4.4e-15 at S = 2).
  Then layered.py's L2 recipe and tests, then timing.py's card and Y1's 60-turn session.
- The comparison: the plain L2 networks of seeds 2 and 3 through the same card and session (stepped through every
  silent character at S = 4, as Gemini's probe did). Seed 1's L2 card is Gemini's from this PC
  (results/timing/timing_layered_L2_s1.json).
- digest.txt was made on Modal and copied here with its sha256 checked (4f93c17b6050c855..., 1,885 bytes). The
  result files, logs and networks stay on the Modal volume circuit-results, under l2_dt/ and data/answer/remember/
  (layered_<stage>_dt_L2_s<seed>.pt).

RESULT: L2-dt PASSES (the prediction was 50%)
- D1 passes on every seed: every conversation mark L2 passed (M1 99-100%, M2 73.6-75.5% with control 0, C1 95-97%,
  T1 55.6-59.0% with control 0, S2 naming in session 75-92% of from rest, loops 1.6-8.9%, S1 94-95% real words).
- D2 passes on every seed: after a minute's pause it names the subject as often as with no pause.
    new pairings, 0 s -> 60 s:  73.6 -> 74.3,  73.6 -> 72.5,  75.5 -> 74.7
    follow-ups,   0 s -> 60 s:  56.0 -> 58.1,  58.5 -> 60.7,  52.1 -> 49.6
- Plain L2 on the same card: 30.6% (seed 1), 51.7% (seed 2) and 12.1% (seed 3) after 60 s; follow-ups 20.5%, 17.5%
  and 30.8%. My prediction that L2 seeds 2 and 3 would both fall below 50% was wrong for seed 2 (51.7%).

WHAT IT COSTS, AND WHAT IS STILL BROKEN
- Naming with no pause: 73.6-75.5%, the same as L2 seeds 2 and 3 (74.3-75.8%) and below L2 seed 1 (85.3%).
- Held-out bits 1.17-1.20 (L2: 1.18-1.21; not strictly comparable, since compressed runs leave out the character after
  each silence).
- The 60-turn session crowds as L2's does: about 60-70% naming in the first 12 turns, then 32-43% in rounds 2-5.
- Uneven typing breaks it. With 20-200 ms between the question's characters it names the subject in 3.0%, 8.7% and
  2.6% of answers, with loops of 13-29%. L2 managed 61%, 24% and 3%, and H-dt 46-74%. With no step in a silence, every
  gap inside a question reaches L2-dt as an elapsed-time input, and it never practised gaps inside a line.
  L2-dtU (pass_marks_l2dtu.txt) is the follow-up: the same network practised with an eighth of turns typed unevenly.
- Faster to train: 0.98 s an update for 1-3-turn runs and 2.5 s for 12-turn runs on an L4 (L2: 1.08 and 3.0 s),
  because silent characters take no steps.

WHAT IT MEANS FOR THE PET
A circuit can keep the thread through pauses when it is event-driven: its state changes only when something arrives,
and the time since the last thing arrives as an input. A pause then costs nothing, neither memory nor computation.
In hardware terms the circuit is clocked by events, and between them nothing charges or leaks. A day of talk for the
circuits (pass_marks_y6t_circuit.txt) is testing this with gaps of up to half an hour.
