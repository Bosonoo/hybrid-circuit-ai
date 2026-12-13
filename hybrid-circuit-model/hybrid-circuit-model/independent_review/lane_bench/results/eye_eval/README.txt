V9, THE EYE AND POINTER, EVAL ONLY: RESULTS FROM MODAL (13 December 2026, about 3:00 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9_eye_eval.txt (2:40 am, before any
run). Code: vision_eye_eval.py (sha256 31074f13...), with vision_eye.py (ff89fc49..., Y8's), unchanged networks
eye_PF_s1..3.pt.

WHAT RAN
- The selftest first, on a Modal processor (no GPU), 15:50 UTC 12 Dec (2:50 am): PASS. With R0 and every frame on time
  the new bench gives exactly vision_eye.py's run_bench numbers on the same streams.
- 21 processor-only jobs side by side, 2:51-2:58 am: every decision rule on validation streams (bench seed 8), and R0
  under every screen condition on fresh streams (bench seeds 9-11, 600 streams a network). The rule chosen on
  validation was R0 (as trained), so no further runs were needed. Then the digest.
- digest.txt was made on Modal and copied here with its sha256 checked (30a21a871a9f3883..., 4,911 bytes). The
  per-run test files (with the full diagnosis) stay on the Modal volume circuit-results, under eye_eval/.

RESULT
- K1 FAILS: no decision rule on the move line makes it keep still without losing targets. Raising the threshold to
  0.5 keeps it still in 92-96% of quiet stretches but drops one network to 89% of targets; requiring 2 or 3 ticks in a
  row barely helps. As trained (R0), on fresh streams: 93-97% of targets, 0.49-0.56 px, still in 87.4-89.3%.
- K2 passes, trivially (the chosen rule is R0).
- Why it moves when it should not (the diagnosis):
  - a move right when the target it is holding disappears (most of network 1's and many of network 3's; for
    network 1 typically a 2-tick twitch of about 1.7 px);
  - a whole reach about 12 ticks after power-on with nothing to reach for: network 2 moves in 44% of its power-on
    stretches, and its broken stretches typically last 23 ticks and cover about 50 px. Probably learnt in practice,
    where the teacher reacts 10-15 ticks after power-on to targets the network cannot see (they send no events), so
    the network learnt to guess. If so, Y8's V3 failure is partly the still-target problem showing up in a second
    place; V9s (the still picture) will show it.
  - the end of a reach when a target is missed (21-24% of those stretches).
- Real screen rates (C3, cheapest form):
  - RS1 passes: at 25 frames a second it still finds 92-97% of targets and stops within 0.60-0.79 px.
  - RS2 passes: with a fifth of frames lost, 92-97% and 0.54-0.67 px.
  - RS3 fails: with every frame one tick late, one network falls to 87.7% and 1.03 px; it starts to overshoot. Two
    ticks late, all three overshoot to about 3 px. At 12.5 frames a second the stop error passes 1 px.
- Predictions were K1 60%, K2 75%, RS1 55%, RS2 55%, RS3 35%.

WHAT IT MEANS FOR THE PET
The eye on the pointer copes with a slower or patchy screen, but not with a late one, and a real screen capture is
about a frame late. V9r practises the eye at mixed screen timing, with the frame's age as an input. The fidgeting
needs a training fix, not a rule; the biggest single cause is the teacher chasing targets the eye cannot see.
