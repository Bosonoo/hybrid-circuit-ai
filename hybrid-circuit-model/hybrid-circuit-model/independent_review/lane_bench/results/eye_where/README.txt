V9e, A SMALL SHARED "WHERE" FRONT END FOR THE EYE: RESULTS FROM MODAL (13 December 2026, about 1:36 pm Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9e_conv_front.txt (11:35 am, with a
note at 11:37 am on selftest 2, before any run). Code: vision_eye_where.py (sha256 40f94b21...), with
vision_eye_wakeblink.py (3296953a...), vision_eye_long.py (2bc57f85...), vision_eye_blink.py (dea8553e...),
vision_eye_rates.py (b688c291...), vision_eye_eval.py (31074f13...) and vision_eye.py (ff89fc49..., Y8's). Diagnosis
afterwards (no pass marks): blink_diag4.py (72895995...).

WHAT RAN
- One Modal NVIDIA L4, 11:39 am-1:32 pm. The selftest passed first: the new network gives V9r's outputs exactly
  (3e-15 in float64) whatever the front end says; the front end's answers are right (143 of 144 new targets labelled at
  their centre block); and the front end trained alone for 80 small updates (43 s) pointed within one block of the
  target on 96.7% of target ticks.
- Seeds 1-3 fine-tuned from V9r's networks, 1,000 updates each (5.7-5.8 s an update), the network's share of driving
  rising to 0.8 over the first 200 updates; then four tests each on V9's fresh streams (600 a network).
- digest.txt was made on Modal and copied here with its sha256 checked (914e49ef5f652f56..., 2,441 bytes). Training and
  test files, and blink_diag4.json, stay on the Modal volume circuit-results (eye_where/); networks eye_PFRw_s1..3.pt
  under work_vision/.

RESULT: F2 PASSES; F1, F3 AND F4 FAIL
- The front end works: in the last 100 updates of practice its best block is within one block of the target's centre
  on 97.8-98.3% of the ticks the target fires (new targets and targets shown by a blink among the windows).
- But the networks still reach for only 12.6-15.7% of the targets a wake-up blink shows (mark 80%, prediction 40%),
  no better than V9d without the front end (12-14%).
- New targets unharmed: 92.2-96.0%, 0.58-0.99 px (F2). Quiet stretches 84.7-89.5% with the wake-up blink (seed 2 just
  under 85%, F3); blinking every 2 s costs too much (new targets 68.6-87.8%, F4).
- No seed collapsed this time (the share of driving now rises over the first 200 updates).

WHY (blink_diag4.py, 200 power-on screens with a target and their windows, seeds 1-3)
With the blink's burst hidden from the 2,048 plain periphery lanes on the blink tick, so that it reaches the network
only through the front end's three lanes, the networks never move (0% found, moving on 0-2% of ticks). With the burst
in the plain lanes as usual: 9.5-11%. So the networks do not use the front end's lanes at all: the 1,000 updates
taught the front end where the target is, but not the GRU to act on it. The GRU already finds new targets through its
plain lanes, so nothing pushed it to start reading the three new ones.

WHAT IT MEANS
Seeing where a still target is, among clutter, is now solved by a tiny front end with shared weights (about 750
weights, learned in under a minute). Acting on it is not: the "where" has to be wired to the reach, not offered as
three extra inputs to a network that already has its own habits. The design this points to for v1: a shared-weight
"where" map, a small memory slot that holds the chosen target's place (latched when the map is confident), and a
controller that reaches for what the slot holds and decides when to go. Not yet built or tested.
