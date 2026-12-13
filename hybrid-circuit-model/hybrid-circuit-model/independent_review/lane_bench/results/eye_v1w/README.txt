V9w, THE TIMING-PRACTISED EYE TAUGHT TO SEE WHAT DOES NOT MOVE: RESULTS FROM MODAL (13 December 2026, about 8:18 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9w_still_from_pfr.txt (5:08 am, with a
note at 5:13 am, before any training). Code: vision_eye_v1w.py (sha256 6c248dc5...), with vision_eye_v1.py (0f682b58..., its PFSR
arm), vision_eye_still.py (8b3cc017..., V9s's still picture), vision_eye_rates.py (b688c291...), vision_eye_eval.py
(31074f13...) and vision_eye.py (ff89fc49..., Y8's).

WHAT RAN
- One Modal NVIDIA L4, 5:13-8:16 am (the first launch at 5:09 am stopped at its selftest on GPU rounding, nothing
  trained; see the note in the pass marks). The selftest then passed (the new network with the still picture's weights
  at zero gives V9r's outputs to 4e-15 in float64; targets on screen at power-on come up in the practice; a few updates
  run).
- Seeds 1-3 fine-tuned from V9r's networks, 1,000 updates each (8.1-8.3 s an update), then V9's six conditions on V9's
  fresh streams (600 a network each).
- digest.txt was made on Modal and copied here with its sha256 checked (466b768dd88a78e1..., 2,601 bytes). Training and
  test files stay on the Modal volume circuit-results (eye_v1w/); networks eye_PFSRw_s1..3.pt under work_vision/.

RESULT: W1-W4 ALL FAIL
- The still picture did not teach the networks to find targets already on screen: 0-1.9% under every condition (mark
  90%, prediction 45%), no better than V9r's networks without it (0-0.6%).
- Seed 1 fell apart during fine-tuning (move loss 0.34 at update 100, 1.03 at update 1,000): it finds only 3-4% of new
  targets and keeps still in 35% of quiet stretches. That alone fails W2 and W4.
- Seeds 2 and 3 stayed healthy: new targets 94.5-96.8% under every condition, 0.49-0.69 px off, quiet stretches 84-91%,
  all close to V9r's. So on those seeds the still picture did no harm, but it did nothing either.

WHAT IT MEANS
Three ways of letting the pointer see what does not move have now failed to find targets already on screen: a dense
still picture from scratch (V9s), the same picture added to working networks (V9w), and a blink with no training (V9b).
The dense picture adds 1.6 million weights with no sense of place, learned from about 1,400 examples, and the fine-tune
also proved fragile (one seed in three collapsed when 4,096 dense lanes were added at once under Adam). The blink keeps
the lanes the networks already understand; V9c (pass_marks_v9c_blink_practice.txt, running since 8:07 am) practises
with it.
