V9c, THE EYE PRACTISED WITH BLINKS: RESULTS FROM MODAL, AND WHY A BLINK STILL DOES NOT WORK (13 December 2026, about 9:49 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9c_blink_practice.txt (8:04 am, before
any run). Code: vision_eye_blinkp.py (sha256 9b17ac65...), with vision_eye_blink.py (dea8553e...), vision_eye_rates.py
(b688c291...), vision_eye_eval.py (31074f13...) and vision_eye.py (ff89fc49..., Y8's). Diagnosis afterwards (no pass
marks; they measure and decide nothing): blink_diag.py (970e34d3...), blink_diag2.py (474dd48c...), blink_diag3.py
(f2572a27...).

WHAT RAN
- One Modal NVIDIA L4, 8:07-9:45 am. The selftest passed first (every power-on blinks; random blinks in 49.5% of
  streams at 0.91 in 100 ticks, none elsewhere; the new network starts with V9r's exact weights; a few updates run).
- Seeds 1-3 fine-tuned from V9r's networks, 1,000 updates each (4.7-4.8 s an update), each seeing about 1,470 targets
  at power-on and 81,000-82,000 random blinks; then four tests each on V9's fresh streams (600 a network).
- digest.txt was made on Modal and copied here with its sha256 checked (7bcb6dc2501747bf..., 2,073 bytes). Training and
  test files, and the diagnoses' JSON files, stay on the Modal volume circuit-results (eye_blinkp/); networks
  eye_PFRb_s1..3.pt under work_vision/.

RESULT: C1 AND C4 FAIL; C2 AND C3 PASS
- Targets already on screen at power-on, with a blink at power-on: still 1.3-2.5% found (mark 80%, prediction 55%).
- New targets and keeping still unharmed: V2 97.5-98.3%, 0.52 px off; V3 91-93% (C2, C3).
- Blinking every 2 s now costs much less: V2 87.9-90.9% (V9r's networks: 54-64%), but only seed 1 reaches the 90%
  mark (C4).

WHY (three short diagnoses on seed 1, 200 power-on screens with a target each, 100 ticks after the blink)
- blink_diag.py: even with every window taken away, so that the target is the only thing that fires, a blink at
  power-on finds 3% (V9r) and 20.5% (V9c) of targets. So the windows are not the whole story.
- blink_diag2.py separates three things. Blinking 0.5 s after power-on instead of at power-on, with no windows: 81.5%
  (V9r), 93.5% (V9c); also leaving the pointer's own blocks out of the blink (the pet knows where its pointer is):
  99.5% and 98.5%. But with the windows there, the same late blink finds 2.5-3%. So there are two causes: at power-on
  the network's inner state has only just started and it does not act on its first ticks, and a burst that includes the
  windows is treated as windows changing, which the teacher always ignores.
- blink_diag3.py tries a blink that compares each block with the blocks around it instead of with the plain background
  (centre-surround, as the retina's cells do): the inside of a window then stays silent and the burst shrinks from
  about 176 blocks to 15 (3 x 3 blocks around) or 38 (5 x 5). With windows this finds 21.5% (3 x 3) and 11-11.5%
  (5 x 5) without training; without windows 86.5-87.5% and 98-99%.
V9c practised the wrong case: its blinks at power-on came while the inner state was just starting, and its random
blinks almost never showed a target the network did not already know about. The case that matters, a settled network
blinking and finding a target among windows, hardly came up.

WHAT IT MEANS
The eye can see a still target at a blink, and V9r's networks reach for it almost every time when nothing else fires.
What is missing is practice at picking the target out of a burst that also contains windows, with the blink coming
after the network has settled. V9d (pass_marks_v9d_wake_blink.txt) practises exactly that, with the centre-surround
blink (which also suits real screens, where there is no single background brightness) and the pointer left out.
