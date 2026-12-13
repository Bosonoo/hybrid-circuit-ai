V9d, THE EYE PRACTISED WITH A WAKE-UP BLINK: RESULTS FROM MODAL (13 December 2026, about 11:33 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9d_wake_blink.txt (9:50 am, before any
run). Code: vision_eye_wakeblink.py (sha256 3296953a...), with vision_eye_long.py (2bc57f85...), vision_eye_blink.py
(dea8553e...), vision_eye_rates.py (b688c291...), vision_eye_eval.py (31074f13...) and vision_eye.py (ff89fc49...,
Y8's).

WHAT RAN
- One Modal NVIDIA L4, 9:54-11:31 am. The selftest passed first (the centre-surround blink fires every target clear of
  windows and never the pointer, with a burst of 32 blocks against 167 for the plain-background blink; in the practice
  no power-on target shows before the wake-up blink and every one shows at it; the teacher waits for it, then reaches;
  60.4% of power-ons have a target; random blinks as V9c; with every blink off the bench gives V9r's numbers exactly;
  the new network starts with V9r's exact weights).
- Seeds 1-3 fine-tuned from V9r's networks, 1,000 updates each (4.6-4.7 s an update), each seeing about 4,800
  power-ons (about 2,900 with a target) and 82,000 random blinks; then four tests each on V9's fresh streams (600 a
  network).
- digest.txt was made on Modal and copied here with its sha256 checked (f1fbb917216a3a50..., 2,368 bytes). Training and
  test files stay on the Modal volume circuit-results (eye_wakeblink/); networks eye_PFRd_s1..3.pt under work_vision/.

RESULT: E1-E4 ALL FAIL
- Targets already on screen, found within 2 s of the wake-up blink: 13.8% and 12.0% on seeds 1 and 3 (mark 80%,
  prediction 50%). Before practice the same blink found 11% (blink_diag3.py, seed 1). The practice barely helped.
- Seed 2 fell apart during the fine-tune (move loss 0.40 at update 100, 0.61 at update 1,000): 2-4% of new targets.
  That alone fails E2 and E3. It is the second fine-tune tonight to collapse on one seed in three at learning rate
  3e-4 with the network driving 80% of streams from the first update (V9w's seed 1 was the first).
- Seeds 1 and 3 otherwise held up: new targets 92-94.9%, 0.47-0.60 px; quiet stretches 84.6-89.2% with the wake-up
  blink (93.7-94.0% with none). Blinking every 2 s costs more than in V9c: new targets 81-86%, quiet 82-84%.

WHAT IT MEANS
Practising the right case did not teach it. After about 2,900 examples the networks still mostly ignore a target
whose pulses arrive together with the windows' outlines. The likely reason is the shape of the network rather than the
practice: every periphery block reaches the GRU through its own weights, so "a small dark spot among other pulses"
has to be learned separately at every place on the screen. A lone burst is easy (any off pulse anywhere means a
target), which is why new targets work so well; a target among other pulses is not. Picking things out of clutter
needs a front end that uses the same weights everywhere on the screen (a small convolution, or a circuit layer tiled
across the visual field), so that what is learned in one place holds in all of them. V9e (proposal next) tries the
smallest such front end.
