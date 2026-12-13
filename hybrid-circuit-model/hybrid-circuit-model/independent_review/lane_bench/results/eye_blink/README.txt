V9b, A BLINK SO THE EVENT EYE SEES WHAT IS ALREADY THERE: RESULTS FROM MODAL (13 December 2026, about 8:08 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9b_blink.txt (7:47 am, with a note at
7:49 am, before any run). Code: vision_eye_blink.py (sha256 dea8553e...), with vision_eye_rates.py (b688c291...),
vision_eye_eval.py (31074f13...) and vision_eye.py (ff89fc49..., Y8's).

WHAT RAN
- One Modal CPU container (4 cores), 7:50-7:55 am. No training: V9r's networks (eye_PFR_s1..3.pt) as they are.
- The selftest passed first: with the blink switched off the bench gives V9r's numbers exactly; on 200 power-on screens
  a target already there fires exactly the pulses it would fire if it had just appeared (448 blocks compared, none
  different; every one of the 143 targets on the plain background fires off pulses; all 200 fire some pulse); B2 blinks
  at 100, 200, ... and nowhere else.
- Then six tests side by side (3 networks x B0, B2), each 600 fresh streams of 30 s (V9's bench seeds 9-11), E50.
- digest.txt was made on Modal and copied here with its sha256 checked (cd65c0421de9bef1..., 1,373 bytes). The test
  files stay on the Modal volume circuit-results (eye_blink/).

RESULT: K1 FAILS ON EVERY NETWORK; K2 AND K3 PASS
- A blink at power-on (B0) does not make the networks reach for targets already on screen: 0.6%, 1.3% and 2.5% of the
  159 such targets each (without a blink: 0%). Mark 80%, prediction 35%.
- Nothing else is harmed: new targets 95.9-97.6% found within 2 s, stopping 0.55-0.56 px off (K2); quiet stretches
  kept 94.2-94.3% (K3). Quiet stretches are even a little better than without a blink (network 2: 300 broken stretches
  without, 178 with), which fits V9's diagnosis that network 2 sometimes reaches after power-on for a target it cannot
  see: the blink's burst seems to stop that.
- Blinking every 2 s (B2) is costly: new targets found in time fall to 54-64%, though the ones found are found as fast
  (580-600 ms). A blink in the middle of a reach often makes the network give the reach up.

WHAT IT MEANS
The target's pulses reach the networks unchanged (selftest 2), so the failure is about context, not sight: in practice
a target has always appeared alone, while a burst over large areas (a window appearing, going or changing shade) has
always meant "nothing to do". At a blink the windows fire at the same moment as the target, and the networks treat the
whole burst as a window change. That is learnable without new lanes: V9c (pass_marks_v9c_blink_practice.txt, launched
8:07 am) fine-tunes V9r's networks with blinks in the practice.
