V9L, HOURS WITHOUT A BREAK: RESULTS FROM MODAL (13 December 2026, about 9:26 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9l_long_stream.txt (8:20 am, with a
note at 8:22 am raising each stream from one hour to four, before any run). Code: vision_eye_long.py (sha256
2bc57f85...), with vision_eye_rates.py (b688c291...), vision_eye_eval.py (31074f13...) and vision_eye.py (ff89fc49...,
Y8's).

WHAT RAN
- One Modal CPU container, 8:23-9:17 am. No training: V9r's networks (eye_PFR_s1..3.pt) as they are.
- The selftest passed first: the long bench, with one block, gives V9r's bench numbers exactly (with the policy that
  also reports its inner state); two blocks add up to the whole run.
- Then six runs side by side (each network on two sets of 12 streams): 24 streams a network, each four hours without a
  break (720,000 ticks of 20 ms), on bench seed 12, on time at 50 frames a second, about 53 minutes of computing.
- digest.txt was made on Modal and copied here with its sha256 checked (481f3141cf26c662..., 12,840 bytes). The raw
  records (every target and quiet stretch, with the tick it began) stay on the Modal volume circuit-results
  (eye_long/test/).

RESULT: L1, L2 AND L3 PASS ON EVERY NETWORK
- Nothing declines over four hours. New targets found within 2 s: 92.6-97.3% in every 5-minute block of every network
  (about 1,100 targets a block), with no trend; first block 95.6 / 96.0 / 95.2%, last block 95.5 / 96.1 / 95.1%.
- Stopping stays at 0.52-0.62 px (median) and the time to reach a target at 580-620 ms throughout.
- Quiet stretches kept: 90.7-96.0% in every block, no trend.
- The inner state settles within the first 5 minutes and then stays put: its mean size 0.36-0.38 (networks 1 and 3)
  and 0.43-0.44 (network 2), with the same 2.1-2.4% (7.3-7.6% for network 2) of inner numbers at their limits from the
  first block to the 48th.
- Predictions were L1 80%, L2 90%, L3 75%.

WHAT IT MEANS
The practice cuts streams into 512-tick windows and restarts them often (about every 3.4 minutes on average), yet the
networks run four hours without a break exactly as well as for 30 seconds: no drift, no saturation creeping up. For an
always-on pet that is the needed result for this part (the eye and pointer on V9r's GRU networks). It says nothing yet
about the circuit version (C2b, running) or about weeks of running on real screens.
