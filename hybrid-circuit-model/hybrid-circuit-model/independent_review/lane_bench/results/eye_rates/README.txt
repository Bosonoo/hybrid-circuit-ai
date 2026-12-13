V9r, THE EYE PRACTISED AT REAL SCREEN RATES: RESULTS FROM MODAL (13 December 2026, about 4:51 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9r_screen_rates.txt (3:03 am, after
V9's results and before any V9r run). Code: vision_eye_rates.py (sha256 b688c291...), with vision_eye_eval.py
(31074f13...) and vision_eye.py (ff89fc49..., Y8's).

WHAT RAN
- One Modal NVIDIA L4, 3:06-4:51 am. The selftest passed first: the bench with the age lane gives V9's numbers for PF
  exactly; PFR built from PF with the new lane at zero gives PF's outputs (to 4e-6); the mixed timing shows each
  stream the frame it should, with the right age.
- Each of Y8's three PF networks fine-tuned for 1,000 updates (4.6 s an update) with every practice stream drawing
  its own screen timing each window, then tested on V9's six conditions on V9's fresh streams (600 a network).
- digest.txt was made on Modal and copied here with its sha256 checked (bd14fea1340d6933..., 2,305 bytes). Test and
  training files stay on the Modal volume circuit-results (eye_rates/); networks eye_PFR_s1..3.pt under work_vision/.

RESULT: ALL FOUR MARKS PASS
- R1 (on time): 96-98% of targets within 2 s, 0.54-0.56 px. No harm; slightly better than before (PF 93-97%).
- R2 (a tick late): 96-98%, 0.49-0.57 px. Before: 88-95%, 0.80-1.03 px.
- R3 (two ticks late): 95.5-97.5%, 0.54-0.68 px. Before: 82-92% and about 3 px.
- R4 (12.5 frames a second): 96-98%, 0.55 px. Before: 89-91%, 1.1-1.3 px.
- Reported: 25 frames a second and a fifth of frames lost are as good (96-98%, 0.51-0.55 px). It keeps still in
  90-94% of quiet stretches on time (PF 87-89%) and 85-91% when frames are late.
- Predictions were R1 85%, R2 70%, R3 45%, R4 50%.

ONE CAUTION
The fine-tune adds 1,000 updates of practice as well as the mixed timing, so part of the gain on time (more targets,
keeping still more often) may come from the extra practice alone. A fine-tune at normal timing would separate the two
(about USD 2); it was not run.

WHAT IT MEANS FOR THE PET
The eye on the pointer now copes with a real screen capture: late frames, slow frames and lost frames, given only the
age of the frame it sees. On a real computer that age comes from the capture's own time stamps. Together with V9s's
still picture (if it passes), this is a candidate eye for v1 (V9v).
