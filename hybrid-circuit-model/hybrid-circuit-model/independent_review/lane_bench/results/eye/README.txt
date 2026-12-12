Y8, THE MOVING EYE: RESULTS FROM MODAL (12 December 2026, about 6:55 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_eye_y8.txt (2:15 am, before any
run). Code: vision_eye.py (its check passed on Modal before training).

WHAT RAN
- Arms P (the periphery only: the whole 128 x 128 screen at a quarter resolution, as event pulses), PF (P plus a sharp
  32 x 32 eye riding on the pet's own pointer) and PG (P plus the same eye at a point the network moves itself),
  seeds 1-3, 3,000 updates each of vision.py's DAgger recipe, all nine together on one Modal NVIDIA L4 (4.1-5.1 s an
  update, about 3.8 hours), then vision.py's bench (200 streams of 30 s) with the stop error added.
- digest.txt was made on Modal and copied here with its sha256 checked (256363ffe6bfb777..., 2,021 bytes). The test
  and training files stay on the Modal volume circuit-results, under eye/.

RESULT
- Y8a passes: with the eye on its pointer, the network reaches 93-96% of targets within 2 s on every seed.
- Y8b passes: it stops on them with a median error of 0.45-0.56 px.
- Y8c fails narrowly: it says "move" with no target in sight in 11% of quiet stretches (V3 88.8-89.5%; the mark was
  90%).
- Y8d passes: the eye matters. Without it (P), hits are similar (92.5-93.4%) but the stop error doubles (0.94-1.02 px)
  and the network fidgets far more (V3 70.6-77.9%).
- Y8e fails: steering its own gaze (PG) did not learn under this recipe (0, 0 and 17% hits). The gaze teacher may be
  the problem: it looks at the target only once the teacher has reacted, so the eye seldom sees the target first.
- The declared revision (6,000 updates) applies only if PF hits 70-90%; it hit 93-96%, so it does not apply.
- Predictions: Y8a 75%, Y8b 60%, Y8c 85%, Y8d 70%, Y8e 40%.

WHAT IT MEANS FOR THE PET
On a screen 16 times larger than vision.py's, a coarse view of everything plus a small sharp eye on the pointer is
enough to find and land on small targets, with about half a pixel of error. The eye is what makes the landing
precise. Letting the network look where it likes is the next problem; it needs a different teacher.
