V10, FIRST STROKES: RESULTS FROM MODAL (13 December 2026, about 7:15 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v10_first_strokes.txt (2:53 am, before
any run). Code: vision_draw.py (sha256 d3260a51...), with vision_eye.py (ff89fc49..., Y8's). Diagnosis: draw_diag.py
(ba92a2eb...), run afterwards on the trained networks; it is not a test with marks.

WHAT RAN
- One Modal NVIDIA L4, 3:00-7:15 am. The selftest passed first: guide and ink drawn where they should be, every guide
  fires the periphery, and the teacher alone traces every stroke (coverage 100%, 0.11 px off the guide, every stroke
  started and finished, the pen never down without a guide).
- Seeds 1-3 from scratch, 3,000 updates each (4.8-5.0 s an update), then V10's bench (200 streams of 30 s).
- digest.txt and diag.json were made on Modal and copied here with their sha256 checked (digest 3b779de00d6c0104...,
  1,896 bytes; diag ef7001fa2ab6da7c..., 2,099 bytes). Training and test files stay on the Modal volume
  circuit-results (draw/); networks draw_s1..3.pt under work_vision/.

RESULT: D1, D2 AND D3 ALL FAIL, ON EVERY SEED
- The networks almost never draw: median coverage 0%, and 0-0.5% of strokes started at the dot and finished.
  The teacher in the same loop: 100%.
- Between guides they behave: the pen stays up in 94-99% of quiet stretches.
- Predictions were D1 55%, D2 65%, D3 50%.

WHY (draw_diag.py, 40 fresh streams of 900 ticks a network)
- Once a guide appears they say "move" 99% of the time, but at about a tenth of the teacher's speed (median 0.09-0.11)
  and badly aimed (median cosine with the teacher's direction 0.14-0.22).
- They never put the pen down while approaching, not even in the 9-13 strokes out of 40 where they drift within
  0.5 px of the start dot. No stroke was started, so tracing was never tried, and every guide timed out.
- Likely causes: the press is taught on a single tick per stroke (only within 0.5 px of the dot), so "pen down" is a
  rare answer during the approach; and most practice became the network's own slow, lost approaches, from which the
  dot's direction is hard to learn once the guide's one burst of events is long past.

WHAT IT MEANS FOR THE PET
The canvas, the teacher and the bench work; learning to start a stroke from scratch did not. The drawing skill should be
built on the pointer that already finds a black square (Y8's PF), with the press taught more generously: that is V10b
(pass_marks_v10b_strokes_from_pointer.txt), running since 7:21 am.
