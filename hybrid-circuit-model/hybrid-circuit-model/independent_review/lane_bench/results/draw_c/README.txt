V10c, FIRST STROKES WITH THE START SHOWN AS A TARGET: RESULTS FROM MODAL (13 December 2026, about 12:51 pm Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v10c_staged_strokes.txt (9:30 am, before
any run). Code: vision_draw_c.py (sha256 85bb1bf9...), with vision_draw.py (d3260a51...), draw_diag.py (ba92a2eb...) and
vision_eye.py (ff89fc49..., Y8's).

WHAT RAN
- One Modal NVIDIA L4, 9:33 am-12:48 pm. The selftest passed first (before the press only the start square shows, and
  after it V10's display plus the square; when a stroke begins the periphery fires exactly as for a pointer target
  appearing there, and nowhere else, on 200 of 200 strokes; the teacher on the staged display traces every stroke:
  coverage 100%, 0.14 px off; the network built from PF gives PF's outputs exactly).
- Seeds 1-3 from Y8's PF networks, 1,500 updates each (7.3-7.4 s an update), then V10's bench (200 streams of 30 s) on
  the staged display and draw_diag.py's diagnosis (40 fresh streams of 900 ticks a network).
- digest.txt was made on Modal and copied here with its sha256 checked (390a1b519e673bf2..., 2,996 bytes). Training and
  test files stay on the Modal volume circuit-results (draw_c/); networks draw_c_s1..3.pt under work_vision/.

RESULT: D0 PASSES ON EVERY SEED; D1, D2 AND D3 FAIL
- Starting a stroke is solved: the first press lands within 2 px of the start on 94.0-97.6% of strokes (V10 and V10b:
  0-0.5%). The approach runs at 0.84-0.95 of the teacher's speed, aimed almost perfectly (cosine 0.99-1.00).
- Tracing works for straight lines only. Median coverage 0.40-0.46 over all shapes (mark 0.90), 1.39-1.61 px off the
  guide (mark 1.0). By shape, seeds 1-3: straight lines 0.99-1.00 covered at 0.55-0.85 px; corners 0.79-0.83; arcs
  0.67-0.76; zigzags 0.39-0.42; squares 0.15-0.23; triangles 0.16-0.17; rings 0.03-0.04. While the pen is down the
  networks' direction agrees poorly with the teacher's (median cosine 0.15-0.25): they keep going roughly straight
  instead of turning with the guide.
- Finishing (lifting within 3 px of the end): 9-12% of strokes overall; 30-40% of straight lines.
- The pen is put down in 30-41% of the stretches with no stroke (D2 asks for 5% at most), though the networks keep
  still in 84-91% of them.
- Predictions were D0 70%, D1 35%, D2 50%, D3 30%.

WHAT IT MEANS
Showing the start as a target was the right fix: once the eye can see where to go, the pointing skill carries over
completely and strokes start almost every time. The next limit is following the guide: the sharp eye shows the grey
path and the black ink around the pen, but the network has to read "which way the path goes from here" from 1,024 raw
pixels through weights that differ at every pixel, and it has learned little more than "keep going". That is the same
lesson as V9d and V9e on the periphery: a small front end with shared weights (here over the sharp eye, reading the
local direction of the line) is the likely next step, together with practice on turns. Lifting at the end and keeping
the pen up between strokes need their own work too.
