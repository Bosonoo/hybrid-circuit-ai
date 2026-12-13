V10b, FIRST STROKES FROM Y8's POINTER: RESULTS FROM MODAL (13 December 2026, about 9:29 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v10b_strokes_from_pointer.txt (7:20 am,
before any run). Code: vision_draw_b.py (sha256 0bbe3e97...), with vision_draw.py (d3260a51...), draw_diag.py
(ba92a2eb...) and vision_eye.py (ff89fc49..., Y8's). Afterwards: draw_dot_check.py (504ef82c...), run locally.

WHAT RAN
- One Modal NVIDIA L4, 7:21-9:25 am. The selftest passed first (the network built from Y8's PF with a pen lane and a
  pen output at zero gives PF's move and velocity exactly in float64; the teacher pressing within 1.5 px traces every
  stroke: coverage 100%, 0.14 px off the guide, every stroke started and finished).
- Seeds 1-3 from Y8's PF networks, 1,500 updates each (4.8 s an update), then V10's bench (200 streams of 30 s) and
  draw_diag.py's diagnosis (40 fresh streams of 900 ticks a network).
- digest.txt was made on Modal and copied here with its sha256 checked (048e710ebbd2072a..., 2,573 bytes). Training and
  test files stay on the Modal volume circuit-results (draw_b/); networks draw_b_s1..3.pt under work_vision/.

RESULT: D1, D2 AND D3 FAIL ON EVERY SEED, AS IN V10
- No stroke is started on any seed (0-0.2% of 431), so coverage is 0% (predictions were D1 40%, D2 55%, D3 45%).
- The pen is never put down without a guide, but the networks keep still in only 33-35% of the stretches with no
  guide.
- Diagnosis: once a guide appears they move towards the start at a twentieth of the teacher's speed (0.05-0.06), aimed
  almost at random (median cosine with the teacher's direction 0.08-0.11), and put the pen down on 0.1-0.2% of
  approach ticks. Starting from the pointer made the approach worse than V10 from scratch (0.09-0.11 of the speed,
  cosine 0.14-0.22).

WHY: THE START DOT IS NOT VISIBLE AS A TARGET (draw_dot_check.py, after the run)
On the tick a guide appears, the periphery fires along the whole path. The start dot (3 x 3 black pixels) should stand
out, but the periphery's blocks are 4 x 4 pixels and a block gives at most 4 pulses: over 400 fresh guides the dot's
strongest block gives 2.78 off pulses on average (4 on only 30% of guides), while the guide alone gives 0-2 (0: 42%,
1: 43%, 2: 15%). On 178 of 400 guides (44%) some block that only the guide touches fires as many pulses as the dot's
strongest block, so the periphery cannot say which end is the start. The pointer's targets are 4 x 4 black squares that
appear alone; here the would-be target is smaller and arrives inside a long burst, which the pointer networks have
learned to treat like windows changing (the same lesson as V9b's blink). A network that cannot tell where to go
learns to creep: the average of the possible directions is small and badly aimed.

WHAT IT MEANS
The failure is in what the eye can see, not only in learning to press or trace. V10c (proposal next) shows the start as
a pointer target first (a black 4 x 4 square, alone) and the rest of the guide only once the pen is down on it, so that
reaching the start is the pointing task the networks already do well, and tracing starts from the right place.
