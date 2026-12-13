V9s, AN EYE THAT ALSO SEES WHAT DOES NOT MOVE: RESULTS FROM MODAL (13 December 2026, about 7:20 am Sydney time)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v9s_still_view.txt (2:41 am, with a
note at 2:45 am, before any run). Code: vision_eye_still.py (sha256 8b3cc017...), with vision_eye_eval.py (31074f13...)
and vision_eye.py (ff89fc49..., Y8's).

WHAT RAN
- One Modal NVIDIA L4, 2:51-7:20 am. The selftest passed first (every target shows in the still picture at least
  0.40 darker than the background, no window alone does; PFS's lanes are PF's plus the picture; the teacher in the loop
  hits every target, those there at power-on included).
- Arm PFS (Y8's PF plus the whole screen at half resolution, 4,096 more lanes, 8.7M trainable), seeds 1-3 from
  scratch, Y8's recipe (3,000 updates, 5.2 s an update), then V9's fresh streams (600 a network) and Y8's bench.
- digest.txt was made on Modal and copied here with its sha256 checked (669f571f89abc8b6..., 1,721 bytes). Test and
  training files stay on the Modal volume circuit-results (eye_still/); networks eye_PFS_s1..3.pt under work_vision/.

RESULT: S1 AND S2 FAIL ON EVERY SEED; S3 "PASSES" ONLY ON THE SEED THAT NEVER MOVES
- It does not find targets already on screen: 0-1.9% (mark 90%), no better than PF.
- It also loses most new targets: 33-37% (PF: 93-97%), stopping 1.0-1.2 px off.
- Seed 3's network went to NaN in its last 500 updates, so it never moves: 0% of targets, and "still" in 100% of
  quiet stretches, which is why its S3 reads True.
- During training PFS stayed far behind Y8's run at the same point: it called "move or stay" right only 70-80% of the
  time (Y8's PF reached 94%).
- Predictions were S1 50%, S2 80%, S3 75%.

WHAT IT MEANS
Adding 4,096 dense still-picture lanes straight into the GRU and training from scratch broke the learning rather than
helping: the plain still picture is mostly windows that come, go and change shade, which have nothing to do with the
task, and it more than doubled the input weights. A pointer that can see still things needs the picture in a better
form (a small learned front end, or only what stands out locally), or added to a network that already works without
disturbing it. V9w tries the second.
