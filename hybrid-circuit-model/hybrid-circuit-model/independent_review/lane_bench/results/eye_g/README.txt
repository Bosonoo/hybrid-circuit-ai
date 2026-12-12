Y8g, THE MOVING EYE WITH AN EYE-FIRST GAZE TEACHER: RESULTS FROM MODAL (12 December 2026, 3:40 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_eye_y8g.txt (11:53 am, before any
run). Code: vision_eye_g.py (sha256 b860acbe...), with vision_eye.py (ff89fc49..., Y8's).

WHAT RAN
- One Modal NVIDIA L4 with 8 processor cores, 11:54 am to 3:37 pm, the three seeds side by side (4.3-4.4 s an update,
  3.6 hours). The pass marks guessed 1.5-2 hours and about USD 2. The world simulation is the slow part, so the true
  cost was about USD 4.5. The selftest ran first and passed: with the teachers in the loop, the eye reached every
  target before the hand moved, with a median lead of 180 ms.
- Arm PG with the eye-first gaze teacher, 3,000 updates of vision.py's DAgger recipe, then the bench (200 streams of
  30 s) and the gaze lead (100 more streams).
- digest.txt was made on Modal and copied here with its sha256 checked (c183f0b89ddd1a83..., 1,029 bytes). Training
  logs, test files and networks (eye_g_PG_s<seed>.pt) stay on the Modal volume, under eye_g/ and work_vision/.

RESULT: Y8g FAILS (the prediction was 45%)
- Hits within 2 s: 0%, 57.4% and 0% (mark 90%). Y8's PG with the old teacher: 0%, 0% and 16.8%. PF (the eye on the
  pointer): 93-96%.
- Seed 2, the one that learned: stop error 1.30 px (mark 1.0) and still in 54% of quiet stretches (PF 89%). The eye
  reached 80% of targets, but before the hand moved on only 22% of them (median: the hand 120 ms first).
- Seeds 1 and 3 never reach a target. Seed 3 hardly moves (still in 96% of quiet stretches).

WHAT THE TRAINING LOGS SHOW
While the teacher drives (the first few hundred updates), PG gets 94% of its move-or-stay calls right, with a gaze
loss of 0.04. As DAgger hands it control (80% of streams by update 1,000), the calls fall to about 70% right and the
gaze loss climbs to 0.4-0.7. Seeds 1 and 3 stay there; seed 2 recovers to 88-90%. Once the network steers the eye
itself, it often sees nothing useful through it. Its move calls then become hard to learn, and it does not climb back
out. The teacher's timing was not the main problem, as Y8's README had guessed. Learning to steer the eye while also
being judged on the hand is.

WHAT MIGHT WORK (not run)
- Hand the gaze to the network later than the hand, or keep the teacher's gaze in practice for longer: a curriculum.
- Train the gaze on its own first ("look at what changed"), then the hand with that gaze frozen, then both.
- Or keep the eye on the pointer (PF), which already works, and let the gaze lead only in looking, not in acting.
