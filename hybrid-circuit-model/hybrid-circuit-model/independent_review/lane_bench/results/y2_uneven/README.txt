Y2, UNEVEN TYPING, PRACTISED: RESULTS FROM MODAL (12 December 2026, about 4:30 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y2_uneven.txt (3:25 am, before any
run; a 3:30 am note records the selftest).

WHAT RAN
- HdtU: H-dt trained again with timing.py's recipe, unchanged except that on a quarter of practice turns every
  character of the question line was followed by 0-9 silent characters (20-200 ms). Seeds 1-3, one Modal NVIDIA L4
  each: about 12 minutes for the 1-3 turn stage (0.41 s an update) and 7 minutes for the 12-turn stage.
- The original H-dt networks, re-tested on the same kind of card.
- Both through timing.py's own test (eval_model_timing): naming at pauses of 0-60 s, and slow typing.
- digest.txt was made on Modal and copied here with its sha256 checked (6231389691d6b656..., 767 bytes). The
  networks (timing_*_HdtU_s1..3.pt) and result files stay on the Modal volume circuit-results.

RESULT: Y2 FAILS ON Y2b (prediction 65%)
- Y2a passes on every seed: uneven typing is fixed. HdtU names the subject 87.5-89.1% of the time with uneven typing,
  the same as with even typing. The original H-dt scores 74.3, 63.4 and 46.0%.
- Y2b fails on seeds 2 and 3. The practice cost 1-3.4 points on even typing and after the 60 s pause (seed 2: 60 s
  88.3 against 91.3; seed 3: even 87.5 against 90.9 and 60 s 88.7 against 91.7). The mark allowed 2. Each figure
  has 265 questions, so it moves by about 2 points from chance alone.
- Worth a look: seed 3 names never-seen subjects far less often (22.4% at 0 s, against 69-70% for every other
  network here), and its follow-ups dropped (72.7% against 83.8%).

WHAT IT MEANS FOR THE PET
Practising uneven typing on a quarter of turns removes the problem. A person can type at their own pace and H-dt
still follows. The cost is a point or three elsewhere, and one seed lost much of its copying of new names, so a
second recipe (an eighth of turns, or uneven typing only in the 1-3 turn stage) is worth a try before v1 adopts it.
