L2-dtL, L2-dt GIVEN A THIRD PRACTICE STAGE OF LONG CONVERSATIONS: RESULTS FROM MODAL (12 December 2026, 2:05 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dtl.txt (1:19 pm, before any run;
note added 1:23 pm about the first selftest). Code: l2_dtl.py (sha256 dafa0c23...), with l2_dt.py (e6f69d8c...) and
layered.py (51fb63fe...).

WHAT RAN
- L2-dtL seeds 1, 2 and 3, one Modal NVIDIA L4 each, 1:23 pm to about 2:00 pm. Each job ran the corrected selftest
  first (passed: 2,560 runs reached 36 turns and up to 3,168 heard characters, median 5 turns; the longest chunk,
  4,453 steps, trained in 0.7 s in 2.62 GB). Then 350 updates on 1-36-turn runs from L2-dt's 12-turn network (25 min,
  4.2 s an update), layered.eval_stage, timing.py's card and Y1's 60-turn session.
- digest.txt was made on Modal and copied here with its sha256 checked (21e85cfd220f4d83..., 1,121 bytes). Result
  files, logs and networks (layered_turns36_dt_L2_s<seed>.pt) stay on the Modal volume, under l2_dtl/ and
  data/answer/remember/.

RESULT: L2-dtL FAILS (the prediction was 30%)
- C1 fails on every seed. Longer practice did not stop the crowding. In the 60-turn session, naming in rounds 2-5 is
  31, 27 and 30 points below round 1 (L2-dt: 21, 26 and 28 points below):
    round by round, L2-dt   59.7 31.9 38.9 40.3 43.1 | 62.5 36.1 38.2 34.7 36.8 | 70.1 42.4 42.4 38.9 43.1
                    L2-dtL  64.6 34.0 27.1 39.6 34.0 | 65.3 36.1 41.0 38.2 36.8 | 72.9 43.1 41.0 43.8 45.8
- C2 holds on every seed: it still passes every conversation mark (M2 71.7-74.7%, T1 55.6-61.1%, S2 72-98%, loops
  1.6-4.7%).
- C3 holds on every seed: naming after 60 s is 74.3%, 74.0% and 75.1% (no pause: 71.7%, 74.7% and 73.2%).
- Reported: held-out bits 1.160, 1.169 and 1.186 (L2-dt: 1.173, 1.180, 1.199). Uneven typing is still broken (2.6%,
  9.4% and 1.9%), since this stage practised even typing only.

WHAT IT SAYS
The fall after the first 12 turns is not simply a lack of practice with long runs, at least not with this much: 350
updates, in which most runs were still short (median 5 turns; a long follow-up answer ends a run early). The fall is
a cliff at turn 13, not a slow slide. Turn 13 is also where Y1's session starts asking its 12 questions a second
time. Whether the repeat itself is what lowers naming is not known yet. A probe with 60 different questions would
tell (pass_marks_crowd_probe.txt).
