Y2, SECOND RECIPE (AN EIGHTH OF PRACTICE TURNS TYPED UNEVENLY): RESULTS FROM MODAL (12 December 2026, about 12 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y2_uneven8.txt (11:21 am, before
any run). Code: y2_uneven8.py, which runs Y2's y2_uneven.py unchanged with the share of uneven turns set to 0.125.

WHAT RAN
- HdtU8, seeds 1, 2 and 3, one Modal NVIDIA L4 each (19 minutes each, 11:25 am to about 11:45 am). Each ran Y2's
  selftest first (passed) and then trained. In training, 12.5% of turns were typed unevenly (50,257 of 401,807 turns
  in the 1-3-turn stage of seed 1).
- Compared with H-dt's re-test and Y2's HdtU (the same card, timing.py's eval_model_timing).
- digest_eighth.txt was made on Modal and copied here with its sha256 checked (cfba4982c3724b03..., 1,058 bytes). The
  result files (HdtU8_s1..3.json), logs and networks stay on the Modal volume circuit-results, under y2_uneven/ and
  data/answer/remember/.

RESULT
- Y2a passes on every seed: naming with uneven typing 88.3%, 90.9% and 88.3%, against 87.5%, 90.6% and 89.1% with even
  typing.
- Y2b passes on seeds 1 and 2 and fails on seed 3. After a 60 s pause seed 3 names 88.7%, against H-dt's 91.7%: the
  mark allowed 2 points and it lost 3.0. Its naming with no pause (89.1% against 90.9%) is within the 2 points.
- Y2 (an eighth of turns): FAIL. The prediction was 55%.
- Reported, not marked:
  - Seed 3 names never-seen subjects in 71.5% of answers again (H-dt 69.7%). Y2's quarter recipe had dropped it to
    22.4%.
  - Follow-ups with no pause: 74.4%, 77.3% and 79.5%, against H-dt's 82.0%, 77.3% and 83.8%. Seed 1 lost 7.6 points.

WHAT IT SAYS
An eighth of uneven practice fixes uneven typing on every seed, as a quarter did, and no longer breaks the naming of
never-seen subjects. It still costs a little elsewhere: up to 3 points of naming after a pause, and up to 8 points of
follow-ups on one seed. So at this size, practice with uneven typing is cheap but not free.
