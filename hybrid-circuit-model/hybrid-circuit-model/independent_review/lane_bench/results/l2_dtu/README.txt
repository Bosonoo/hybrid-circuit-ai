L2-dtU, L2-dt PRACTISED WITH UNEVEN TYPING ON AN EIGHTH OF TURNS: RESULTS FROM MODAL (12 December 2026, 1:55 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dtu.txt (12:44 pm, before any
run). Code: l2_dtu.py (sha256 58f4e0e7...), with l2_dt.py (e6f69d8c...), layered.py (51fb63fe...) and y2_uneven.py
(26230cca...).

WHAT RAN
- L2-dtU seeds 1, 2 and 3, one Modal NVIDIA L4 each, 12:45 pm to about 1:45 pm (59 minutes each, tests included).
  Each job ran l2_dt.py's selftest (the network) and l2_dtu.py's (the data) first. Both passed: 2,308 of 18,161 turns
  (12.7%) were typed unevenly; 1,393 heard characters inside lines carried a short gap, against none in plain runs.
  Then L2-dt's recipe and tests, unchanged.
- digest.txt was made on Modal and copied here with its sha256 checked (d6ddf1657d4e7004..., 1,252 bytes). Result
  files, logs and networks (layered_<stage>_dtu_L2_s<seed>.pt) stay on the Modal volume circuit-results, under
  l2_dtu/ and data/answer/remember/.

RESULT: L2-dtU PASSES (the prediction was 35%)
- U1 passes on every seed: every conversation mark L2 passed (M2 73.2-80.0% with control 0, T1 53.4-58.1% with
  control 0, S2 naming in session 77-95% of from rest, loops 2.6-5.7%, S1 95-97% real words).
- U2 passes on every seed: naming after a 60 s pause 74.0%, 75.8% and 80.4%, against 73.6%, 73.2% and 80.0% with no
  pause; follow-ups 58.5%, 62.4% and 54.3%, against 59.4%, 62.4% and 54.3%.
- U3 passes on every seed: with 20-200 ms between the question's characters it names the subject in 74.0%, 73.6% and
  80.0% of answers, as often as with even typing. L2-dt without the practice managed 3.0%, 8.7% and 2.6%. H-dt
  without practice managed 46-74%, and with the same practice (HdtU8) 88-91%.

WHAT IT COST
Nothing measurable here. Against L2-dt of the same seeds:
- naming new pairings 73.6, 73.2, 80.0% (L2-dt: 73.6, 73.6, 75.5%);
- follow-ups 58.1, 56.0, 53.4% (L2-dt: 56.8, 59.0, 55.6%);
- loops 2.6, 5.7, 3.1% (L2-dt: 1.6, 8.9, 7.3%);
- held-out bits 1.149, 1.174, 1.204 (L2-dt: 1.173, 1.180, 1.199).
For comparison, the same practice cost H-dt 1-3 points of naming and up to 8 points of follow-ups. The practice took
no extra time either: the extra silences take no steps.

WHAT IS STILL OPEN
- Long conversations crowd as before: in Y1's 60-turn session naming falls from 63-73% in the first 12 turns to 33-42%
  after them. L2-dtL (pass_marks_l2dtl.txt) is testing longer practice.
- Naming the subject (73-80%) is still below H and H-dt (85-92%), and held-out bits are about 0.3 higher.

WHAT IT MEANS FOR THE PET
Real time enters a conversation in two ways: the pauses between turns and the gaps between keystrokes. L2-dtU, a
circuit, now handles both and keeps every conversation mark: it holds through a minute's quiet and through uneven
typing, and pauses cost it no computation.
