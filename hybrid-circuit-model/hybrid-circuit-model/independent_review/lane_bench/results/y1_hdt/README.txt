Y1, H-dt THROUGH EVERY CONVERSATION MARK: RESULTS FROM MODAL (12 December 2026, about 3:00 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y1_hdt.txt (2:50 am, before any
run). Code: y1_hdt.py (its selftest passed: the adapter matches timing.TimingStepper exactly, and matches HDeltaT's
training logits to 6e-8).

WHAT RAN
- turns12 H-dt (timing_turns12_Hdt_s1..3.pt) and turns12 H (remember_turns12_H_s1..3.pt), unchanged, through
  remember.py's own tests: run_test, run_followup, run_converse; the 60-turn session (plain 256-note ring); held-out
  bits.
- Six runs, one Modal CPU container each (4 cores), 2.5-4 minutes each.
- digest.txt was made on Modal and copied here with its sha256 checked (b653dc6354d4fe36..., 1,842 bytes). The full
  result files stay on the Modal volume circuit-results, under y1_hdt/.

RESULT: Y1 FAILS ON ITS LAST CLAUSE (prediction 70%)
- H-dt passes every conversation mark H passes (M1, M2, C1, T1, S1, S2), on every seed. It is a little ahead on
  naming the subject (M2 87-89% against 85-88%; T1 78-80% against 77-79%) and level on held-out bits (0.86-0.89
  against 0.86-0.92).
- After 1, 2 and 5 s of quiet it names the subject 86-92% of the time (H: 82-92%).
- The 60-turn session is where it falls short. By round 5, H-dt names the subject 44, 44 and 38% on seeds 1-3,
  against H's 42, 51 and 46%. The mark allowed 5 points; seeds 2 and 3 are 6 and 8 points behind.
  - Each round has 144 answers (16 takes x 9 subject lines), so a round's figure moves by about 4 points from chance
    alone. The shortfall is real on the letter of the mark, but small.
- Both networks drop from 56-83% in round 1 to 38-51% by round 5. That is the crowding that N2 and N3 found (the
  plain ring fills up), and it affects both alike.

WHAT IT MEANS FOR v1
H-dt can replace H for conversation. It keeps every conversation mark, and it is the network that handles irregular
timing (R4). Its memory over a long session is a little weaker than H's on two seeds. The paged notebook (N3) and
practice at recalling across turns (Y3) are the planned fixes for crowding in both.

NOT RUN
notebook_tests.py's paged condition: its paged stepper reaches inside H's GRU, so H-dt needs its own version.
