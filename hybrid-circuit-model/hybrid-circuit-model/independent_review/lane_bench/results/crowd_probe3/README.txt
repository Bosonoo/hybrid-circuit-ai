CROWD PROBE 3, CAN THE NOTEBOOK FORGET AT TURN BOUNDARIES?: RESULTS FROM MODAL (12 December 2026, 3:35 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe3.txt (3:06 pm, before any
run). Code: crowd_probe3.py (sha256 9093010f...), with crowd_probe2.py and crowd_probe.py. Eval only.

WHAT RAN
- Three Modal NVIDIA L4s, one per network (H, H-dt, L2-dtU), seeds 1-3, 3:07 pm to about 3:30 pm. Each ran the
  selftest first (passed: after four turns, keep_last_turn held exactly the notes written since the turn before
  began; the ring's slot arithmetic checked by hand).
- T1 three ways, with the change made before the follow-up: nothing changed, every note forgotten, or only notes
  older than the previous turn forgotten. Then, for the last way, the 60-turn conversation of 60 different questions.
- digest.txt was made on Modal and copied here with its sha256 checked (ed6b5adb526e4c90..., 2,076 bytes).

RESULT
- Follow-ups need the notebook (R3 fails everywhere). With every note forgotten, follow-up naming falls from 53-82%
  to 0-0.4%, for all three networks. So the turn before is carried in the notes, not in the state.
- Keeping only the previous turn's notes keeps follow-ups (R1 holds everywhere). But that is true by construction
  here: T1's follow-up comes right after the first turn, so keep_last_turn keeps every note and T1 equals "nothing
  changed". This test does not show follow-ups deep in a long conversation.
- Keeping only the previous turn's notes halves the fall in long conversations, but does not remove it. Mean
  naming in rounds 2-5:
    nothing changed / keep_last_turn / every note forgotten
    H       47.5 / 62.8 / 84.6,   47.0 / 61.1 / 82.2,   68.0 / 76.0 / 88.9
    H-dt    54.7 / 68.0 / 86.1,   42.8 / 60.0 / 86.2,   48.8 / 60.4 / 85.2
    L2-dtU  43.8 / 53.5 / 76.7,   39.1 / 53.5 / 77.7,   44.5 / 55.9 / 80.1
  R2 (rounds 2-5 within 10 points of round 1) holds on 1 of 3 seeds for H, none for H-dt and 2 of 3 for L2-dtU.
- Predictions: R1 70% (held for all, trivially), R2 55% (held on 3 of 9), R3 35% (failed for all).

WHAT IT MEANS FOR v1
- The notebook is both what carries a conversation's thread (follow-ups) and what crowds it (old notes compete with
  the current question). Emptying it each turn removes the crowding and kills follow-ups. Keeping one turn back keeps
  follow-ups and halves the crowding. Even one turn of old notes still costs something.
- So the networks themselves cannot ignore notes that do not matter. They read their notebook by similarity alone,
  and practice did not teach them to discount old notes (L2-dtL).
- Two ways forward, both training changes, so the owner's choice:
    (a) a notebook that knows turns: practise and run with notes tagged by turn, reading the current and previous
        turn first. This is simple, but it cuts the stream into turns, which the owner's "one continuous stream" aims
        to avoid.
    (b) notes that age: each note's weight falls with its age, or with a learned keep or forget gate, so the stream
        stays continuous and the network learns what to keep.
  Either can be tested on L2-dtU for about USD 4 (3 seeds), with T1 placed deep in long conversations as well.
