CROWD PROBE 2, THE NOTEBOOK OR THE CARRIED STATE?: RESULTS FROM MODAL (12 December 2026, 3:20 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe2.txt (2:39 pm, before any
run). Code: crowd_probe2.py (sha256 975ca602...), with crowd_probe.py (bbe4b022...). Eval only.

WHAT RAN
- Three Modal NVIDIA L4s, one per network (H, H-dt, L2-dtU), seeds 1-3, 2:39 pm to about 3:15 pm. Each ran the
  selftest first (passed: forgetting empties the notebook and keeps the state; resetting returns the state to rest
  and keeps the notebook).
- crowd_probe.py's conversation of 60 different questions (16 takes, 1 s between turns, the same questions and random
  draws), three ways. Before each new turn: nothing changed, every note forgotten, or the state reset to rest.
  "Nothing changed" reproduced crowd probe 1's rounds exactly, as it should.
- digest.txt was made on Modal and copied here with its sha256 checked (356addd09b788847..., 1,905 bytes).

RESULT
- Forgetting the notes removes the fall for every network on every seed (Q1). Naming stays near the from-rest level
  for all 60 turns:
    rounds 2-5, nothing changed -> notes forgotten:  H 42-71% -> 78-94%,  H-dt 39-56% -> 82-89%,  L2-dtU 34-46% -> 74-84%
  That is a gain of 21-43 points. Even round 1 rises (H 76-79% -> 84-90%; L2-dtU 58-65% -> 79-88%).
- Resetting the state does not help. Its gain in rounds 2-5 is -47 to +3 points. For H seed 1 it breaks the network:
  naming is 0-8% with its notes kept and its state at rest.
- A flaw in my mark Q2 (with the state reset, rounds 2-5 within 10 points of round 1). Its letter is met in 8 of 9
  runs, but not in the sense intended. Resetting the state lowers round 1 to the level of the later rounds, so there
  is no fall to see. It does not raise the later rounds. The gains are the honest measure.
- Read by the rule written before the run: forgetting the notes removes the fall and resetting the state does not.
  Old notes cause the fall. Predictions: Q1 50% (held for all), Q2 40%.

WHAT IT MEANS
In H, H-dt and L2-dtU alike, the notebook is what crowds. As a conversation goes on, notes from earlier turns compete
with the current question's notes when the network recalls and copies, and naming falls to 40-50%. The networks'
running state (H's hidden numbers, the circuit's voltages) is not the problem.
A companion cannot simply empty its notebook, though, if follow-ups need the turn before. Crowd probe 3
(pass_marks_crowd_probe3.txt) tests that, and a middle way: keeping only the previous turn's notes.
