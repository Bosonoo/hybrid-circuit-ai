Y6t FOR THE CIRCUITS, A DAY OF TALK FOR L2 AND L2-dt: RESULTS FROM MODAL (12 December 2026, 3:45 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y6t_circuit.txt (11:48 am, before
any run and before any L2-dt result). Code: y6t_circuit.py (sha256 51ac39f3...), with y6_talk.py (f6fda542...),
l2_dt.py, layered.py and y1_hdt.py. Eval only.

WHAT RAN
- Modal NVIDIA L4s. L2 seeds 2 and 3 from 11:50 am: plain L2 steps every silent character, up to 90,000 in a row,
  so each took 3.6 hours. L2-dt seeds 1-3 from 12:42 and 12:45 pm took 7 minutes each, because a silence is only added
  to its count. Every job ran the selftest first (passed: for L2-dt, 3,000 silent characters added at once gave the
  same logits as stepping them one by one).
- y6_talk.py's three tests, unchanged: A the 12-turn day session (81 minutes of quiet in all, gaps up to 30 min);
  B the follow-up after 1 s, 1 min, 5 min and 30 min; C a new question after "Hello!" and 30 minutes of quiet.
- digest_circuit.txt was made on Modal and copied here with its sha256 checked (c5a08fdeaee502ab..., 2,210 bytes).
  It also shows H and H-dt from y6_talk.py's runs (digest.txt, unchanged).

RESULT
- L2-dt keeps the thread across half-hour gaps. It passes Y6t-b and Y6t-c on every seed:
  - follow-ups after 30 min 56.8%, 58.5% and 54.3%, against 56.8%, 59.0% and 55.6% after 1 s (control 0);
  - a new question after "Hello!" and 30 min: 72.5%, 72.8% and 70.9%, against 73.6%, 73.6% and 75.5% from rest.
- But L2-dt fails Y6t-a on seeds 2 and 3, so it FAILS Y6t (the prediction was 45%). In the day session its naming
  holds (60.4% and 70.8%, against 61.1% and 65.3% in the 1-s session). The failure is its loops: 13.0% and 10.4%,
  against a mark of 10%. The loops are not caused by the pauses. The same seeds loop 10.4% and 8.8% in the session
  with 1 s between turns.
- Plain L2 loses the thread, as H does. Follow-ups after 30 min name the subject in 10.3% and 20.1% of answers
  (55.6% and 58.1% after 1 s). The day session names 49.3% and 47.9% (63.2% and 77.1% with 1 s gaps). It FAILS Y6t on
  both seeds (the prediction was 85%). It passes Y6t-c: after 30 minutes its voltages have settled near rest, so a
  new question is answered as from rest. Its layer voltages move 0.09 V on average in the first second after an
  answer, and 0.12 V in 30 minutes (mean level 0.54 V).
- L2-dt names more than L2 in the follow-up after 30 minutes, on both seeds 2 and 3 (prediction 85%).

WHAT IT MEANS
The circuit given H-dt's treatment of time behaves like H-dt over a day of talk. Gaps of half an hour cost it
nothing: follow-ups and fresh questions score as they do after a second. H-dt itself passes Y6t on 2 of 3 seeds.
L2-dt's remaining weakness in sessions is loops on two seeds, which the pauses do not cause.
