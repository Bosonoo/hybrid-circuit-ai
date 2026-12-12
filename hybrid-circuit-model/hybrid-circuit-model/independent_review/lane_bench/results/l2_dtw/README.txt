L2-dtW, L2-dtU PRACTISED WITH A 128-NOTE NOTEBOOK: RESULTS FROM MODAL (12 December 2026, 4:55 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dtw.txt (4:08 pm, before any run).
Code: l2_dtw.py (sha256 4b8745e3...).

WHAT RAN
- The selftest on one Modal NVIDIA L4 (4:08 pm): passed. With 128 notes, stepping matched practice's all-at-once
  logits within 7.1e-15 (S = 4) and 4.4e-15 (S = 2) on twelve-turn runs past 148 heard characters; practice's logits
  changed with the window; remember.Stepper had 128 slots; one update ran (0.41 GB).
- Six runs, one L4 each, 4:11-4:52 pm: L2-dtU's 12-turn networks, seeds 1-3, practised 350 more updates on the
  12-turn runs (an eighth typed unevenly, fresh draws), with a 128-note notebook or, as the control, the plain 256.
  About 2.5 s an update. About USD 4-5 in all.
- digest.txt was made on Modal and copied here with its sha256 checked (5211c5af...). Each run's JSON and log, and
  the networks (layered_turns12_dtw<notes>_L2_s<seed>.pt), stay on the Modal volume under l2_dtw/ and data/.
- The digest's last line gives the prediction as 30%; the pass marks, written before the run, say 25%. The pass marks
  are the record; the 30% is a slip in the digest code.

RESULT: L2-dtW FAILS (the prediction was 25%)
- Follow-ups with 128 notes (T1): 52.6%, 49.6% and 44.0% after practice with the short notebook (mark 50%), against
  48.3%, 47.4% and 44.4% for the control's same practice with 256 notes, and 44.0%, 46.1% and 47.4% with no further
  practice. The short-notebook practice adds 4.3, 2.2 and -0.4 points over the control (P4 asked for 5).
- Long conversations with 128 notes (rounds 2-5): 58.6%, 59.6% and 61.7%, against the control's 58.5%, 59.1% and
  59.8%, and 58.7%, 58.1% and 59.1% with no further practice. The short notebook removes about the same share of the
  fall whether practised or not, more than keep_last_turn does (P2 holds on every seed).
- The control with its own 256 notes still falls in long conversations (rounds 2-5: 41.5%, 43.2% and 42.3%), and
  loops in 13.2% of answers on seed 2.
- Marks with 128 notes: every conversation mark passes on seed 1; seeds 2 and 3 fail only T1. Held-out bits improve
  by about 0.015 in both arms (1.149 -> 1.135 and 1.134, 1.174 -> 1.160 and 1.159, 1.204 -> 1.188 and 1.187): the
  extra practice helps a little, and the window costs nothing on single records.
- Predictions: P1 55% (held on 1 of 3 seeds), P2 65% (3 of 3), P3 50% (1 of 3), P4 65% (0 of 3).

WHAT IT MEANS
A plain short notebook fixes crowding for the circuit too, with or without practice. What it costs the circuit is
follow-ups: with 128 notes the circuit names the earlier subject in about half of follow-ups at best, practice or not,
where H and H-dt keep 61.5-68.0%. The circuit seems to carry the previous turn's subject in its notes more than in its
state. So for the circuit, a fixed window cannot give both follow-ups and no crowding. The routes left are a middle
window (160-192 notes, untested), or a memory that keeps facts by key and overwrites them (Gemini's native memory, M3
next), beside a short window: the hybrid the literature favours. For H-dt, the 128-note notebook works as it is.
