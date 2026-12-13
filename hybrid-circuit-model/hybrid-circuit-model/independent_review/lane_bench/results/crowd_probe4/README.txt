CROWD PROBE 4, A SHORTER NOTEBOOK WITH NO TURN BOUNDARIES: RESULTS FROM MODAL (12 December 2026, 4:20 pm)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe4.txt (3:47 pm, before any
run; NOTE 3:54 pm on the selftest). Code: crowd_probe4.py, sha256 0f664bf6... for H and H-dt, a2ad2b3e... for L2-dtU
(the two differ only in the selftest's first test; see the NOTE).

WHAT RAN
- Three Modal NVIDIA L4s, one for each network, its three seeds side by side: H and H-dt 3:47-3:57 pm; L2-dtU, after
  its first launch stopped at the selftest, 3:56-4:08 pm. Nothing trained. About USD 1.
- Selftest: passed for every network. On L2-dtU's relaunch the yardstick showed remember.py's own stepper, run twice,
  differing by 9.1e-13 and the new stepper by 7.1e-15 from it, with the same answers and the same whole-number state:
  the first launch's failure was the card's rounding, as the NOTE guessed.
- digest.txt was made on Modal and copied here with its sha256 checked (44f92562...). Each run's JSON (per-turn naming,
  T1 examples) stays on the Modal volume, under crowd_probe4/.

WHAT WAS MEASURED
The notebook keeps only the last W heard characters, at every character, in a continuous stream with no turn
boundaries (a ring of W slots in place of 256; the same networks, nothing retrained). A turn writes about 100-150
notes. For W = 32, 64 and 128: T1 (follow-ups) and the 60-turn conversation of 60 different questions (the same plan
and random draws as crowd probes 1-3). T1 with W = 256 repeated crowd probe 3's numbers exactly (largest difference
0.00 points).

RESULTS
- Follow-ups need about a turn of notes. T1 is 0-1% with 32 notes, 4-17% with 64, 61.5-68.0% with 128 for H and
  H-dt but 44.0-47.4% for L2-dtU, and 53.4-81.6% with the full 256.
- Long conversations. With 64 notes, naming in rounds 2-5 is at the level of an emptied notebook (H 82.9-87.0%, H-dt
  83.9-85.9%, L2-dtU 75.3-78.3%). With 128 it lies in between (H 67.7-79.2%, H-dt 66.9-74.9%, L2-dtU 58.1-59.1%),
  above keep_last_turn on every network and seed, by 3-9 points.
- Loops stay under Y6t's 10% everywhere except H seed 1 with 32 notes (12.6%).
- Marks: F2 and F3 hold at 32 and 64 notes on every network and seed, F1 at neither. At 128 notes F1 and F3 hold on
  every seed for H and H-dt (F2 on 3 of 3 and 2 of 3), so for them a plain 128-note notebook stands in for the turn
  tags. For L2-dtU F3 holds but F1 fails on every seed (44-47%, under 50%), and F2 too.
- Predictions (pass marks): F1 at 128 (90%) held for H and H-dt but not L2-dtU; F2 at 128 (15%) held more often than
  predicted; "some W stands in" (40% each) held for H and H-dt, not for L2-dtU.

WHAT IT MEANS
The notes that make a follow-up work (the subject of the turn before) are the ones that crowd out a new subject. A
fixed window cannot choose between them: shorter windows fix crowding and lose follow-ups. With about a turn of notes
(128), H and H-dt keep both well enough in one continuous stream, with no turn tags. The circuit does not, untrained
for so short a notebook. L2-dtW (l2_dtw.py, running from 4:11 pm) tests whether practice with the 128-note notebook
brings its follow-ups back. A memory that stores facts by key and overwrites them (Gemini's native memory) is the
other route.
