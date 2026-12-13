REMATCH (4.10): RESULTS FROM MODAL (12 December 2026, about 3:35 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_rematch.txt (11 Dec, 3:37 pm).

WHAT RAN
- rematch.py as registered, seed 1 of E2 (two gates a node), ES (one gate and a speed switch) and E2S (both), each
  on its own Modal NVIDIA L4, started 2:23 am, finished by 3:35 am. The selftest passed on Modal first.
- digest.txt was made on Modal and copied here with its sha256 checked (99b4ac9ac1a0c875..., 1,827 bytes). The
  result files and logs stay on the Modal volume circuit-results, under rematch/.

MARKS
- V (validity): all three. Training loss at update 1,750 is 1.10-1.12 bits a character, against E's 1.148.
- G1 (better than E by 5 points on M2 and T1): no arm.
  - E2: M2 72.1% (needed 75.6%); T1 68.0% passes.
  - E2S: M2 74.7% and T1 57.3% both short.
  - ES: loops 31% and S1's finished answers 76% (E passes both), and T1 60.7%.
- G2 (within 3 points of H): no arm.
- Seeds 2 and 3 were to run only for the best arm passing G1, so none run.
- Prediction "at least one arm passes G1": 55%. It did not happen.

WHAT IT SHOWS
- E2 and E2S pass every conversation mark (M1, M2, C1, T1, S1, S2), as L2 does on this PC. E, L and ES do not.
  Across six circuits (E, ES, L with one gate; E2, E2S, L2 with two), all three with two gates pass them all and
  none with one gate does.
- The speed switch without the second gate (ES) talks in loops (31%) and often does not finish its answers.
- Held-out bits: 1.18-1.20 (E: 1.241; H: 0.86-0.92). The circuits still trail the GRU by about 0.3 bits a character.
