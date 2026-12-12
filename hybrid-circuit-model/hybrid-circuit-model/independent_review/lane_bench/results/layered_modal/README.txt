LAYERED CIRCUIT L2, SEEDS 2 AND 3: RESULTS FROM MODAL (12 December 2026, about 5:00 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_layered.txt (11 Dec, 3:29 pm).

WHAT RAN
- The registered rule: "Seed 1 first; seeds 2 and 3 only if seed 1 passes everything." L2 seed 1 passed everything
  on this PC at 3:17 am, so seeds 2 and 3 ran on Modal (one NVIDIA L4 each), queued at 3:18 am, finished by 5:00 am.
- Code: a copy of this PC's layered.py, checked by sha256 (51fb63fe...) inside each run. Recipe as registered.
  Chunks of 32 (1-3 turns) and 8 (12 turns) on the larger card. The notes in pass_marks_layered.txt say chunking gives
  the same gradients.
- digest_L2_seeds.txt was made on Modal and copied here with its sha256 checked (652891c689c8e9b0..., 1,153 bytes).
  The result files (layered_L2_s2.json, layered_L2_s3.json), logs and networks stay on the Modal volume
  circuit-results, under layered/ and data/answer/remember/.

RESULT
- L2 passes every conversation mark on all three seeds (M1, M2, C1, T1, S1, S2 naming and loops). Seed 1 ran on
  this PC and seeds 2 and 3 on Modal; each seed is judged on its own against fixed marks.
- Seeds 2 and 3 name the subject less often than seed 1 (M2 74-76% against 85%; T1 56-58% against 65%), but well
  above the marks. In the 12-turn session they keep naming at 79-85% of fresh, with loops at 6%.
- Held-out bits after the 12-turn stage: 1.19 and 1.21 (seed 1: 1.18; H: 0.86-0.92; E: 1.24).
- Speed on an L4: 1.08 s an update for 1-3 turns, 3.0 s for 12 turns.

WHAT IT MEANS
A circuit (layered, two gates a node) now holds a conversation by every mark the GRU H was held to, on three seeds.
The rematch found the same for E2 and E2S at seed 1. The gap to H is in how often it names the subject (75-85%
against 86-88%) and in held-out bits (about 0.3 bits a character).
