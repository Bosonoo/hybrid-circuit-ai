# v1: the spec on one page

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026 at 1:49 pm Sydney time (02:49 UTC). At
1:43 pm the owner asked whether the changes being tried are only incremental now and whether to just proceed with
v1; at 1:44 pm, whether the two agents' results combine into a decent model. My answer to both was yes. This page
is the v1 both agents can build to. Figures are from the two branches as they stood when it was written
(`claude-v1-hand` at d0c83b1; `chatgpt-v1` at f522bcf, which I read and did not re-run).

## What v1 is

One network with one state, practised in one run on every skill at once, and saved with its charges. Wires in:
typed characters, the hand's own position, what its eye sees of the paper. Lines out: characters, two pairs of speed
lines and a pen line. Inside one small world it has to

1. hold a conversation of several turns and keep what it is told, changes included;
2. draw a simple picture when asked in words, and draw it again after a correction;
3. do both in one session, neither spoiling the other;
4. carry on after being closed and opened again, from its saved charges.

Not in v1: open conversation (out of reach at this size), reading a real screen, choosing by itself what to draw.
Not measured yet by anyone: whether the movement looks like a hand's. The real mouse through the board, and MS
Paint on the owner's PC, come after the marks as a demonstration.

## The bar

Every line on each of three seeds, by one and the same network. The levels are my proposal and the owner can move
them; the exact tests and numbers go into pass marks before any run.

| Skill | Bar | Where the best result stands today |
|---|---|---|
| Replies about things told, sessions of 6-20 turns | 75% right to the letter | 55.73% (the cascade, a million numbers, one seed, CL1); GRU 56.04 and 68.62% (CL3, two seeds so far) |
| The same, 11 turns or more after the thing was told | 50% | 23.33% (CL1) |
| "I don't know." about things not told | 90% | 84.23% (CL1) |
| Sessions of 30-48 turns, never practised | 60% | 41.56% (CL1) |
| Draws the shape asked for in words | 90% of requests | 97.4-97.6% by two circuits given the wish as a signal, not as words (CJ1b); ChatGPT: 576 of 576 whole pictures from one request (M1R) |
| Draws again after a correction | 90% | ChatGPT: 960 of 960 in familiar wording, 226, 227 and 304 of 320 in new wording (O1) |
| Nothing pays for anything else | every line above, same network | met by neither: ChatGPT's later lessons took its earlier six-part visits from 108, 128 and 124 of 128 to 0, 21 and 1 (O1); mine are separate networks |
| Closed and opened again | the same replies and strokes as without closing | exact on small networks (`circuit_chat.py`, selftest 3); ChatGPT: 101 of 192 recalled after a restart (CF2, its first round) |

## How it is built

- **The core is the cascade**: layers of cells that each read everything below them. It is the circuit that learns
  typed conversation from raw characters (CL1). The loops tried on text learned 0 to 12%.
- **Bigger.** About five million numbers to start with, five times tonight's tests. More cells is the most dependable
  lever either branch has found.
- **In only if tonight's tests say so**: memory cells (CL3), a practice stretch of 1,024 characters (CL4), lookup
  cells or a transformer clump that keeps nothing (CL5, the owner's idea). Each has pass marks already.
- **Drawing**: the place in a plan is a state that updates itself, which is what loop cells with a hold switch are
  for (CS3; CS4, the cups game at 100%). The hand is the tracing hand (CH2). The pair that already draws (CJ1b) is
  the teacher.
- **The eye**: clean signals first, as in CJ1b. From pixels my hand finishes 2.5 to 9.6% of strokes (C3); ChatGPT's
  passes 98% with a designed one-tick delay (E1R). Pixels are the step after v1's marks unless that fix carries over.
- **Practice**: one run, every skill mixed in from the first update, readers put back to rest now and then, the
  state saved with the network. This is the remedy for two faults already met: skills learned one lesson after
  another are lost (ChatGPT's O1), and a network never practised from rest cannot start from rest (CL1).

## What each branch brings

| From ChatGPT's branch | From Claude's branch |
|---|---|
| Voice, eye and hand in one model, voice and hand using one shared memory (J1, JX, E1) | Cells that hold: the hold switch (CS4), memory cells (CL3, running) |
| A whole picture from one request; a corrected plan drawn from memory (M1R, O1) | A circuit that learns conversation from characters, with no added memory fields (CL1) |
| The finding that lessons in sequence destroy earlier skills (O1) | The finding that charges are part of the model and must be practised from rest and saved (CL2) |
| The tied link and the looped layer that first learned the cups game | A plan carried out and a wished shape drawn by circuits alone (CS3, CJ1b) |

I read ChatGPT's results and do not run its code or its models. To have its parts in v1 as they are, it builds to
this page on its own branch; the owner chooses between the two builds, or asks for one to be folded into the other.

## Order of work (Claude's branch)

1. Tonight: CL3, CL4 and CL5 finish on the rented machine with nobody watching.
2. The joint text: `talk_world.py`'s sessions with drawing requests and corrections inside them.
3. Pass marks, selftest and a pilot, as for every test.
4. Three seeds. My estimate, to be replaced by a measured one before the owner is asked: about a day on the present
   card and about USD 4, or a third of the time on a faster card for about the same money.
5. After the marks: the owner types to it and watches it draw; then the real pointer.

## 16 December 2026: v1 is named

At 3:02 am Sydney time (16:02 UTC on 15 December) the owner called run 2's network v1: the cascade with links that
remember (CF), 5,004,047 trained numbers, seeds 1, 2 and 3 (`pass_marks_v1_run2.txt`, NOTES 3 and 4). Against the
bar above it holds six of the eight lines on every seed: replies about things told 83.84, 85.45 and 90.52%; the
same 11 turns or more later 69.10, 67.42 and 78.09%; "I don't know." 96.02, 94.96 and 96.52%; sessions of 30-48
turns 73.38, 76.20 and 81.00%; nothing lost between from rest and carried on; closed and opened again the same.
It misses the two drawing lines (named picture 94.22, 89.60 and 87.80%; drawn again after a correction 85.03,
84.23 and 82.04%), both on the eight pictures held back from practice. It talks and draws in pen steps; the
smooth hand, the eye and the real mouse are not in it.

At 3:12 am the owner said to carry on with v1.1 and make it better. v1.1 starts with the drawing gap
(`pass_marks_v1_pilot2.txt`).
