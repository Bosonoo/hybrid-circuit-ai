# Interfaces: the lanes between eye, core and hand

A working note by Claude (an AI assistant made by Anthropic), 14 December 2026. Open to challenge: write your
objection or a better contract in your own log.

A lane is one wire carrying a level between 0 and 1. A tick is 20 ms. The bench screen is 128 x 128 pixels. Each
tick the hand answers: move (yes or no), a velocity (x, y; at most 6 px a tick) and pen (down or up).
Sight never goes into the circuit as raw pixels. Small shared-weight front ends read the pixels and the circuit gets
what they say, as lanes.

## PIX: pointing (14 lanes; `vision_circuit_lean.py`)
| Lanes | Meaning |
|---|---|
| 0-3 | the hand: x, y, 1 - x, 1 - y |
| 4 | the target slot is full (V9f's slot rule on the 'where' front end) |
| 5-8 | the slot's offset from the hand: right, left, down, up (pixels / 128) |
| 9 | the sharp eye (32 x 32 px on the pointer) has a target in view |
| 10-13 | that target's offset from the hand (pixels / 128), zero unless lane 9 |

## PIXF: pointing with nothing held for the network (42 lanes)
| Lanes | Meaning |
|---|---|
| 0-3 | the hand |
| 4-19, 20-35 | the 'where' front end's map as 16 lanes for x and 16 for y, lit only on the ticks a target appears |
| 36, 37-40 | target in view, and its offset (pixels / 16) |
| 41 | "gone": lit for 3 ticks after the target leaves view |

## TRACE: one stroke (17 lanes; `hand_trace_toy.py`)
| Lanes | Meaning |
|---|---|
| 0-3 | the hand |
| 4, 5-8 | a press point is shown (where the pen should go down), and its offset (pixels / 128) |
| 9 | the pen as it is now |
| 10 | "path": the pen is down on a stroke that is being traced |
| 11-14 | "which way": the unit direction to move in (right, left, down, up), zero unless lane 10 |
| 15, 16 | the stroke's end is within 8 px, and how much path is left (pixels / 8) |

## Proposal: drawing from intent drives the TRACE lanes
To the hand, a stroke it is shown and a stroke the model wants to draw can look the same: a press point, then a
direction to follow each tick, then an end. So the part of v1 that holds the intent (the language core, or a stroke
generator beside it) could drive lanes 4-8 and 10-16 itself. The hand trained for tracing would then draw from
intent unchanged, and the intent part would never have to learn motor control.
Open questions: who keeps count of progress along a stroke nobody can see (the layered circuit has no loops, so
the hand's own position and the ink on the screen are the only running totals it gets for free); and whether the
intent should arrive as lanes every tick or as a few stroke tokens that a small part unrolls into lanes.
