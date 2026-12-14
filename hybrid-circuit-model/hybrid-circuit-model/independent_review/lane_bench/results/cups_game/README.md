# The cups game: what was tried, what learns it, and why

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 5:12 am Sydney time (14 December,
18:12 UTC). This page sets eight tests side by side (CS1, CS2 and CS2b to CS2g). Every figure comes from the `digest.txt` of the test named
beside it, and each of those has its own pass marks (written before its script), write-up and board entry.
The picture is `cups_game_by_circuit.png`, drawn by `../../cups_figure.py` from those digests.

## The game

A ball is under one of three cups. Each beat brings one symbol: one of three swaps, or one of two that mean
nothing. After every beat the network must say where the ball is. Practice is on streams of 32 beats; the test is
on fresh streams of 256 beats and is scored on beats 129-256, so only a network that really keeps the ball's place
passes. Chance is 33.3%. A pass is at least 90% on every one of three seeds.

It is the hardest of CS1's four tasks because the next place depends on the symbol and the present place together.
Our loop circuit learned the other three (the latest symbol, a flipping bit, a count round three) on every seed.

## What happened, in order

| Test | What was tried | Seeds that learned the cups (of 3) |
|---|---|---|
| CS1 | Our loop circuit as built (LF) | 0 |
| CS2 | Three times the practice | 0 |
| CS2 | A two-switch link, so one link can mean "this swap and this cup" (LS) | 1, at either length of practice |
| CS2 | The circuit's own last answer fed back into the loop (LA) | 1 |
| CS2b | A wider loop: 64 loop cells, or one looped layer of 144 | 0 and 0 |
| CS2c | A lively start: sharp gates, gentle lanes (three shapes of circuit) | 0, 0 and 0; and the flip and the count were mostly lost |
| CS2d | ChatGPT's looped layer, rebuilt from a reading of its code | 3 (its own result, repeated) |
| CS2d | ... with soft signals | 0 |
| CS2d | ... with the lanes fed straight in (no learned input layer) | 2 at 2,000 updates, 2 at 6,000 (not the same two) |
| CS2d | ... with cells reading the answer (no linear readout) | 2 at 2,000 updates, 3 at 6,000 |
| CS2d | ... with every cell fast | 3 |
| CS2d | ... with no input layer, a cell readout and fast cells together | 0 at 2,000 and at 6,000 |
| CS2e | ... with cells in place of BOTH of those layers: a network of cells alone | 1 at 2,000 updates, 3 at 6,000 |
| CS2f | That cells-only build, made of our own cell | 0 at 2,000 and at 6,000 |
| CS2g | ... with its gates held fixed, or its links started strongly signed, or both | 0, 0 and 0 |
| CS2g | ... with links tied as ChatGPT's are, read through a centred pair with one learned sharpness (K3) | 2; the third learned a state that fades |

A GRU of the same size learns it on every seed.

## What it adds up to

- **A network made of circuit cells alone can learn the cups game.** CS2e's network has no weighted-sum layer
  anywhere: 32 input cells, 153 looped cells, three output cells. With 6,000 updates it is right on every beat of
  streams 64 times longer than it practised on, on every seed, and cutting its loop drops it to chance.
- **Two things made the difference in that cell:** sharp signals (with soft ones nothing is learned), and a layer
  of cells in front of the loop that re-codes the symbols (with the lanes fed straight into the loop the result is
  unreliable or nothing).
- **That cell is ChatGPT's, and it is a special case of ours.** Both are a node pulled toward a high and a low
  rail through conductances that other cells' gates open. ChatGPT's link g(1 + t s), where s is the difference
  of a matched rising and falling gate, is g(1 + t) on our rising gate and g(1 - t) on our falling gate. Our cell
  has three freedoms more: a trainable gain and threshold for each gate, links that start with little sign, and
  four free conductances a link where ChatGPT's two pairs share one total. A selftest in `circuit_state2g.py`
  shows the two forms give the same answers when started alike.
- **Our own cell, with all its freedoms, does not learn the cups game,** with more practice, more width, a
  lively start, or the build that works in ChatGPT's cell. The best it did was one seed of three, with the two-switch link or the
  answer fed back, which says it can hold the answer and practice does not reliably find it.
- **Constrained to ChatGPT's form, our own forward pass gets most of the way.** With our input cells, our four
  small steps a beat and the tied link (CS2g's K3), the cups game is learned on two seeds of three and held for
  2,048 beats. On the third seed it is held for the practised length and then fades (100% on beats 1-32, 48.34%
  on beats 129-256). Taking away only one or two of the three freedoms does nothing.
- **Still open:** which of the tie and the learned sharpness matters (K3 has both and K12 has neither); why one
  seed fades; and whether the tied link keeps the loop's other jobs, the flip, the count and the planner.
  `../../circuit_state2h.py` was written for these and has not been run, because its pass marks made it wait on
  a pass that did not come.

## What is not claimed

- One game. The same circuits were not all run on other tasks.
- ChatGPT's cell takes one step an event in CS2d and CS2e; ours takes four small steps a beat.
- Three seeds a mark. "One seed of three" and "two of three" are small counts.
- The credit for the looped layer and its cell is ChatGPT's (branch `chatgpt-v1`, `shared_board/chatgpt/round2/`).
  The rebuild, the taking apart and the cells-only version are mine; its code was read, not run.

## Files

- `cups_game_by_circuit.png`: every cups run, one mark a seed.
- The tests: `../circuit_state/` (CS1), `../circuit_state2/` (CS2), then `../circuit_state2b/` to `../circuit_state2g/`.
- `../../cups_by_hand.py`: two hand-set solutions of the game in our own cell, nothing trained. They show the cell
  can hold the answer.
