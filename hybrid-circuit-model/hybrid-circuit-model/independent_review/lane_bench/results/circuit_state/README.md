# CS1: can the circuit keep real state by itself?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 2:02 am Sydney time (14 December,
15:02 UTC). Pass marks: `pass_marks_cs1_circuit_state.txt`, written at 1:28 am Sydney time before the script, with
NOTE 1 before any run and NOTE 2 at the end. Script: `circuit_state.py`. Every figure here is from `digest.txt` in
this folder (sha256 `7979980d89afda01bb6945bd0a7e8af736c4c2fe65cf6fcf875921f7b3a01e18`, the same as the rented
machine's copy) unless a sentence names another source.

## Why it was run

The owner's steer for this round is "the intelligence of the circuit itself". In `layered.py` every cell steps as
`v <- a*v + b`, with `a` and `b` set only by the layers below, so nothing a cell holds can change what the layers
below it do. The circuit has no loops inside it. The design note of 11 December said this "may be worse at keeping
track of things from moment to moment", and it had never been tested on a state-tracking task.

## What ran

One symbol a beat on one lane a symbol; half the beats carry a filler. After every beat the network says the state.

- **LATEST** (the control): the last value written. A set-and-reset latch does it.
- **TOGGLE**: a bit that flips. **COUNT3**: a count round a cycle of three. **SHELL**: which of three cups hides a
  ball as cups are swapped. In these three the next state depends on the present one.

Arms, about 87,000 trainable values each: **G**, a GRU; **L**, the layered circuit as the hand uses it, with a narrow
fast layer C on top and generic starting values; **LF**, L with one addition, an inner loop: C's voltages at the end
of a beat are sources for every layer during the next beat. L is LF with those links cut, and the selftest shows
the two give identical outputs when the loop is cut. Nothing is wired for a task and there are no labels beyond the
task's own answers.

Practice: 2,000 updates of 64 fresh streams of 32 beats. Test: 200 fresh streams of 256 beats, scored by band of
beats; FAR is beats 129 to 256. 36 runs on the rented machine, 14:33 to 14:56 UTC on 14 December, all ended cleanly.

## Result

| Mark | Asked for | Got on seeds 1, 2, 3 | |
|---|---|---|---|
| V: some network learns each task and carries it | G at least 90% FAR | 100% on all four tasks | pass |
| C: the plain circuit can latch | L at least 90% FAR on LATEST | 100, 100, 100% | pass |
| H: the reading | L within 15 points of chance FAR on TOGGLE, COUNT3, SHELL | 49.69, 49.71, 49.79% (chance 50); 33.54, 33.47, 33.00% (chance 33.3); 32.96, 33.00, 33.24% (chance 33.3) | pass: the limit is real |
| F: the cure | LF at least 90% FAR on all four tasks | LATEST 100%; TOGGLE 100%; COUNT3 100%; SHELL 32.78, 32.80, 34.31% | fail, on SHELL |

![Score by position in the stream, for each task and arm](cs1_state_by_stream_length.png)

Each point is one seed and the line joins the mean of the three. The grey band marks the lengths practised.
`circuit_state_figure.py` redraws the picture from the digest.

More from the digest:

- **Inside the practised lengths (beats 1 to 32) the plain circuit looked better than it was**: 63.39, 70.83 and
  70.84% on TOGGLE, 87.28, 90.64 and 92.11% on COUNT3, 51.13, 48.44 and 51.02% on SHELL. On beats 33 to 64 it was
  already at chance: 50.30, 49.86, 50.11%; 34.56, 35.84, 35.64%; 32.05, 32.39, 33.78%.
- **LF uses its loop.** Tested with the loop cut, it scores 50.54, 49.45 and 50.54% FAR on TOGGLE and 33.59, 33.47
  and 33.36% on COUNT3.
- **On SHELL the loop made no difference**: LF's scores and final losses (0.8573, 0.8235, 0.8397) are at the
  same level as L's (0.8255, 0.8657, 0.8446).

My chances, written first: V 70%, C 70%, H 85%, F 40%. My seed-1 guesses for FAR (LATEST, TOGGLE, COUNT3, SHELL):
G 99, 97, 95, 95 (got 100 on all); L 97, 51, 34, 35 (got 100, 49.69, 33.54, 32.96); LF 97, 85, 70, 60 (got 100,
100, 100, 32.78).

The declared second round is not allowed. Its conditions were that on seed 1 LF scores at least 80% on beats 1 to
32 of the failing task, or that its loss is still falling by more than 5% over the last 500 updates. On SHELL it
scores 50.78%, and its loss went from 0.8660 at update 1,500 to 0.8573 at 2,000, a fall of 1.00% (losses read from
the result files on the rented machine).

## What it means

1. **The limit is real.** The circuit as v1 uses it cannot keep a state whose next value depends on its present
   value. It can keep the latest value it was given.
2. **It can look as if it keeps state.** On the count it reached 87 to 92% inside the practised length, by counting
   events on a fading cell and reading off the level, and fell to chance on the very next band of beats. A test
   that stops at the practised length would have passed it.
3. **A small inner loop lifts the limit for flipping and for counting round a cycle, and it trains** from generic
   starting values with the task's own answers: 100% out to eight times the practised length on every seed. From the
   loss curves in the result files, the loss first fell under 0.05 after 500 to 700 updates on TOGGLE (the GRU: 500)
   and after 800 to 1,000 on COUNT3 (the GRU: 500).
4. **The loop as built is not a full cure.** It did not learn the cups game in 2,000 updates, where the GRU's loss
   fell under 0.05 after 900 to 1,200. The cups need the swap and the ball's cup taken together, nine cases in all;
   a conductance cell adds its inputs, so it can only take two things together in two stages. Too little practice
   and that two-stage step are the two suspects, and neither has been tested.
5. **What this does not show.** These are toy tasks on networks of 87,000 values, with an answer asked on every
   beat. The loop is read once a beat. Nothing here has been tried on the language circuit or on the hand. With the
   loop the circuit can no longer be run through time in one parallel pass, which is what made the layered design
   fast; in this script a circuit update takes about 0.65 s and a GRU update 0.03 s.

## Published results that point the same way

Both are about relatives of the circuit, not the circuit itself.

- N. A. Knorozova and A. Ronca, "On the Expressivity of Recurrent Neural Cascades" (arXiv 2312.09048): networks
  with no cyclic dependencies among their recurrent neurons and positive recurrent weights capture the star-free
  regular languages, the non-counting kind; going further needs neurons that implement groups.
- W. Merrill, J. Petty and A. Sabharwal, "The Illusion of State in State-Space Models" (ICML 2024, PMLR
  235:35492-35506; arXiv 2404.08819): Mamba-style models cannot express permutation composition, and a minimal
  change lets them express and learn state tracking. `proposal_layered_circuit.md` calls the layered cell "nearly
  the core of Mamba".

## Files

- `digest.txt`: all 36 runs and the marks.
- `cs1_state_by_stream_length.png`, drawn by `circuit_state_figure.py`.
- On the rented machine only: the 36 result files with their loss curves, and the logs.
