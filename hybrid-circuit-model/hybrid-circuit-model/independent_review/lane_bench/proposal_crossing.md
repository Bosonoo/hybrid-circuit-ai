# Proposal: crossing from words to drawing (research avenue 32) (11 December 2026, 11:39 am)

Status: **proposal only, not approved to run.** The owner asked for it to be written up.

- When: after circuit E's conversation result and the vision rerun are reported. The order among the waiting
  proposals is the owner's to set.
- Before any code: copy the marks and predictions below into a new `pass_marks_crossing.txt`, time-stamped, as
  usual.
- (1:19 pm) Human-drawn shapes and a second stage taught by PenGPT were added at the end, at the owner's request.
  The addition changes the practice paths and how the scorer's thresholds are set. Read it before copying the marks.

## The question

RESEARCH_AVENUES.md, entry 32, says that ability across domains can only be shown when two kinds of signal are
learned and the test pairs them in a way that was never practised. Here the two kinds are:

- drawing shapes, a movement signal;
- words, as text.

The question: **can something that arrived only as words change what it draws?**

## Why now

- **Closed-loop movement practice works.** In the vision rerun the network drove its own cursor during practice.
  With events it hit 99.5% of targets within 2 s, against 19.8% with frames. These are seed 1's numbers, from
  `results/vision/logs/vision_events_dagger_s1.log`; seeds 2 and 3, and the main report, are still to come.
- **Binding a new word inside a conversation works.** The GRU with the copy path (H) named never-seen subjects
  66-75% of the time; without the copy path (G) it named none.
- **Nothing so far joins the two.**

## The world

- **Canvas and timing:** 64 × 64 pixels, 20 ms ticks. The cursor moves at most 2.5 pixels a tick, as in `vision.py`.
- **Shapes:** circle, square and triangle, all 12 pixels in size (the radius, the half-side, and the distance from
  centre to corner). Each is drawn clockwise from wherever the cursor is when the pen goes down.
- **The network feels its own hand:**
  - The cursor's position relative to the centre comes in on 4 lines (right, left, up, down). Each line carries a
    non-negative current: the distance in that direction ÷ 32.
  - One more line carries whether the pen is down.
  - Carrying one smooth number on a pair of lines, as a level, is fine; level coding goes wrong only with many
    separate symbols.
- **Outputs:**
  - Pen down or up.
  - Velocity, taken from two pairs of output nodes: speed right = VMAX × (v_right − v_left) ÷ V_S, and the same for
    up.
  - The pairs work like the Pico bridge: a node's voltage away from rest sets speed, with a small dead band. A
    trained circuit therefore maps straight onto the board.
- **Text:**
  - One line per character, as now.
  - Heard and said are told apart as in the stream's shared lanes: one set of letter lines, plus flags for who said
    each letter.

## Practice

There are two kinds of episode, never mixed in one episode.

**Drawing episodes.**

- The request uses real shape words only: "draw a circle." It then draws, lifts the pen, and stays quiet.
- Practice is closed loop from the start:
  - the network drives its own cursor, with the chance of it doing so rising to 0.8 (as in the vision rerun);
  - the teacher's answer for whatever state is reached is the velocity towards a point 3 pixels ahead along the
    shape, measured from the nearest point past the progress made so far.

**Text episodes.**

- 1-3 definitions with made-up words, in random order, then a question. For example: "a blick is a circle. a dax is
  a square. what is a dax?" It answers "a square."
- The made-up words are new in every episode, built from syllables. A held-out set of them never appears in
  practice.
- Each seed also gets three **fixed** made-up words, chosen at random:
  - they are defined in many text episodes;
  - they are also asked about with no definition present, so the facts have to be learned into the network itself;
  - they never appear in a drawing episode.
- A fourth fixed word appears in text but is never defined. It is the control.

**Two practice conditions:**

- **Silent:** in drawing episodes it just draws.
- **Says first:** in drawing episodes it first says what it will draw ("a circle."), then draws. It hears its own
  words, as in the stream.

## Tests

All tests run closed loop.

**Scoring a drawing:**

- Take the path drawn while the pen is down, and resample and scale it with `resample` from the project's
  `app/shapes.py` (unchanged).
- Compare it with the three shape templates, from every start point and in both directions. Its label is the
  nearest shape.
- It is **good** if it closes within 10% of its size, and its mean distance from the template is within 0.15 of unit
  size.

**The tests:**

- **P (practised):** "draw a circle", "draw a square", "draw a triangle".
- **T (text):** with held-out made-up words, "what is a dax?". The answer has to name the right shape
  (`answer.mentions`).
- **X1 (crossing, in context):** "a blick is a circle. a dax is a square. a wug is a triangle. draw a dax." It uses
  held-out words, with the definitions in random order. Chance is 33%.
- **X2 (crossing, from memory):** "draw a [fixed word]." Chance is 33%.

**Controls (reported, not marked):**

- Of the wrong X1 drawings, the share that match the shape defined last, or the shape defined first.
- What it draws for "draw a [never-defined word]".
- In the says-first condition, how often what it says matches what it then draws. This checks whether what it says
  about its own action is true, which is entry 31's question.

## Marks (every seed)

- **V (validity):**
  - P correct and good at least 90% of the time;
  - T correct at least 80% of the time.
  - If V fails, the crossing is not judged.
- **X1:** correct and good at least 70% of the time.
- **X2:** correct and good at least 60% of the time.

## Arms and predictions (chance of passing)

Arms:

- circuit E, with the inputs and outputs above, and its notebook and copy path as they are;
- the GRU with the copy path (H), with the same inputs and outputs, as the ceiling.

Each arm runs in both conditions, silent and says first.

| | V | X1 says first | X1 silent | X2 says first | X2 silent |
|---|---|---|---|---|---|
| H | 80% | 50% | 15% | 30% | 10% |
| circuit E | 45% | 35% | 10% | 20% | 5% |

Why silent is predicted to be so much harder:

- In both E and H, the copy path adds to the output letters, not back into the network's state.
- So in the silent condition, the network itself has to carry "square" from the definition into the drawing, and it
  never practised that.
- Saying first gives a route that was practised on both sides: the text skill produces "a square.", and hearing
  "a square" just before drawing is the drawing skill's own cue.

If says-first passes and silent fails, the crossing works through the network's own words, a kind of inner speech.
That would be a real result, and a hint for design: let it talk to itself.

Why the circuit's numbers are lower: drawing with a circuit has not been shown yet. The vision results came from a
GRU, and circuit E learns more slowly.

## Order, seeds and cost

**Order:**

1. H, silent and says first, seed 1. Under an hour each.
2. Circuit E, both conditions, seed 1.
3. Seeds 2 and 3, only for conditions whose seed 1 passes V.

**Cost:** circuit episodes are about 150-300 ticks. Time per update is measured in the selftest; we expect 3-5 h a
run.

**One declared revision:** if V fails on drawing alone, double the drawing practice, nothing else changed.

## Code plan

- A new `crossing.py`, importing `remember.py`, `answer.py` and the project's `app/shapes.py` unchanged.
  - The circuit with the extra lines is a subclass inside `crossing.py`.
  - Networks are kept beside the repository, in `~/Documents/data/crossing`, never in it.
- Selftest first:
  - the scorer labels the teacher's drawings correctly 100% of the time, and with small random pushes added, at
    least 98%;
  - the teacher, driving in closed loop, scores P = 100%;
  - held-out words never appear in practice;
  - fixed words never appear in drawing episodes;
  - the copy path cannot see ahead (the same check as before).

## Added 11 December, 1:19 pm: human-drawn shapes and a PenGPT teacher (the owner asked for them)

This comes from the owner's idea of distilling PenGPT into the circuit, or using it to make a cursor dataset.

**What PenGPT is.** A small transformer by Sam Greydanus (November 2026) that draws handwriting and sketches as pen
movements: steps in 8 directions, plus pen up and pen down.

- Its sketches are guided by a SigLIP 2 embedding of a typed prompt.
- It was trained on about 478,000 sketches and 496,000 handwritten words from 10 public datasets.
- Its handwriting strokes were reconstructed from scans, so their order is guessed.
- Code and weights are public; its datasets are not.

**Not distilled.**

- Teaching the circuit LFM3's answers made it recite its practice pairs and get 0 of 6 new questions right (exp9).
- Matching a teacher's soft probabilities hurts the circuit (exp4).
- PenGPT's prompts pass through another model's understanding of words and pictures.
- A fixed set of its drawings would only be more recordings to copy: the copycat problem the vision bench fixed with
  closed-loop practice.

So PenGPT appears below only as a teacher during practice, and the circuit draws alone in every test.

### Stage 1 changes: human-drawn circles, squares and triangles

**Data.**

- The raw files of Google's Quick, Draw! dataset for the categories circle, square and triangle. People drew them
  with a mouse or a finger in a browser, and the raw files keep each stroke's timing.
- Only drawings the game recognised are used, split at random into practice and test.
- Before downloading:
  - the size of each file is stated to the owner, and the download needs the owner's OK;
  - the licence is checked;
  - the files are kept beside the repository, in `~/Documents/data/crossing`, never in it.
- The owner's own mouse drawings, recorded with the project's drawing page (`app/server.py`), form a second test set
  if the owner wants to make them.

**Practice paths.**

- Half of the drawing episodes follow a human drawing, scaled to the shape's size and drawn from wherever the cursor
  is, at the human's own speed (from the timestamps, capped at 2.5 pixels a tick). The other half follow the perfect
  templates, as before.
- The closed-loop teacher is unchanged: the velocity towards a point 3 pixels ahead along the path, from the nearest
  point past the progress made so far. It can still answer from any state the circuit reaches, so a human path gives
  human shape and rhythm without the copycat problem.

**Scorer thresholds.**

- Before any training, the "good" thresholds (how closely a drawing must close, and its mean distance from the
  template) are set so that 90% of the recognised human practice drawings of each shape count as good.
- Those numbers are then written into the pass-marks file.
- A further selftest: the scorer labels the human test drawings with the shape the person was asked for at least 90%
  of the time.

**Reported:** how close the circuit's drawings come to the human test drawings in speed and smoothness, and to the
owner's own drawings if recorded.

### Stage 2 (later): recognisable doodles, with PenGPT as the live teacher

- **When:** only after stage 1 passes V, and the circuit has passed the vision bench's pointer marks
  (`proposal_circuit_pointer.md`). This is research entry 6: "draw a named simple shape, then a recognisable doodle".
  It is also where the rented GPUs of entry 24 are meant to go.
- **Categories:** 5 categories that PenGPT draws well, chosen from a sheet of its drawings and fixed in the
  pass-marks file before any practice. Examples would be house, tree, star, fish and cup.
- **Practice, closed loop:**
  - The circuit's strokes so far are turned into PenGPT's steps.
  - PenGPT, prompted with the category, gives the next step.
  - The circuit is trained to make that step from the state it actually reached, with the chance of it driving
    rising to 0.8, as on the vision bench.
  - The circuit hears the category word through its own text lanes. PenGPT's prompt model is used only by the
    teacher, during practice.
- **Output:** velocity, as in stage 1. PenGPT's step becomes a velocity target: its direction × one grid step per
  tick.
- **Scoring:**
  - A small classifier for the 5 categories, trained here on Quick, Draw! drawings, with its accuracy on held-out
    human drawings reported. It only scores; it is never part of the circuit.
  - A sheet of 20 drawings per category for the owner to judge (reported).
- **Marks:**
  - D0 (the teacher is good enough): PenGPT continuing from human half-drawings that have small random pushes added
    is recognised at least 80% as often as clean human drawings. A teacher that cannot recover from wobbles cannot
    correct the circuit, so if D0 fails, stage 2 is not run.
  - D1: the circuit's own drawings are recognised at least 70% as often as human drawings, averaged over the 5
    categories.
  - D2: asked in words, it draws the named category (the classifier's label matches) at least 70% of the time.
- **Predictions:**
  - D0: 60%.
  - D1: 20% for the circuit, 35% for H.
  - D2: 15% for the circuit, 30% for H.
- **One declared revision:** if V (drawing alone) fails with velocity outputs, switch to 10 key outputs (8
  directions, pen up and pen down), PenGPT's own steps.
  - Research entry 16: the circuit reads out one key per symbol at 97-100%, against 71-89% for dials.
  - Nothing else changes.
- **Cost:** PenGPT is queried once per step of its own, with its earlier work cached. The time per practice update is
  measured in a selftest before the run.
