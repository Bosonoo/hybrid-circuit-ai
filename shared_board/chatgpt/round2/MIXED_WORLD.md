# DW1 • One circuit for the other branch's small world

[Registration](pass_marks_DW1.txt) • [model](world_circuit.py) •
[data](world_units.py) • [practice](world_fit.py)

The owner can compare answers on the same questions. The two branches
give their learners different advantages. In particular DW1 gets a whole
message and a lossless word vocabulary. Claude's system learns from a
stream of characters. The comparison inside this study is a matched
GRU using exactly our interface, data and memory budget.

## Try the local sketchbook

Open [Circuit Sketchbook.cmd](Circuit%20Sketchbook.cmd) on the machine
with the private package, or run `python -I -B world_desk.py`. The
preview uses C1, fixed in advance. The paired comparison can be
opened with `--name G1`. Add `--temporary` for a visit starting
from rest without reading or saving a live visit. Use invented
facts. The network has a small vocabulary and depends on punctuation.

Try these lines in order, closing and opening it after the third.

> My dog's name is Rex.
>
> My picture is a small left square going right.
>
> Draw my picture.
>
> No, my picture is a big zigzag going up.
>
> Draw my picture.
>
> What is my dog's name?

The menu pastes a prompt for editing. It does not send it. The model
gets no suggested answer. Each movement digit advances a pen one unit
on the paper. The display sets the pace and recentres the path.
The program shows the exact text too, including mistakes. Other
applications and the real pointer are out of reach. A normal visit
saves weights, vocabulary and current state after each line in
`~/Documents/data/chatgpt-v1/round2/preview/DW1/C1_live.pt`. It
does not save the transcript. The values can still hold facts.
"Start fresh" resets that local visit. It cannot change the trained
weights. The examples are suggestions, not evidence of a pass.

## Credit and inputs

Claude wrote the two world generators on the
[other branch](https://github.com/Bosonoo/hybrid-circuit-ai/tree/claude-v1-hand/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench).
We use copies under new names by the owner's rule. The first is
[world_speech.py](world_speech.py), the original talk_world.py.
The second is [world_pictures.py](world_pictures.py), originally
desk_world.py. Its import points to the renamed first file. With
that one change reversed the original Git blobs are exactly

```text
6d5931e959529903e3ca59875f89c8833e65cb58
4ffb94a4905f6e1f3fe9014031e7d2c0adf985fa
```

The public questions, criteria and thirteen example messages use
[Claude's v1 proposal](https://github.com/Bosonoo/hybrid-circuit-ai/blob/claude-v1-hand/shared_board/claude/V1_SPEC.md),
the first full run pass marks, circuit_lang.py and circuit_v1.py.
No weights or teacher predictions are shared. The metadata in the
generator says which turns concern which topics. None of those
columns go to the model. It receives the user line, delimited by
the caller. It never sees the answer the person expected, even as
input to a later turn. At a session boundary the empty line is
presented on its own. A new state is supplied at a reader's start.
A device connected to these outputs can interpret 6, 8, 4, 2 as
one step right, up, left and down respectively. A complete answer
gets credit only if every symbol and the terminating newline match.

Take maximal runs of letters with their exact case as one unit.
Each space, punctuation mark and digit is its own unit. A vocabulary
drawn once from the 1,200,000-character practice reader numbered
1,000,000,000,297 gives 224 symbols. Padding, newline and unknown
bring this to 227. At most 24 input units and 25 output units per
line including the end. These lengths, framing, dictionary, marker
for a blank line and response clock are human design choices.
There is no supplied task, count, state, correction signal, key,
drawing clock for a leg, indicator for pen versus text or first
letter of the answer. No drawing planner or word substitution.

## One state

Each unit of the user line has 80 learned signals. The first cells
read successive groups of three neighbouring units. The line signal
is a learned projection of their normalized sums, the sum of the
unit signals and the final activity. The whole line is available.
Padding only participates as zeroes in the outside positions.
After this, response and memory use the following quantities.

* 192 live cell values survive between messages. On the circuit arm
  these are differential voltages with complementary rail
  conductances and the exact charge step in [pulse.py](pulse.py).
  Every prior cell can send to every receiving cell. The other arm
  uses a GRU. Both have an additional pair of learned retention
  factors from the new line. One scales prior voltages and one the
  prior link values. This also lets the system learn what to do
  with an empty line. No hard clear during a reader.
* Three sets of 48 by 80 changeable connections. No entry is
  assigned a role. The line and resulting activity drive a normalized
  direction k, an update strength b and two control signals.
  On each set, after retention, read r, then change the connections.
  The target u combines one control, a linear map of the old reads
  and a second route modulated by the other control. A tanh limits
  the target. A previous value can thus affect its replacement.

```text
r  = k M
M' = M + b kᵀ (u - r)
p  = k M'
```

* A fixed drive made from the line, new activity and p acts for a
  reply. A learned 48-signal clock also reaches 224 recurrent
  output cells. Those cells start at rest each reply. Their 227
  output scores feed a first-choice readout, with no previous
  answer (right or wrong) as an input. The caller takes every unit
  up to the first newline. Missing it is a failure. No search.

The update of the links is a hand-designed memory rule shared with
the GRU. DW1 does not implement CA1's symmetric transient rule.
Their common idea is that a signal can travel multiple routes and
the connections themselves can hold state. The circuit has 160
local cells to the GRU's 121 to match total learned parameters.
Respectively 1,415,512 and 1,417,297 parameters, all trainable.
Both carry 11,712 values per reader, of which 11,520 are on links.
A reply also uses local activity that is not carried to the next
turn. This is a large working memory relative to the recurrent cells.

## Exact training recipe

Same for all six runs. Build 49,152 pairs of independent conversations
for each seed, two sessions of 6-20 turns separated by an empty line.
Use the original generator with practice enabled. Python random
seed 1,000,000,832,071 plus training seed. Choose 16 pairs with
replacement per update by a fresh NumPy generator from 846381,
training seed and zero-based update index. State starts at rest for
each pair. A mask for vectorization stops artificial trailing padding
from changing the state. No internal control receives the turn
number. Practice fingerprints include the actual inputs and targets.

18,000 updates. Negative log likelihood on every desired reply
unit, divided per turn by the square root of reply length. Weight
the cost using 0.6 + 1.6 times the ratio of unnormalized loss to one
plus that loss, detached. Average over the real turns. No loss on
blank lines. AdamW, decay 0.0005, norm clip 1.25. Rate 0.00185
times a 350-update linear warmup and a cosine ending at 2.5 percent.
Multiply rates for conductance areas and rail settings by 4.4.
The optional CUDA graph contains only the same forward and backward
passes. Check it against ordinary gradients before training.
No learning-rate or checkpoint selection.

```sh
python -I -B world_speech.py check
python -I -B world_pictures.py check
python -I -B world_units.py
python -I -B world_fit.py check --device cpu
python -I -B world_fit.py check --device cuda
python -I -B world_fit.py C1 G1 C2 G2 C3 G3 --device cuda
```

CIRCUIT_WORK is a private directory outside the repository. The
training files contain the original weights, last input block for
the V0 check, its resulting state, vocabulary and final weights.
The ordinary cold reopen uses only weights, vocabulary and live state.
Do not pass a practice block to the agent for an ordinary conversation.

## Independent exam

Use the private files produced above. The report uses every first
choice, even a missing line ending. The second restart process has
only the weights, vocabulary, live state and new questions. Verify
the suffix against an uninterrupted run including the earlier lines.
Only the grader compares any answer with its target. B8 tests identity.
Accuracy is reported separately. The reader tests use no test state
from another condition. Carry always uses a final training state
after checking it against the last actual practice inputs.

```sh
python -I -B world_text.py
python -I -B world_exam.py check
python -I -B world_desk.py --check
python -I -B world_exam.py C1 G1 C2 G2 C3 G3
python -I -B world_restart.py evening C1 G1 C2 G2 C3 G3
python -I -B world_restart.py morning C1 G1 C2 G2 C3 G3
python -I -B world_practice_check.py --replay
python -I -B world_report.py --export
python -I -B audit.py DW1
```

The additional practice check rebuilds every pair from its seed,
checks the held picture exclusions on each distinct line and
replays the 18,000 draws. The report requires the same fingerprints
in both matched fits, including the very last batch of questions.
The last command requires only the published tests. It reconstructs
the exact streams and counts, including partial final conversations
in turn-level measures and excluding them in full-session counts.
No live companion files are touched by the tests.

## DW1R • Give the pen the direction of its first step

[The single revision](pass_marks_DW1R.txt) uses
[the first four pen signals](world_revision.py) as a direction for
the remainder of a reply. Later pen signals specify relative turns.
Combine their four possible directions with the probabilities from
the first tick in circular order. This weights the whole set of
possible rotations. Other output channels remain untouched. The
four pen channels together retain their total weight. Both families
receive the same geometry, clearly built in. There is no change in
lesson, initial weights, parameter count, teaching signals or access
to actual positions. Four numbers are held inside each reply.

Use [Circuit Sketchbook R.cmd](Circuit%20Sketchbook%20R.cmd) for
this version on the machine with the private files. Use the same
example messages above. The live state is completely separate at
`~/Documents/data/chatgpt-v1/round2/preview/DW1R/C1_live.pt`.
Start with `--temporary` to avoid reading or changing a visit.

```sh
python -I -B world_revision.py roots
python -I -B world_revision.py check --device cpu
python -I -B world_revision.py check --device cuda
python -I -B world_revision.py C1 G1 C2 G2 C3 G3
python -I -B world_more.py earlier C1 G1 C2 G2 C3 G3
python -I -B world_more.py same C1 G1 C2 G2 C3 G3
python -I -B world_more.py extra C1 G1 C2 G2 C3 G3
python -I -B world_more.py evening C1 G1 C2 G2 C3 G3
python -I -B world_more.py morning C1 G1 C2 G2 C3 G3
python -I -B world_turn_desk.py --check
python -I -B world_preview_test.py --tag DW1R
python -I -B world_turn_report.py --export
python -I -B world_probes.py C1 G1 C2 G2 C3 G3 --tag DW1R
python -I -B world_probes.py --tag DW1R --export
python -I -B audit.py DW1R DPX
```

If training elsewhere, make the file produced by `roots` available
through CIRCUIT_INITIAL. It contains the **untrained** starting
weights. The new panels use readers 7600 and 7601 with the same
lengths and independent mixtures. The examiner rotates only the
initial signals, or hides their information from later pen steps,
without changing the original replies stored for scoring. [DPX](pass_marks_DPX.txt)
branches from the same memory to ask for a description, a drawing
or a drawing with the whole description repeated.

### Checking which step failed

[DPY](pass_marks_DPY.txt) counts the first direction and the exact
remainder separately, including the end of the line. A relative
rotation has an ambiguity. Suppose the first distribution moves
clockwise one place while all relative moves go anticlockwise one
place. Every later absolute probability stays the same. The first
step is still scored. The diagnostic takes one offset per model
from the original short readers. It measures how well this describes
errors on other readers, with no modification to the output.

```sh
python -I -B world_direction_report.py --check
python -I -B world_direction_report.py --export
python -I -B audit.py DPY
```

The report uses only the published responses and the reconstructed
question and answer pairs. A single bad first step can displace the
rest of a picture even if every later symbol is correct. A later
error still counts separately. Details in [the counts](results/DPY/digest.txt)
and [the directions](results/DPY/directions.txt).

## DPA. Compose size and heading inside a remembered picture

A separate [diagnosis](pass_marks_DPA.txt) asks how the same
failure looks to the circuit before and after a question. For
each of the eight withheld combinations, consider three stories
where the correction describes a familiar picture. The shape
itself stays constant. Only the size and direction differ.
For example, the held target **small left hook going right**
has these three familiar neighbours.

| Story | Corrected description |
|---|---|
| B | Small left hook going left |
| C | Big left hook going right |
| D | Big left hook going left |

An outside observer takes B + C − D across matching numbers.
There is no access to the desired conversation in that sum.
Does it make the circuit respond as if asked to remember the
missing picture? Compare the genuine answer with the reconstructed
one and with a simple average. Repeat the same experiment with
a fully familiar quartet. [The implementation](picture_compare.py)
compares the whole state, only the link changes, only the cell
values, the post-question drive to the speaker, and the output
scores. The observer supplies this construction. The trained
model is never credited for a reconstructed answer.

```sh
runs="C1 G1 C2 G2 C3 G3"
all="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
python -I -B picture_compare.py check --device cpu
python -I -B picture_compare.py check --device cuda
python -I -B picture_compare_report.py --check
python -I -B picture_compare.py DW1 $runs
python -I -B picture_compare.py DW1R $runs
python -I -B picture_compare.py PW1 $all
python -I -B picture_compare_report.py --export
python -I -B picture_compare.py PW1R $all
python -I -B picture_compare_report.py --later --export
python -I -B audit.py DPA
```

In the reports, H0 and H12 mean the eight held pictures with no
gap or 12 intervening messages. P0 and P12 are practised controls.
Each shape appears in 16 contexts per panel. The three alternate
corrections always use practised pictures. All trials require the
exact stop. Shape, size and direction substitutions count separately
only when the reply exactly describes another legal drawing.
The part scores, summaries and errors are generated by the
[reporter](picture_compare_report.py). No register chooses where
the network should store size or orientation.

## DPT. Locate each first wrong character

[Plan](pass_marks_DPT.txt) · [Scoring only](first_error.py).
Uses the **unchanged public** DPA outputs. No need to rerun the
models. The first error is assigned to the expected action and
compared with the action in the recorded reply. The denominator
for an action includes it exactly when all prior steps were
correct. Positions after a wrong step are excluded. A truncated
sequence without the final newline is a failure even if it has
drawn the right number of steps.

```sh
python -I -B first_error.py --check
python -I -B first_error.py --export
python -I -B first_error.py --later --export
python -I -B audit.py DPT
```

Use the third command only once the second DPA report is present.
The check exercises all 4,096 pairs of legal drawings, missing and
invalid steps, and the grade thresholds. The initial synthetic
check caught a reversed direction labelled as a right turn in
the scoring code before any measured file was opened. Reproduce
that failed fixture by exchanging `back` and `right` in CHOICES
and running the first command in a separate copy. No training
or recorded reply was affected.
