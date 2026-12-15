# Circuit desk · round two

The question is how much one circuit can do from its own changing state.
Try the same words twice, changing just one earlier fact. Ask for the
answer before and after a drawing. The most informative errors are often
different on those two turns.

[Plain results](../RESULTS.md) · [Research log with clock times](../LOG.md) ·
[Test index](../TESTS.md) · [Assumptions and limits](../ASSUMPTIONS.md) ·
[Run settings and commands](RUNS.md) · [Training receipts](checks/receipts/) ·
[Skills over time](HISTORY.md) · [Final requirements](pass_marks_B1.txt) · [Final test recipe](CANDIDATE.md) · [Public results](results/)

## Choose one experiment

Each window opens one network with its own private state. None loads
a helper to answer a question. These are separate experiments on
this branch. The owner named another run on Claude's branch v1.

| To try | Open in this folder | What it does |
|---|---|---|
| Run the final research companion | [Circuit Companion.cmd](Circuit%20Companion.cmd) | [B1](../STATUS.md#final-companion-exam) talks, points, clicks and draws on a private simulated desktop. |
| Change two facts or combine several questions | [Circuit Paths.cmd](Circuit%20Paths.cmd) | [CP1](CASCADE.md#cpa-inspect-the-question-and-its-competing-paths) shows what the circuit actually chooses when one contribution is removed. |
| Follow one connection through four steps | [Circuit Wires.cmd](Circuit%20Wires.cmd) | [PW1](PULSE_WORLD.md#follow-one-wire) shows what passed over one wire and what changed. Always temporary. |
| See a pulse move between cells | [Circuit Pulse.cmd](Circuit%20Pulse.cmd) | [PW1](PULSE_WORLD.md) speaks and draws with 80 voltages and 6,400 temporary links between messages. |
| Remember a picture through a conversation | [Circuit Sketchbook.cmd](Circuit%20Sketchbook.cmd) | [DW1](MIXED_WORLD.md) has more structured memory. It does better on long visits. |
| Point, trace and draw with a moving hand | [Circuit Desk.cmd](Circuit%20Desk.cmd) | I1R uses synthetic pixels, continuous motion and pen pressure. |

Try `My dog's name is Rex.` and then `What is my dog's name?`
in Pulse. Select **Pulse**, **+1**, **+2** and **+3** with the
same cell highlighted. Only the first step sees the message.
The wire and cell views are read-only. Uncheck **Show pulse**
for drawing. Try `Draw a small right hook going down.` Both here
and in Sketchbook a saved conversation may contain information
you supplied. Use made-up details on this prototype.

## Local preview

Where the private packages are installed, double-click **Circuit Desk.cmd**
on Windows. This launches the first circuit on the CPU. That seed was
chosen before the candidate tests. A model package, Python with Tk,
PyTorch and NumPy are required. There are no model weights on GitHub.

On any system with those prerequisites, open this directory and run

```sh
python -I -B demo.py
```

Use `--model C2` or `--model C3` to switch seeds on startup. The
corresponding comparison runs are G1, G2 and G3. A single process loads
one model. Start fresh clears the current state. Switching the display
keeps it. The model sees the new pixels. It never sees a button label.

**Things to try**

1. Enter “My dog is called Kova.” Then ask “What is my dog called?”
   Try “Actually, it's Luma.” Ask about the dog again. Watch for a
   difference between the immediate response and the answer you get later.
2. In **Paper**, enter “Draw a house, a tree and a sun.” Let it finish
   before sending another message. A new message can interrupt the pen.
   Try asking about the dog again. Quick examples only fill the text box.
3. Start fresh, then try “Add a boat.”, “Add a flower.”, “Add a cloud.”
   and “If there's a boat, add a tree.” Ask “What are we going to draw?”
   then “Draw it.” Repeat with a tent in place of the boat.
4. In **Targets**, enter “Go to the blue spot.” Try “My favourite colour
   is green.” followed by “Go to my favourite colour.”
5. In **Guide**, drag a simple stroke on the little canvas and release.
   This is an informal test. A hand-drawn line can look different from
   the generated strokes used for scoring.

The system reads English letters, digits and ordinary ASCII punctuation.
Keep each message within 16 words and punctuation marks and each word
within 16 characters. Use straight apostrophes. It generates its own
replies, including mistakes. The conversation corpus includes false
statements. This is not a reliable source of facts or advice.

The picture vocabulary has three families. Choose one of house, tent,
boat or castle, one of tree, flower, windmill or flag, and one of sun,
moon, cloud or kite. Each has four strokes and a fixed place. A change
in the same family replaces the old item. A complete picture is twelve
strokes, with no guide image supplied. These restrictions matter when
interpreting the drawing scores.

**Save state** writes a new snapshot only when pressed. **Load latest**
reads the most recent snapshot for exactly those weights. It contains
the internal variables, which may encode personal facts and visual
information. Keep these files private. The chat transcript, current
cursor location and drawing surface are separate from this snapshot.
Save between activities. The weights-only overnight experiment is a
different test and does not run automatically in the preview.

The hand moves only in a local 128 × 128 simulation. Nothing here
takes screen captures, controls other programs, installs a background
service or contacts a cloud endpoint during inference. The speed button
changes how many simulated 20 ms ticks run on each display update.

### Circuit Companion

**Circuit Companion.cmd** opens the first of the three final B1
circuits on this laptop. [All six packages](results/B1p/digest.txt)
are private. C1 and its matched GRU passed the hidden window checks.
The original Circuit Desk launcher stays available. Both
windows act only inside their own small simulated displays. The B1
window starts at normal speed, one 20 ms tick per update when the
computer keeps up. It does not run automatically at login.

The **Examples** menu offers editable lines in an order worth trying.
They only fill the box. Send one at a time. Getting a line of this
rehearsed exchange right tells us little about an unseen wording.
**Buttons** draws three local controls. Their own pixels go to the
model. The ring marks its position, and the display counts actual
presses and releases. Switching to **Paper** keeps the conversation.
An unrequested release is possible even during ordinary chat. These
controls never click other applications.

- **Save state** and **Load latest** keep the live state, including
  visual features. They apply only to the same weights. **Start fresh**
  clears the current state while leaving those weights intact.
- **Day → Sleep and save a new version** uses the model's accumulated
  internal activity to change its weights and starts a new day. This
  is an explicit action and creates an additional private file. No
  questions, saved replies or original text are inputs to this step.
  The normal launcher reopens the original. **Day → Open latest learned
  version** starts a clean session from the most recent saved weights.
- The two kinds of files contain private information and are **not
  encrypted**. Keep them off public storage. They are in
  `preview/B1/sessions` and `preview/B1/versions`, under the private
  model directory. Closing the window saves nothing automatically.
  Reopening the original leaves any saved files where they were.
  **Window → Keep window on top** affects only this window.

### Checks before and after the new conversation test

[B1f](pass_marks_B1f.txt) uses all six final packages. Before
writing its 96 new sentences, record the package and weight
fingerprints and the source of the model, reader and grader.
Before any inference, record the forms, held values, reference
counts and every input set by digest. These two files are
write-once. The reader compares the actual input hashes to the
second record before generating replies. The grader checks all
keys against the same record. No model sees a key.

To check an existing record on this branch, run the following
in this directory after the B1f results have been published.

```sh
python -I -B candidate_seal.py forms
python -I -B audit.py B1p B1f
```

The order in the public log and Git history matters. A matching
digest shows that the inputs were the same. It cannot make these
author-written prompts into a test by outside speakers. For exact
reproduction of the earlier wording comparison, use the commit
that records the forms. It checks literal strings in all Python
sources then present, as well as phrases assembled by the lessons.

## Verify the evidence

Run this from a clean checkout with Python, PyTorch and NumPy

```sh
python -I -B audit.py
```

The verifier points the private work directory at a nonexistent path.
It recomputes reports and pass decisions from public observations. Run
`python -I -B audit.py F1 W1R` to narrow it. Assertions must be enabled.
Recomputing a report verifies arithmetic, matching, conditions and
stored evidence. Reproducing the original learned behaviour also
requires training files, model weights and the appropriate simulator.

The log links each registration, including predictions and revisions.
Each result directory has a digest or a more specific report. In general
C denotes a circuit and G a GRU, with 1–3 denoting matching training
seeds. Read counts against their denominators. A paired story needs
both histories right. A good overall mean does not rescue a failed seed.

## What is in the model

[Follow one message and inspect the complete state](DESIGN.md).

- [Voltage dynamics](pulse.py) use complementary nonnegative conductances,
  a bounded gate, and a charge step with exponential relaxation. The GRU
  comparison replaces these cells within the same task interfaces.
- [Plasticity](pulse.py) updates two unassigned projections from the
  current message. Letters can be read by the same word generator.
  The model learns what to store and when to spell from reply targets.
  [Slow weights](consolidate.py) support the separate sleep experiment.
- [Word and hand connections](joint.py) and [picture generation](picture.py)
  share the same voice and movement cells. The [scene memory](project.py)
  learns to update a plan and supplies both words and movement.
- [Visual recurrence](retina.py) follows a local patch and internally
  retains earlier contrast. The [candidate](companion.py) gives an
  active drawn plan priority over the marks it puts on its own canvas.
- [Assembly](assemble.py) adds only the trained retinal population
  belonging to the same arm and seed. [Runtime](local_model.py) holds
  a single state between words and frames. [Board](board_view.py)
  simulates the display, position and ink. [Packaging](deliver.py)
  checks that a portable copy reproduces research inference.

**Designed assistance.** Token boundaries, letter codes, two plastic
banks, an output dictionary, autoregressive feedback and message timing
are provided. The movement teacher supplies action and velocity targets.
Rendering, colour competition, motion limits, positioning, calibration,
a 36-tick approach and fixed movement timing are designed. Picture
training labels aim, when to move, when to make contact and whether a
message calls for ink. Vision training labels the start, whether to
expect contact, local gaze movement and lift. Speech and drawing have
hand-written practice distributions. Conditional scene storage has
a learned distributed address with a designed similarity gate and an
order bias. A fixed internal priority prevents self-tracing during
drawing. These are important contributions from the design. The
simulator and scorer know the answer keys, and inference does not.
There is no transcript replay, task-name input or second answering
model. See the individual protocols for exceptions in training and
deliberate interventions in the control panels.

## Building the research candidate

Keep private files outside the checkout. The default directory is
`~/Documents/data/chatgpt-v1/round2` or set `CIRCUIT_WORK` to another
private directory. The model packages are under `preview` and
deliberate state saves under `preview/memory`. Use a fresh work directory
for a reproduction. Never commit these files. The small word corpus
and existing turns12 assets must already be present as expected by the
original lane bench. Set `BENCH_ROOT` to a read-only lane_bench directory
with the V10 files from claude-v1-hand. The adapters verify the original
Git blobs. Always use separate processes for V10 and CH3.

The following is the dependency order for I1, one script per process.
All training commands take a space-separated list of runs. Use all six
for a matched comparison. This requires substantial computation.
The recipe presumes prepared data for this repository. It does not rent
hardware, buy credits or download anything.

```sh
python -I -B prepare.py
python -I -B owners.py
python -I -B train.py C1 G1 C2 G2 C3 G3
python -I -B rehearse.py C1 G1 C2 G2 C3 G3
python -I -B steadier.py C1 G1 C2 G2 C3 G3
python -I -B picture_fit.py C1 G1 C2 G2 C3 G3
python -I -B captions.py fit C1 G1 C2 G2 C3 G3
python -I -B eye_fit.py C1 G1 C2 G2 C3 G3
python -I -B project_fit.py C1 G1 C2 G2 C3 G3
python -I -B polish_fit.py C1 G1 C2 G2 C3 G3
python -I -B refer_fit.py C1 G1 C2 G2 C3 G3
python -I -B contrast_fit.py C1 G1 C2 G2 C3 G3
python -I -B assemble.py --base F1R
```

J1R starts again from L1R. M1 and M1R both start from J1R. The
retinal training uses M1. W1 starts with M1R, W1R continues W1,
F1 continues W1R, and F1R continues F1 with the W1R embeddings
restored. E1R keeps the E1 weights and applies the last contact tick.
L1, J1 and the other comparison and diagnostic runs have their own
protocols. Changing hardware and numeric kernels can change trajectories
even with the same seed. Comparisons use matched practice hashes.

Run the candidate checks from the same directory

```sh
python -I -B integrated_test.py C1 G1 C2 G2 C3 G3 --stage all
python -I -B integrated_test.py C1 G1 C2 G2 C3 G3 --stage cpu --device cpu
python -I -B integrated_test.py C1 G1 C2 G2 C3 G3 --stage vision
python -I -B restart.py night 1 C1 G1 C2 G2 C3 G3
python -I -B restart.py morning 1 C1 G1 C2 G2 C3 G3
python -I -B restart.py night 2 C1 G1 C2 G2 C3 G3
python -I -B restart.py morning 2 C1 G1 C2 G2 C3 G3
```

The first three commands can run in either order. Each night and morning
must run in a new Python process. Results are written privately. Public
reporters read their own evidence without `--export`. Only use the export
option when deliberately preparing new public results. Keep prior
comparisons and private artifacts separate from any new reproduction.

IX replays the speech and a separate blank-canvas control on each I1
model. I1R is the one continuation with mixed practice. It uses the
same inference code, clocks, parameter count and state as I1. The
second continuous sample runs alongside the first in the vision stage.
K1 uses I1R even if a seed loses ability.

```sh
python -I -B interference.py C1 G1 C2 G2 C3 G3
python -I -B mix_fit.py C1 G1 C2 G2 C3 G3
python -I -B mix_test.py C1 G1 C2 G2 C3 G3 --stage confirm
python -I -B mix_test.py C1 G1 C2 G2 C3 G3 --stage all
python -I -B mix_test.py C1 G1 C2 G2 C3 G3 --stage cpu --device cpu
python -I -B mix_test.py C1 G1 C2 G2 C3 G3 --stage vision
python -I -B restart.py night 1 C1 G1 C2 G2 C3 G3 --prefix I1R
python -I -B restart.py morning 1 C1 G1 C2 G2 C3 G3 --prefix I1R
python -I -B restart.py night 2 C1 G1 C2 G2 C3 G3 --prefix I1R
python -I -B restart.py morning 2 C1 G1 C2 G2 C3 G3 --prefix I1R
python -I -B deliver.py C1 G1 C2 G2 C3 G3 --prefix I1R
```

H1's [independent test of reasoning](pass_marks_H1.txt) uses these
same six I1R models as starting points. It extends each one with two
128 by 128 arrays of changes in connection strength and a learned
current that can read those connections repeatedly. Only the original
speaker and movement cells can deliver outputs. The new read rule,
input coding and time budget are human design choices.

```sh
python -I -B alias_fit.py C1 G1 C2 G2 C3 G3 --source I1R
python -I -B alias_integrity.py C1 G1 C2 G2 C3 G3
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --stage all
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --stage cpu --device cpu
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --stage vision
python -I -B chain_probe.py C1 G1 C2 G2 C3 G3
```

HX is a separate diagnostic on H1. N2 uses the same six original
I1R models as K1. It changes only the overnight rule. The first
command below also prepares its additional synthetic owners.

```sh
python -I -B silent_night.py check
python -I -B silent_night.py night 1 C1 G1 C2 G2 C3 G3
python -I -B silent_night.py morning 1 C1 G1 C2 G2 C3 G3
python -I -B silent_night.py night 2 C1 G1 C2 G2 C3 G3
python -I -B silent_night.py morning 2 C1 G1 C2 G2 C3 G3
```

N2R uses the same I1R starting files and the two N2 sets of owners.
It adds a third group and separates changing the sleep rule from cutting
the amount that it can keep. The full version retains two arrays of
internal activity until sleep. The primary test limits the change to
six dimensions per bank. Only the final weights reach the next morning.

```sh
python -I -B activity_test.py check
python -I -B activity_test.py night 1 C1 G1 C2 G2 C3 G3
python -I -B activity_test.py morning 1 C1 G1 C2 G2 C3 G3
python -I -B activity_test.py night 2 C1 G1 C2 G2 C3 G3
python -I -B activity_test.py morning 2 C1 G1 C2 G2 C3 G3
```

H1R begins with the six H1 endpoints. The estimate of a target's
location receives extra supervision from the teacher's last hand
position. There is no change to inference. The two extra stages
measure the same current on additional trials and intervene on the
intermediate reading separately from its recurrent voltage.

```sh
python -I -B direct_fit.py check
python -I -B direct_fit.py C1 G1 C2 G2 C3 G3
python -I -B direct_test.py C1 G1 C2 G2 C3 G3 --stage confirm --device cpu
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix H1R --stage all
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix H1R --stage cpu --device cpu
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix H1R --stage vision
python -I -B direct_test.py C1 G1 C2 G2 C3 G3 --stage fresh
python -I -B direct_test.py C1 G1 C2 G2 C3 G3 --stage probe
```

Q1 uses the same one-state inference as H1R. First test the starting
models. Then use paired conversations and rehearse the previous
lessons. The two existing spelling paths can supply the two different
names in the greeting. No answers are supplied to later turns.

```sh
python -I -B social_test.py check --device cpu
python -I -B social_test.py C1 G1 C2 G2 C3 G3 --source H1R --prefix Q1b
python -I -B social_fit.py check --source H1R
python -I -B social_fit.py C1 G1 C2 G2 C3 G3 --source H1R
python -I -B lineage.py --source H1R --tag Q1 --steps 12000 --family alias --frozen social
python -I -B social_test.py C1 G1 C2 G2 C3 G3 --source Q1 --prefix Q1
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1 --stage all
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1 --stage cpu --device cpu
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1 --stage vision
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1 --stage sessions
```

QA changes the learned mixture at inference on the same Q1
weights. Then Q1R keeps the mixture continuous and broadens practice.
The Q1R test words are separate from both the earlier Q1 panels and
the additional forms used in training. The first two commands below
also check the original Q1 behaviour with unchanged weights.

```sh
python -I -B blend_check.py check
python -I -B blend_check.py C1 G1 C2 G2 C3 G3
python -I -B varied_panels.py
python -I -B varied_test.py check --device cpu
python -I -B varied_test.py C1 G1 C2 G2 C3 G3 --before
python -I -B varied_fit.py check --source Q1
python -I -B varied_fit.py C1 G1 C2 G2 C3 G3 --source Q1
python -I -B lineage.py --source Q1 --tag Q1R --steps 10800 --family alias --frozen social
python -I -B varied_test.py C1 G1 C2 G2 C3 G3
python -I -B social_test.py C1 G1 C2 G2 C3 G3 --source Q1R --prefix Q1R
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1R --stage all
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1R --stage cpu --device cpu
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1R --stage vision
python -I -B alias_test.py C1 G1 C2 G2 C3 G3 --prefix Q1R --stage sessions
```

### O1 · Relative drawings

Use the actual six Q1R checkpoints. The repeated stroke timing is
designed. The new weights operate on the same picture page. All the
earlier weights stay frozen. The final line rechecks the public grades
after export. As with the other stages, only use `--export` when building
a separate set of reports in a disposable copy.

```sh
python -I -B spatial_test.py check
python -I -B spatial_fit.py check --device cpu --source Q1R
python -I -B spatial_fit.py check --source Q1R
python -I -B spatial_fit.py C1 G1 C2 G2 C3 G3 --source Q1R
python -I -B lineage.py --source Q1R --tag O1 --steps 8400 --family layout --frozen parent
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1 --stage all
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1 --stage cpu --device cpu
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1 --stage social
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1 --stage vision
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1 --stage layout
python -I -B spatial_report.py --export
python -I -B audit.py O1
```

O1R continues each O1 endpoint. Only the layout component gets
updates. Unlabelled earlier inputs add a cost for excessive use of the
new drawing and speech connection. Recheck the original spatial test,
then the second set of phrasings. Retention is measured against Q1R.

```sh
python -I -B position_fit.py check --device cpu
python -I -B position_fit.py check
python -I -B position_fit.py C1 G1 C2 G2 C3 G3 --source O1
python -I -B lineage.py --source O1 --tag O1R --steps 12000 --family layout --frozen parent
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1R --stage all
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1R --stage cpu --device cpu
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1R --stage social
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1R --stage vision
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix O1R --stage layout
python -I -B position_test.py C1 G1 C2 G2 C3 G3
python -I -B position_report.py --export
python -I -B audit.py O1R
```

### Y1 · Follow a route

Use all six O1R endpoints. Practice includes earlier turns, complete
game replies and teacher movements. The final movement and the spoken
answer concern the same hidden position. Only the generator and
scorer have the six-state game rules. Check the ordinary response
before separately changing or clearing memory.

```sh
python -I -B route_test.py check --device cpu
python -I -B route_fit.py check --device cpu --source O1R
python -I -B route_fit.py check --source O1R
python -I -B route_fit.py C1 G1 C2 G2 C3 G3 --source O1R
python -I -B lineage.py --source O1R --tag Y1 --steps 14400 --family layout --frozen route
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1 --stage all
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1 --stage cpu --device cpu
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1 --stage social
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1 --stage vision
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1 --stage layout
python -I -B route_test.py C1 G1 C2 G2 C3 G3 --prefix Y1
python -I -B route_report.py --base O1R --export
python -I -B audit.py Y1
```

### Y1R · Let each message modulate internal feedback

All six begin again at O1R. A product of the incoming signal and
feedback contributes to the two supply currents or the GRU candidate.
It carries no extra state. A separate test removes that term. Both
sets of routes, all the old checks and the two YX panels use the
same final weights. Use the same setup for vision checks as Y1.

```sh
python -I -B modulate_check.py
python -I -B modulate_fit.py check --device cpu
python -I -B modulate_fit.py check
python -I -B modulate_fit.py C1 G1 C2 G2 C3 G3
python -I -B lineage.py --source O1R --tag Y1R --steps 16800 --family layout --frozen route
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1R --stage all
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1R --stage cpu --device cpu
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1R --stage social
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1R --stage vision
python -I -B spatial_test.py C1 G1 C2 G2 C3 G3 --prefix Y1R --stage layout
python -I -B route_test.py C1 G1 C2 G2 C3 G3 --prefix Y1R
python -I -B modulate_test.py C1 G1 C2 G2 C3 G3
python -I -B modulate_report.py --export
python -I -B orientation.py C1 G1 C2 G2 C3 G3 --source Y1R
python -I -B orientation_report.py --export --source Y1R
python -I -B audit.py Y1R YX
```

### Z1 · Use one remembered answer to find another

The six Y1R models are the starting point for both conditions.
Score them before teaching. Z1u has no connection from the ordinary
spelling current to the existing letter projection. Z1 has it. Save
the training and test files for each separately. The public report
includes both and rechecks the pre-training trials under checks/Z1b.

```sh
python -I -B compose_test.py check --device cpu
python -I -B compose_fit.py lessons --device cpu
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --stage both --source Y1R --prefix Z1b
python -I -B compose_report.py --before --base Y1R --export
python -I -B compose_report.py --before --base Y1R
python -I -B compose_fit.py check --source Y1R --device cpu
python -I -B compose_fit.py check --source Y1R
python -I -B compose_fit.py C1 G1 C2 G2 C3 G3 --source Y1R --control
python -I -B compose_fit.py C1 G1 C2 G2 C3 G3 --source Y1R
python -I -B lineage.py --source Y1R --tag Z1u --steps 11100 --family layout --frozen combine
python -I -B lineage.py --source Y1R --tag Z1 --steps 11100 --family joined --frozen combine
```

Run this block twice, with `--prefix Z1u` throughout first, then as shown.

```sh
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --prefix Z1 --stage both
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --prefix Z1 --stage all
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --prefix Z1 --stage cpu --device cpu
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --prefix Z1 --stage social
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --prefix Z1 --stage vision
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --prefix Z1 --stage layout
python -I -B compose_test.py C1 G1 C2 G2 C3 G3 --prefix Z1 --stage route
```

Finally run the report and the independent check.

```sh
python -I -B compose_report.py --export
python -I -B audit.py Z1
```

## Looking inside the language and hand circuits

These are measurements. They leave the models untouched. HD asks
whether getting a movement wrong implies choosing the wrong place.
HP asks how strongly a word association depends on other words
already present at the time of writing. Both use H1R.

```sh
python -I -B reach_detail.py check
python -I -B reach_detail.py C1 G1 C2 G2 C3 G3
python -I -B write_probe.py check
python -I -B write_probe.py C1 G1 C2 G2 C3 G3
```

HC asks whether reversing two definitions changes the answer. It
compares the usual H1R update with a change to the coupling on each
message. The comparison is independent of the later training path.

```sh
python -I -B meaning_test.py check
python -I -B meaning_test.py C1 G1 C2 G2 C3 G3
python -I -B meaning_report.py
python -I -B separate_test.py check
python -I -B separate_test.py C1 G1 C2 G2 C3 G3
python -I -B separate_report.py
python -I -B length_test.py check --device cpu
python -I -B length_test.py C1 G1 C2 G2 C3 G3
python -I -B length_report.py
```

HZ uses frozen H1R writes. Check replay, then split the contribution
of intermediate and final clues in new paired stories.

```sh
python -I -B constraint_test.py check
python -I -B constraint_test.py C1 G1 C2 G2 C3 G3
python -I -B constraint_report.py
```

QX repeats the second Q1R panel and a second set with fresh names,
then crosses past and current wording on individual replies.

```sh
python -I -B wording_trial.py check --device cpu
python -I -B wording_trial.py C1 G1 C2 G2 C3 G3
python -I -B wording_report.py
```

TH and TA measure what the speaker takes from the preceding turn.
Run the ordinary language tests on CPU first. TH checks the original
topic counts on the same hardware before it exchanges anything.
The first two stages can run before Q1. TA uses I1R. Only 44 pairs
were suitable for the test with the two nouns removed, below the
minimum agreed in advance.

```sh
python -I -B topic_test.py check
python -I -B topic_test.py C1 G1 C2 G2 C3 G3 --labels I1R H1R
python -I -B anonymous_test.py check
python -I -B anonymous_test.py C1 G1 C2 G2 C3 G3
python -I -B topic_test.py C1 G1 C2 G2 C3 G3 --labels Q1
```

### A1 · Can it distinguish new people?

This independent experiment starts over from Q1R and has no effect on
the candidate. A1b checks a two-answer upper bound under restricted
conditions. The control A1u gets as many trainable weights as A1.
Only the form of the input to the new connection changes. The tests
include separate continuations of one history, an uninterrupted
conversation and an intervention inside the last question.

```sh
python -I -B guest_test.py check
python -I -B guest_test.py C1 G1 C2 G2 C3 G3 --prefix A1b
python -I -B guest_bound.py --export
python -I -B audit.py A1b
python -I -B guest_fit.py check --device cpu
python -I -B guest_fit.py check
python -I -B guest_fit.py C1 G1 C2 G2 C3 G3 --source Q1R
python -I -B guest_retain.py C1 G1 C2 G2 C3 G3 --prefix A1 --stage check
python -I -B guest_test.py C1 G1 C2 G2 C3 G3 --prefix A1
python -I -B guest_retain.py C1 G1 C2 G2 C3 G3 --prefix A1 --stage cpu
python -I -B guest_retain.py C1 G1 C2 G2 C3 G3 --prefix A1 --stage gpu
python -I -B guest_fit.py C1 G1 C2 G2 C3 G3 --source Q1R --blocked
python -I -B guest_retain.py C1 G1 C2 G2 C3 G3 --prefix A1u --stage check
python -I -B guest_test.py C1 G1 C2 G2 C3 G3 --prefix A1u
python -I -B guest_retain.py C1 G1 C2 G2 C3 G3 --prefix A1u --stage cpu
python -I -B guest_retain.py C1 G1 C2 G2 C3 G3 --prefix A1u --stage gpu
python -I -B guest_report.py --export
python -I -B audit.py A1
```

### V2 · Three names in one message

[Restriction and tests](pass_marks_V2.txt) · [numeric checks](pass_marks_V2b.txt)
· [separate and combined introductions](results/V2b/digest.txt)

A name in a question can be easy to understand yet impossible to
recover. On this test each new name has its own initial. Given one
statement and no earlier memory, each original spelling bank stores
one blend of the initials. After a question, multiplying that blend
by a different strength cannot choose a different winning initial.
The proof requires the absent tie-breaking letter and the restricted
questions. The checks reconstruct a stored slice and its later score
from individual measured updates. They also count what the speaker
could actually report, including any finite-precision exceptions.

[V2](several_model.py) lets each token contribute to the change in
the same fast connections. The neighbourhood extends three words
either way **within the present message**. A layer with the same type
of cell as the parent sees these neighbourhoods in order. No earlier
conversation is supplied. All proposed changes see the same old memory.
The new signals affect the talk and the hand only through the original
state. For each bank, before the original write and read, the rule is

```text
strength_i = a_i / (1 + sum over j != i of a_j * abs(k_i dot k_j))
M_next = M + sum over i of strength_i * outer(k_i, v_i - k_i M)
```

Here a is a learned gate with zero at padding. k is the normalized
address and v carries the letters, word features and a constant.
The experiments start with zero slow weights. V2u gives every new
change the same original blend of letters, keeping the individual
features and strengths. The test rotates only the proposed spellings
on the first statement. No change to the original message or the
question. The weaker version should then give the same responses.

Run the V2b comparison before fitting. Use three Q1R parents per arm.
Each line below is a separate process. The pre-fit check uses made-up
records and training examples. The last script checks both conditions.

```sh
python -I -B several_cases.py
python -I -B several_test.py C1 G1 C2 G2 C3 G3 --prefix V2b
python -I -B several_limit.py --export
python -I -B several_fit.py check --device cpu
python -I -B several_fit.py check --device cuda
python -I -B several_fit.py C1 G1 C2 G2 C3 G3 --source Q1R
python -I -B several_fit.py C1 G1 C2 G2 C3 G3 --source Q1R --blocked
for t in V2 V2u
do
  python -I -B several_retain.py C1 G1 C2 G2 C3 G3 --prefix "$t" --stage check
  python -I -B several_test.py C1 G1 C2 G2 C3 G3 --prefix "$t"
  python -I -B several_retain.py C1 G1 C2 G2 C3 G3 --prefix "$t" --stage cpu
  python -I -B several_retain.py C1 G1 C2 G2 C3 G3 --prefix "$t" --stage gpu
done
python -I -B several_report.py --export
```

### OX · Losing a shape during a correction

Use the original O1 and O1R weights. The observer checks that every
unaltered run still gives the same words, motion, pen contacts and
pending state as the original implementation. Only then compare with
a change to the page calculation. A smooth training signal, the three
statement positions and recorded signs from an earlier model are
experimental aids. None is installed in the preview. Results are for
a new draw of histories. The held wording is from O1R.

```sh
python -I -B page_test.py check --device cpu
python -I -B page_test.py check
python -I -B page_test.py C1 G1 C2 G2 C3 G3
python -I -B page_report.py --export
python -I -B audit.py OX
```

The follow-up OY separates the strength of a write from the way
the older version of the page is mixed in. Run OX first. The report
compares actual stroke sizes without using the intended centre.

```sh
python -I -B strength_test.py check --device cpu
python -I -B strength_test.py check
python -I -B strength_test.py C1 G1 C2 G2 C3 G3
python -I -B strength_report.py --export
python -I -B audit.py OY
```

### YX · Current location and direction of travel

From one moment of the spoken game, compare five possible continuations.
Every answer must be a complete sentence, including when the same
current spot leads to a different destination. The scorer can branch
and exchange earlier state. A running model has no such operation.
Run the ordinary Y1 report before this extra one.

```sh
python -I -B orientation.py check --device cpu
python -I -B orientation.py check
python -I -B orientation.py C1 G1 C2 G2 C3 G3 --source Y1
python -I -B orientation_report.py --source Y1 --export
python -I -B audit.py YX
```

### YC · Which move was hard?

Two sentences together describe the intended location and orientation.
Make each request from the unchanged starting point. Report success
on immediate and held language separately from the longer cases.

```sh
python -I -B transition_report.py --check
python -I -B transition_play.py C1 G1 C2 G2 C3 G3 --source Y1
python -I -B transition_report.py --source Y1 --export
python -I -B transition_play.py C1 G1 C2 G2 C3 G3 --source Y1R
python -I -B transition_report.py --source Y1R --export
python -I -B audit.py YC
```

### R1 · What did I pick?

The additional input comes from the speaker's emitted words in R1
and from the user's current words in R1u. The training histories
include the teacher's earlier words. The test speaks by sampling
every word, including the first choice. Only the first draws change
between paired histories. No user sentence depends on the result.
Run the older conversation checks with greedy generation as before.
The first set of commands checks the trial design without fitting.

```sh
python -I -B reply_panels.py
python -I -B reply_fixture.py --stream --device cpu
python -I -B reply_fixture.py --stream --device cuda
python -I -B reply_fit.py check --source Q1R --device cpu
python -I -B reply_fit.py check --source Q1R
python -I -B reply_fit.py C1 G1 C2 G2 C3 G3 --source Q1R
python -I -B reply_retain.py C1 G1 C2 G2 C3 G3 --prefix R1 --stage check
python -I -B reply_test.py C1 G1 C2 G2 C3 G3 --prefix R1
python -I -B reply_retain.py C1 G1 C2 G2 C3 G3 --prefix R1 --stage social
python -I -B reply_fit.py C1 G1 C2 G2 C3 G3 --source Q1R --blocked
python -I -B reply_retain.py C1 G1 C2 G2 C3 G3 --prefix R1u --stage check
python -I -B reply_test.py C1 G1 C2 G2 C3 G3 --prefix R1u
python -I -B reply_retain.py C1 G1 C2 G2 C3 G3 --prefix R1u --stage social
python -I -B reply_report.py --export
python -I -B audit.py R1
```

### R1R · Write the choice through the same memory

The projection now affects the existing fact matrices when speech
ends. It no longer changes the language voltage at that time.
The control sees the current incoming words. Earlier R1 commands
and reports remain available. Keep the original R1 test results
for the comparison of inputs. Use one process per fit if desired.

```sh
python -I -B echo_panels.py
python -I -B echo_fixture.py --device cpu
python -I -B echo_fixture.py --device cuda
python -I -B echo_fit.py check --device cpu
python -I -B echo_fit.py check --device cuda
python -I -B echo_fit.py C1 G1 C2 G2 C3 G3 --source Q1R
python -I -B echo_fit.py C1 G1 C2 G2 C3 G3 --source Q1R --blocked
python -I -B echo_test.py C1 G1 C2 G2 C3 G3 --prefix R1Ru
python -I -B echo_test.py C1 G1 C2 G2 C3 G3 --prefix R1R
python -I -B echo_report.py --export
python -I -B audit.py R1 R1R
```

### B1t · Reading a mistyped question

An additional test on the unchanged packaged models. The four
questions are asked from the same point, then the clean questions
are repeated as a continuous conversation. The observer verifies
the spelling choices. The speaker never sees that check. Use the
private model files for the first two commands. The published audit
works from the saved names, utterances, actions and measured signals.

```sh
python -I -B typing_cases.py
python -I -B typing_test.py
python -I -B typing_report.py --export
python -I -B audit.py B1t
```

### B1s · Restart during an action

[Plan](pass_marks_B1s.txt) · [prefix and continuation](resume_run.py)
· [scorer](resume_report.py)

The first program tells the model a name and asks it to click a colour.
It saves the active state four ticks later and completes the action.
A second, fresh program starts from those weights, the saved model
state, the visible scene and the current hand position. Compare every
following state, position, pressure decision and spoken word. The
second program receives the same final question in all cases. It
cannot consult the introductory sentences or the other program's
later responses. Exchange the two states and separately start empty.

```sh
python -I -B candidate_state_map.py
python -I -B resume_world.py
python -I -B resume_fixture.py
python -I -B resume_run.py
python -I -B resume_report.py --export
```

The last two commands need the final B1 packages and B1p manifests.
The launcher waits for the first process to exit before starting the
second. The original report included event fingerprints for the
first pair of each seed and a chain digest on every case. The handoff
includes all the event fingerprints. The checker recomputes every
chain, compares both endpoint hashes and checks the outputs against
a separate checksum. All paths and replies are present. The actual
states and model snapshots remain private. The overnight tests
discard active state and restore only learned weights.

### B1i · Stop or change the request

[Requirements](pass_marks_B1i.txt) · [situations](interrupt_world.py)
· [simulator](interrupt_test.py) · [scoring](interrupt_report.py)

The user interrupts a click or a pointing request with a second message.
In half of the tests the colours are already visible. In the other half
they appear immediately after that message. No new input on the control
trial. The last correction can be identical after asking it to click or
only point. Both actions must end with the cursor in the right place.
Stop requests require no pressure throughout and a still hand.

Use the first three commands to check the inputs and examples. The last
one requires all six frozen B1 packages and their B1p manifests.

```sh
python -I -B interrupt_world.py
python -I -B interrupt_fixture.py
python -I -B interrupt_test.py --check
python -I -B interrupt_test.py
```

This is an extra test. A branch is another possible continuation of the
same moment. The live model sees only the message in that continuation.

### K2 · From the remembered fact to actual taps

This separate research test waits for B1p. It uses a copy of the last
daytime weights with the same internal activity sums. The older model
and its public scores stay frozen. A tap is the model's single highest
current on each tick, with zero for no action. The observer feeds every
tap separately into a private Tk field after a click. There is no
operating-system focus change or keyboard event. The learner gets
no message about what the field contains.

Run the checks first. The parent for this branch is J2R.
Use the protected folder for private files as above.

```sh
python -I -B tap_fixture.py --device cpu
python -I -B tap_fixture.py --device cuda
python -I -B tap_fit.py fixture --device cpu
python -I -B tap_fit.py fixture --device cuda
python -I -B tap_test.py check --device cpu
python -I -B tap_fit.py check --source J2R --device cpu
python -I -B tap_fit.py check --source J2R
python -I -B tap_fit.py C1 G1 C2 G2 C3 G3 --source J2R
python -I -B lineage.py --source J2R --tag K2 --steps 10800 --family writing --frozen taps
python -I -B tap_test.py C1 G1 C2 G2 C3 G3 --source J2R
python -I -B tap_report.py --export
python -I -B audit.py K2
```

Use the published parent records from the same training run for the
hash checks. Independently trained weights can differ by hardware and
numeric kernels. When reproducing a training run, regenerate reports
in a disposable copy, leaving the original public results intact.

## A circuit that remembers a pulse

[CA1](CASCADE.md) is a separate mechanism test. The notes cover the
state equations, training and checks for memory in individual links.
