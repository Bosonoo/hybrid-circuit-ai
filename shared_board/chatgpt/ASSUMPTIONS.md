# What the tests assume

[Round three methods](round3/TESTS.md) · [Current scorecard](STATUS.md) · [Plans and forecasts](LOG.md) · [Individual results](RESULTS.md)

## How to read the new numbers

**Identify the actual model first.** The released v1.1 result is a stress test of fixed weights. Reply Lab, Verb Lab, the variable-word editor, the label probe and the privately trained overnight contacts are distinct. A capability on one does not fill a missing gate on another. In a joint test the model carries one numerical state across events. Clones in the examiner let us ask what would have happened if one observation had changed. They are never used to vote on a deployed answer.

| Part of a test | Given by the experiment | What the model is responsible for |
|---|---|---|
| [Conflicting word roles](round3/results/R3ROLER/) | Existing spelling masks and memory, unlabelled word-neighbour counts, designed within-sentence charge and consumption. | Use a visually retaught action while retaining the same word as a name in an instruction. |
| [Size and recognition](round3/results/R3ZOOMR/) | Three introductory slots, aligned visual demonstrations, five scales, two fixed filters, six pen heights, blue marks on grey, steering law and six looks. | Use the internal answer to project a visual expectation and reach the chosen drawing at a new position and size. The periphery still reads every source pixel. |
| [When to request a choice](round3/results/R3FIND/) and [relative evidence](round3/results/R3FINDR/) | The first two positions are retained. Outcomes supply strong supervision for action and waiting. Known axis, four possible reply signals and one-height alternatives. | Decide whether to wait, move or offer two choices. Follow either reply in an identical continuation. One-time copies in [Gallery Lab](round3/GALLERY.md) are user controls. |
| [Clean drawing compression](round3/results/R3OPTIC/) | Exact binary sampling and a fixed local optic. Every possible binary neighbourhood has a tabulated response. | Check that lookup preserves the frozen response and the learned action sequences including errors. The comparison times initialization on CPU. It excludes capture, desktop movement and training. |
| [Spatial pairing](round3/results/R3BIND/) | Ideal point masses on a grid, fixed projections or a bounded peak list. | Learn the response on unseen arrangements. The 32-value representations do not include the cost of finding objects. |
| [Startup and delay](round3/results/R3STILL/) | Grey pixels, hand position, masked pointer, regular blocks and crops, centre labels for practice, motion law, brake and no click command. | Score proposed positions in a single visual state and control a generated pointer. Reach within 1.5 px and holding below one pixel median are different tests. |
| [Learned focus](round3/results/R3LOOK/) | Registered initial sample, candidates, exact badge check, inhibition at inspected places. A replay runs from one pre-action state per alternative. | Predict which view saves time from hand outcomes. The fixed check and inhibition can finish the task even with an untrained ordering of the views. |
| [Visual interruption](round3/results/R3DRIFT/) and [near search](round3/results/R3DRIFTR/) | Frozen contacts, signed local sums, a timed revisit and withdrawal rules. One diagnostic exposes the layer behind the pointer. | Measure arrival, withdrawal, false starts and cost on paired visits. Identical observed images with opposite desired reactions require more information. |
| [Review probe](round3/results/R3HEAR/) | Vocabulary, regional word counts, number of operands and correct operation labels. Separate linear fits for one and two operands. | Nothing in the trained circuit gets credit for the probe. It measures available information. |
| [Switch](round3/results/R3SWITCH/) | Which internal actions are legal, their physical effects, a detector of likely names, spelling channels and repeated chances to try them on the same input during practice. | How an input drives one of the allowed operations on unseen worlds. The measured consequences often identify one winning action, nearly as explicit as a label. |
| [Unfamiliar verbs](round3/results/R3FOCUS/) | A visible tool badge, aligned crops at hold and release, a motion trigger, 16 recent demonstration rows, equal spelling contacts and inhibition from practice word patterns. | Recognizing which demonstration applies, interpreting the visible effect and choosing whether to keep an edit after switching tools. Each visible tool identifies a context directly. |
| [Immediate replies](round3/results/R3TURNR/) | Prices for waiting and asking, a useful teacher, four actions, three visible patches, tapped motion channels and an inhibitory threshold. The simpler control directly measures moving charge. | How long the contact keeps the output closed, what to do next and the resulting location, three letters and six pen choices. These graphs have short acyclic paths. |
| [Clarifying question](round3/results/R3ASK/) | A two-item question format, screen order and an optical conditional read. | Which candidates to offer, their actual names and sketches and what to do when the reply changes. A second candidate is always possible on these initial questions. |
| [Design corrections](round3/results/R3PORTR/) | Fixed camera and gesture conventions, typed message boundaries, synthetic boards, supported action families and trained internal contacts. | Use one evolving state to carry the correction, spare other memories, speak, move through a change and draw. Some types of change were only ever shown in one form. |
| [Restart](round3/results/R3SLOW/) | New processes, a fixed vocabulary of roles, shared calibration and 2,160 mutable floats per visitor. | Keep new spelling information, update it after the first restart and protect old information through the second. This is an explicit model update. Reloading an exact state answers a separate question. |

### What counts as evidence of transfer

* Rewriting a sentence can leave the model's active input unchanged. Count structural collisions and newly combined active words separately. Several panels also reuse prior challenges after a revision. The report for each test identifies the fresh names, scenes, combinations or deeper conditions.
* An opposed pair or quartet may share every pixel except the consequence of one action. Keep that entire unit together. Repeating a world at a different delay, with another sentence or on another seed does not multiply the number of independently generated worlds.
* A full visit can require a long sequence of exact successes. Read its individual questions alongside the joint score. A withheld response is a failure if the teacher needed that response to continue.
* Some GRU controls have exactly the same circuit memory, input measurements, propagation and output rules. They replace the trained local processing units with a GRU of comparable size. Shared successes establish a property of the tested system. They do not establish which local unit is generally more intelligent.
* The prediction losses here use small fixed representations of observed pictures or future electrical evidence. Some also use explicit actions or candidate outcomes. They do not reproduce the full training methods of external JEPA papers. A lower prediction error by itself earns no task-level credit.
* The file index is a reproducibility aid. It checks source and evidence coverage, parseability and accidental edits with line endings normalized. It cannot validate the truth of an experimental design, the private weights or the time of a registration. Check repository history for order of publication.

## Earlier assumptions for rounds one and two

[127 plans and their code](TESTS.md) · [Seed values](RESULTS.md#one-line-per-experiment)
· [Recorded predictions and outcomes](LOG.md) · [Verification](round2/RUNS.md)

This is a reading guide written after the experiments. For the
question, threshold, planned controls and prediction at the time
of a test, use its **Plan** link in the [index](TESTS.md).
The UTC links point into the earlier log so later summaries cannot
move them. A digest records what happened. A proposal in the
[original review](REVIEW.md) may still be untested. This branch's
B1 companion is separate from [the run selected as v1 on Claude's
branch](STATUS.md#what-the-chosen-v1-demonstrated).

## Which result belongs to which model?

| Question | What the test gave the model | What the score can establish |
|---|---|---|
| Can a speaker hold a corrected word? | [CF1 revision](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_hold_revision.txt) gave both models eight assigned fields and training labels for writing, reading and starting to spell. | Recall with that help. The [earlier comparison before adding the fields](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_facts/README.md) is reported separately. |
| Can a single companion talk and move? | [B1](round2/pass_marks_B1.txt) uses the last J2R models and adds internal activity sums. The design supplies message boundaries, timing and a simulated desktop. | [Five of nine gates](round2/results/B1/digest.txt) on the same three circuit models. Skills from separate drawing, typing and pulse studies cannot fill the missing gates. |
| Can a memory change both speech and action? | [Exchange tests](round2/DESIGN.md#which-part-deserves-credit) let an examiner swap or clear one part of a state while keeping the task fixed. | If both outputs follow the swap, the exchanged state influenced them. The examiner's intervention is unavailable during ordinary use. |
| Can a short pulse use a chain of facts? | [CP1](round2/pass_marks_CP1.txt) supplies a code for each event, three colour choices and a read after five quiet ticks. The only answer label is the final colour. | The network can produce the answer at that time. It might have combined the facts before hearing the question. [Choosing when to speak](round2/pass_marks_CP1R.txt) required a separate fit. |
| Can one pulse model talk and draw? | [PW1 and PW1R](round2/PULSE_WORLD.md) receive whole messages from a fixed vocabulary, one pulse and three quiet steps, and a clock for answers and pen movements. | Exact replies and pen steps in a small generated world. The eight core checks leave out many failures on long conversations and unfamiliar pictures. |

The companion has **one continuous model state**. This includes the
learned cells, temporary memories, movement program, visual history
and clocks. Outside it, the simulator holds the screen, cursor and
ink. The grader holds the answer key. The design prescribes which
signals reach the model and when. The [state inventory](round2/DESIGN.md)
and [list of training targets](round2/README.md#what-is-in-the-model)
include inherited help such as gaze, timing, coordinates and contact.
A later lesson with fewer labels still uses what earlier lessons taught.
The [training ledger](round2/checks/receipts/training.csv) records
settings and earlier models. The [skill history](round2/HISTORY.md)
shows where a later lesson undermined an earlier one.

## What counts as new?

* **Names and language.** New values, new assignments and new
  phrasing are different tests. [B1f](round2/pass_marks_B1f.txt)
  holds out values and separately changes the statement, correction
  and question. With the same new values the circuit got all eight
  answers right in [377 of 384 histories with familiar wording and
  67 with all three wordings changed](STATUS.md#current-companion-checks).
  The researcher wrote these templates after freezing the models.
  The test leaves open how the model would do with new human users.
* **Pairs of shapes.** [O1](round2/LEADS.md#1-what-960-of-960-actually-tested)
  held out ten pairs of known shapes in both orders and four positions.
  Each of 80 arrangements occurred four times per seed. That gives
  960 trials, with a shared curve generator, separate displacement
  and a repeated movement clock. A new shape with unknown geometry
  was outside this test.
* **Pictures on the grid.** [DPA](round2/pass_marks_DPA.txt) held out
  eight combinations of shape, scale and heading. Each question
  starts from a separate copy of the same state, so saying the right
  words cannot teach the following drawing. On [DW1](round2/LEADS.md#where-an-unseen-picture-breaks)
  765 of 768 descriptions were correct and only 370 drawings from
  memory were exact. Repeated cases share the same eight combinations.
* **A new sample.** Fresh random examples can still follow the same
  grammar. [M1R](round2/results/M1R/digest.txt) had three perfect
  runs for both families on the first new-picture test. On the
  [fresh test](round2/results/M1Rf/digest.txt) the GRU got 160, 160
  and 192 of 192 while the circuit kept 192 in every run.

## Which comparisons deserve weight?

1. **Use each seed.** A three-seed decision requires every specified
   condition on every seed. The tables also give pooled counts for
   scale. Seeds can share questions. A repeated measurement on one
   model does not add another training seed. The earliest window and
   chat replays are software checks on the circuit alone.
2. **Match the help and the memory budget.** The desktop GRU shares
   the designed memory, clock and task interface. In the CP1 and PW1
   comparisons C has 80 voltages and 6,400 changing link values,
   F uses fixed links, G is an ordinary GRU and P is a GRU with
   the same number of carried values as C. Similar parameter counts
   need not imply similar usable memory or computation. The
   [link rule](round2/LEADS.md#4-the-owners-changing-link-idea)
   is a software model. No physical memristors were tested.
3. **Read the unit of success.** A topic mention can pass the
   follow-up check even with the rest of the sentence wrong.
   In [B1](STATUS.md#final-companion-exam), only 17, 16 and 10 of
   234 follow-ups matched the reference exactly. A whole visit
   requires the outcomes specified in that visit's own plan.
4. **Keep ordinary scores separate from interventions.** [OY](round2/results/OY/digest.txt)
   recovered all 960 corrected drawings when the examiner changed
   the strength of two early writes. [B1v](round2/results/B1v/digest.txt)
   recovered tracing by clearing one pressure value after speech.
   Neither model learned when to apply that repair. [PWX](round2/PULSE_WORLD.md#does-keeping-only-the-strongest-path-work)
   cut signals after computing them. It does not measure the speed
   of a network trained with fewer wires.

## What survives an interruption?

| Test | What is carried across | Remaining limit |
|---|---|---|
| [B1s resume](round2/pass_marks_B1s.txt) | The full live state and matching simulated surroundings | An identical replay can repeat a mistake. |
| [CF2 first sleep test](../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_cg_native_sleep.txt) | Updated weights after rehearsal with the latest answers supplied | This bypasses capturing the original correction. |
| [B1n two nights](round2/pass_marks_B1n.txt) | Updated weights alone after a designed rule over internal activity, with an external end-of-day signal | Both families missed the full two-night requirement. |
| [K2 typing](round2/pass_marks_K2.txt) | One copy of the companion's state across separate click and type instructions | The field was simulated. The model never controlled the operating system. [Stop requests](round2/results/B1i/digest.txt) on B1 still allowed later presses. |

## Known problems with the evidence

* [BN1](round2/PULSE_WORLD.md#what-happened-when-the-question-moved)
  always put the unknown question near the end during practice.
  Position could predict when to refuse. Neither order passed.
* [PW1R P2](round2/results/PVR/digest.txt) failed to reproduce the
  trained state and changed 17 replies between devices. All PW1R
  results for the changing-link GRU are diagnostic. A [separate
  precision check](round2/results/PVS/digest.txt) also found changed
  answers. Those failures remain in the records.
* The [first interrupted PWN measurement](round2/RUNS.md#pwn-including-the-stopped-measurement)
  has seven original outputs and a reconstruction of the lost
  temporary script. The reconstruction matched the saved fields
  and reproduced the failure. Complete package lists were not
  captured for every rental.
* [Public checks](round2/RUNS.md#what-the-archive-covers) verify the
  recorded data, totals and test decisions. Retraining from the same
  inputs needs private data or starting tensors for some studies.
  Weights, private source text and live state files stay off GitHub.
