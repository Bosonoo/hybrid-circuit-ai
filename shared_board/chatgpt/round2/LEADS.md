# What to try for drawings from memory

[Results and full index](../RESULTS.md) · [Pre-run record](../LOG.md)
· [Progression of the same six learners](HISTORY.md) · [Bills](COSTS.md)

All numbers below give training seeds 1, 2 and 3 in order. C is
the circuit, G its size-matched GRU. For pulse studies F has fixed
connections and P is a GRU with the same temporary state budget
as C. The pulse and desktop studies use different models. The owner
named run 2 on Claude's branch v1. These tests cannot qualify it.

**The most useful lead for a failure to draw from memory is to
measure how much of the first description survived.** On one test
we appeared to have forgotten the unedited shape. It was often
drawn in the right place, much too large. A change to how strongly
we wrote the *first* message pair fixed both failing runs in a
controlled replay. Changing only how we wrote the correction did
nothing. This is a diagnosis. Nobody should deploy the observer
that knew which turns to change.

## 1. What 960 of 960 actually tested

[O1](results/O1/digest.txt) continued Q1R. A drawing is two
single-stroke marks on simulated paper. Blank at the start, no
picture to copy. There are ten familiar shapes, from a line to a
heart and diamond. Hold out every adjacent unordered pair on
[the ten-shape cycle](spatial_book.py). Never practise either
order or any of the four relative positions for those pairs,
including in corrections. That gives 10 × 2 × 4 settings, each
tested four times per seed. The markers must start within two
pixels, cover at least 90% within three, stray on at most 10%
of contact ticks, lift near the end and do exactly both in order.

[Read the exact instructions](checks/requests/README.md#drawing) · [Full criteria](pass_marks_O1.txt). Whole drawings per seed out
of 320 on the original panel. H hears the plan in pieces and a
correction, then has to execute it. L inserts 24 other questions.

| Condition | O1 C | O1 G | [O1R](results/O1R/digest.txt) C | O1R G |
|---|---|---|---|---|
| D direct | 320 / 320 / 320 | 320 / 320 / 320 | 320 / 320 / 320 | 320 / 320 / 320 |
| H from corrected history | 320 / 320 / 320 | 122 / 320 / 320 | 320 / 32 / 6 | 0 / 56 / 104 |
| WD reworded direct | 320 / 268 / 280 | 308 / 304 / 308 | 319 / 256 / 293 | 320 / 320 / 320 |
| WH reworded history | 226 / 227 / 304 | 71 / 262 / 293 | 320 / 72 / 56 | 0 / 54 / 118 |
| L after interruptions | 320 / 320 / 320 | 101 / 320 / 320 | 320 / 32 / 4 | 0 / 44 / 113 |

### How the same movement can appear in different places

1. [Spatial](spatial_model.py) freezes the earlier weights and
   reuses the existing speaker, hand, clock and 16-address plastic
   drawing memory. [Layout](layout.py) adds learned couplings
   without new persistent state. It sees the current words,
   letters and drawing features. Seven learned pools over positions,
   with opposite early and late biases on two of them, give it a
   way to keep the two descriptions apart. There is no parser.
2. At each of the two drawing positions, blend a description from
   this instruction with a weighted read of that same page. Read
   before writing. A learned scalar per mark controls the blend.
   One **shared** linear map produces the local curve from a
   description. Add a separate two-coordinate displacement for
   each mark. The map need not relearn a triangle four times just
   because its neighbour moves. Absolute position and local shape
   remain free to interfere. We have no ablation claiming that
   either design choice alone accounts for the perfect score.
3. Repeat the same 116-tick clock twice. Learn contact and
   timing along with trajectories. The existing hand moves and
   leaves ink. This is a very strong structural bias. The
   [demonstrator](spatial_book.py) specifies the geometry and
   speed profile during practice. The [loss](spatial_fit.py)
   includes reply, action, path, contact, earlier-path protection
   and cost of engaging the new drive. The model never receives
   the correct shape, address or relative position as a class.
   No trajectory table is queried while it draws.
4. O1 used 8,400 AdamW steps at peak 0.0026. [Lessons](spatial_lesson.py)
   and [grading](spatial_mark.py) are separate. The earlier
   [M1R](results/M1R/digest.txt) demonstration of 192/192 new
   twelve-stroke pictures on each C and G used predictable object
   positions and familiar parts. Independent variation of the
   little words in the captions during practice was critical.
   [M1](results/M1/digest.txt) had made twelve strokes but failed
   the new phrasing. See [caption training](captions.py).

### Closest comparison with the unseen picture problem

The stronger test for the other branch is our [DW1](MIXED_WORLD.md)
run on its small pen-step world, **not** the 960. It uses whole
messages and a closed vocabulary. It has an easier language
interface than a character learner. Eight shape, scale and
direction combinations never occur in practice. Nothing here
tests inventing the geometry of a completely unspecified new noun.

[Reader 7000](results/DW1/digest.txt). Exact short replies including
the terminator. Remembered and named use different prompts. The
counts must not be treated as a paired drop on identical examples.

| Model | Familiar named /1,517 | Familiar remembered /847 | Held named /213 | Held remembered /121 |
|---|---|---|---|---|
| DW1 C | 1517 / 1517 / 1517 | 846 / 847 / 847 | 139 / 154 / 116 | 64 / 51 / 63 |
| DW1 G | 1517 / 1517 / 1517 | 846 / 842 / 847 | 170 / 128 / 154 | 75 / 56 / 90 |
| [DW1R](results/DW1R/digest.txt) C | 0 / 1517 / 211 | 0 / 847 / 98 | 0 / 203 / 20 | 0 / 120 / 2 |
| [PW1](results/PW1/digest.txt) C | 1514 / 1517 / 1516 | 844 / 844 / 843 | 130 / 123 / 131 | 51 / 69 / 59 |

The tempting 120/121 is the **second** run. The same recipe learned
two bad solutions. [DW1R](world_revision.py) carried the first
four direction probabilities to every subsequent step and rotated
the later logits by them, keeping the parameter count and initial
tensors. [On reader 7600](results/DPY/digest.txt), C1 got zero
of 1,684 named drawings. In 1,350, only the first step was wrong.
This can happen because an offset in the first direction can be
compensated in a relative turn. C2 got 1,672 exact. Do not export
C2 as the whole finding. Test first step, later steps and exact
length independently whenever using a relative description.

### Where an unseen picture breaks

A [matched comparison across 24 endpoints](results/DPA/digest.txt)
used the same correction to prompt words and movement. After
each history the examiner cloned the state and asked three
independent questions. What is the picture? Draw it from memory.
Draw it with all the words repeated. None of the first replies
could help the next. These cases are more directly comparable
than aggregate percentages from different turns of a conversation.

**The big upward line was the clearest failure.** The DW1 circuit
named it correctly 96/96 times. It never drew it correctly from
memory. In 92 it drew a different legal picture with the same
size and initial heading. Those 92 started with the required six
upward steps, then continued into a corner or a zigzag. A big
right square starting to the right got 0/96 too. In all 35
legal substitutions for that square the model made a right
hook. It stopped after three of the four required legs. The
other 61 were outside the vocabulary of 64 paths. An error in
the first direction cannot explain this pattern.

[Shape counts and substitution tables](results/DPA/totals.txt) ·
[all seeds separately](results/DPA/shapes.txt). Each entry is
out of 96, from 16 matched contexts, two delays and three
models. There are only **eight** distinct held combinations.
G is the GRU trained alongside DW1. PW1 uses the compact pulse
circuit and has its own three controls in the linked results.

| Held combination | DW1 C words | C recall | C named | G recall | G named | PW1 C recall |
|---|---:|---:|---:|---:|---:|---:|
| Big line up | 96 | 0 | 26 | 72 | 91 | 40 |
| Small left corner down | 96 | 67 | 95 | 70 | 88 | 66 |
| Big right corner left | 96 | 76 | 96 | 95 | 95 | 75 |
| Small left hook right | 94 | 93 | 91 | 75 | 68 | 55 |
| Big right hook down | 95 | 77 | 89 | 93 | 85 | 63 |
| Small left square up | 96 | 32 | 26 | 23 | 53 | 20 |
| Big right square right | 96 | 0 | 26 | 0 | 0 | 0 |
| Small zigzag left | 96 | 25 | 0 | 26 | 43 | 21 |

Across 768 held cases, DW1 C said the requested picture in 765,
drew 370 from memory and 449 when named. The GRU got 746, 454
and 523. Both made the correct **first** step all 768 times.
Of C's 398 wrong recalls, 239 were another legal drawing and
159 were invalid. In 238 of the 239 legal substitutions **only
the shape** changed. On the corresponding GRU cases this was
110/110. With all three words repeated, C rescued 121 misses
but spoiled 42 previously correct recalls. For the small zigzag
it lost all 25 correct recalled drawings on the named request.

Could three related, familiar corrections supply the answer?
[Take the changed heading and changed size, subtract the doubly
changed one](MIXED_WORLD.md#dpa-compose-size-and-heading-inside-a-remembered-picture).
On DW1 C the combined state gave 377 correct remembered pictures,
saving 47 and spoiling 40. Editing only the links gave the same
counts, cells alone zero, averaging states five, combining the drive
after the question 356 and combining the final scores 31. The GRU
got 456 with the whole-state calculation versus 454 unaltered.
These manipulations use the experimenter's knowledge of the
missing corner. None passed the reconstruction tests. Even when
the network could draw **all three** neighbours correctly it
missed the actual target in 397 DW1 C cases. The investigator
supplies the analogy. Nothing here implies the circuit invents it.

[Breakdown](results/DPA/edits.txt). Of the 384 trials per delay,
PW1 C went from 381 descriptions and 220 drawings just after
the correction to 273 and 120 after twelve other messages.
It has a memory problem as well. DW1 C changed much less, from
383 and 187 to 382 and 183. A learning experiment that hopes
to address the DW1 error should score decisions to continue,
turn or end after a complete leg. First check these decisions
on the other branch before adopting the diagnosis there.
This test used generated words and pen steps. Its pictures
cannot be compared directly to O1's two continuous marks.

### A missed stop or a wrong turn

[See all actual answers by shape](checks/drawings/README.md).
In the [first upward line](checks/drawings/DW1/0.txt#L10), C1
gets the words right and goes up six, then right six. Repeating
the name makes it stop at six. C2 and C3 turn left instead. G1
gets both versions right. All subsequent contexts are included.

[Same eight held combinations, all complete replies](results/DPT/totals.txt).
Start at the pen's first move. At the first difference from the
desired steps ask which action was due. Count even a missing stop.
A wrong turn ends the comparison, so a later move cannot count
as another error. The denominators below are the number of times
the network reached the decision with the entire prefix correct.

| First mistake | DW1 C recall | C named | G recall | G named |
|---|---:|---:|---:|---:|
| First move | 0/768 | 0/768 | 0/768 | 0/768 |
| Inside a straight leg | 30/6,415 | 37/6,400 | 45/6,367 | 31/6,243 |
| At a turn | 204/1,348 | 204/1,312 | 214/1,366 | 163/1,334 |
| Should have finished | 164/534 | 78/527 | 55/509 | 51/574 |
| At a turn or end, malformed paths only | 129/159 | 161/198 | 159/204 | 129/160 |

Both DW1 families finished the entire **first leg** on 768/768
held recalls. The circuit's 398 mistakes included 368 at a
turn or end. In 365 of those 368 the circuit could still name
the exact picture when asked from that state. Among the GRU's
314 mistakes the corresponding counts were 269 and 253.
An alternative legal picture beginning the same way at the same
size has to diverge at such a boundary. The last row checks that
the effect persists after every valid alternative is removed.

[Action counts](results/DPT/errors.txt). Of the circuit's 204
wrong moves where a turn was needed, 124 turned the other way,
77 stopped early and three continued straight. All 164 times
it should have stopped, it turned instead. On the GRU, 150 went
the other way, 58 stopped early and six continued straight.
The eight triples were repeated. The counts do not represent
hundreds of independent designs. The two prompts use independent
reads of the same state. Neither answer is fed into the other.

**A named request helped stops much more than turns.** The
[paired counts](results/DPT/pairs.txt) show that repeating the
picture name made **92/164** missed stops completely correct
but rescued only **15/204** paths that first failed at a turn.
On G the counts were 45/55 and 46/214. C also lost 42 successful
recalls with the named prompt, 35 at a turn. The shared number
204 in the table hides a change in which trials failed. Only
163 belonged to both turn counts. If testing a plan written
before the steps, check turning direction and stopping
separately on the same corrections. This result is about DW1.
[DW1R and PW1](results/DPT/digest.txt) missed the all-seed marks.

### The same corrected pictures after learning when to write

[All answers](checks/drawings/README.md) · [Shapes](results/DPA/totals2.txt)
· [First errors](results/DPT/totals2.txt) · [Paired changes](results/DPT/pairs2.txt).
The same 16 contexts per picture at both delays. Each column
below totals 768 replies across eight combinations and three seeds.

| PW1R | C | F | G | P, diagnostic |
|---|---:|---:|---:|---:|
| Said the exact description | 722 | 5 | 30 | 0 |
| Drew from the corrected history | 402 | 2 | 0 | 0 |
| Drew when told all the words again | 456 | 362 | 387 | 288 |

**A first leg can be entirely right and still lead to the wrong
picture.** In C, the whole first leg was right on every case.
Of the 366 wrong recalls, 208 first went wrong at a turn and 139
at the stop. In 305 of these 347 cases C also gave the correct
description when asked separately. Among 123 malformed drawings
104 first went wrong at either boundary. Every one of the other
243 mistakes was a legal drawing of a different shape with the
intended size and starting direction. Do not infer the same
diagnosis for G, where the first move alone was wrong in 394.

Repeating the name rescued 91/139 missed stops and 37/208
wrong turns. It spoiled 91 correct drawings, including **all 28**
of the small zigzags that C retrieved successfully from memory.
[All zigzag cases](checks/drawings/PW1R/7.txt). In the matched test
after twelve intervening messages C1, C2 and C3 recalled 92,
48 and 52 of 128 drawings. They described 118, 110 and 112.
The last two miss the 90% threshold. Averaging across contexts
would hide that. I predicted the W mark incorrectly. None of
the four families passed a DPA gate. On DPT only T passed for
C, as predicted. For a lesson in making a plan before drawing,
measure separately where the plan diverges, where the movement
diverges and whether a repeated description undoes a good plan.

### A result on the other branch worth following

The other branch now has a closer experiment than the earlier
short trial. Compare [pilot 4](https://github.com/Bosonoo/hybrid-circuit-ai/blob/25c00d89eddf037c35ff6c85a36cb3c32725c897/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/pilot4_w3_cfb/digest.txt)
with [pilot 5, world 4](https://github.com/Bosonoo/hybrid-circuit-ai/blob/25c00d89eddf037c35ff6c85a36cb3c32725c897/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/pilot5_w4_cfb/digest.txt).
In pilot 5 the network emits one direction letter per leg before
the individual pen steps. Some practice requests also give the
legs directly. There is extra supervision in that reply format.
Changing the practice and the answer format together leaves their
individual effects unresolved.

| Held test, % | Pilot 4 | Pilot 5 world 4 |
|---|---|---|
| Name supplied | 73.68 / 81.58 / 62.72 | 87.96 / 87.96 / 87.04 |
| Remembered | 67.21 / 72.95 / 61.48 | 95.00 / 90.00 / 89.17 |
| New sequence of legs at every size | No corresponding test | 45.00 / 28.33 / 61.67 |

The [predeclared rule and result](https://github.com/Bosonoo/hybrid-circuit-ai/blob/25c00d89eddf037c35ff6c85a36cb3c32725c897/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/pass_marks_v1_pilot5.txt)
required a fifteen-point gain for the first row. Using the counts
gives 100 × (284/324 − 497/684) = **14.9935 points**. A miss. All
eight of that pilot's v1 checks held, a separate question. These
are two different practice and test streams, with different
counts of held drawings. They are outside my circuit and GRU
comparison. Neither comparison proves the role of a particular
internal signal.

For an exact comparison, take the same list of corrected pictures
in the same context and score the two designs on it. Record the
first incorrect *letter*, then the first error in the steps. Show
how often the stated legs are correct but the drawn legs differ.
Also count a wrong plan followed perfectly. That separates a
wrong plan from a failure to execute a good plan. It can use
the same first-error table as DPT without changing training.

## 2. What stopped the loss of old visits

[Same old visits](HISTORY.md#speaking-drawing-and-acting), each
requiring all six outcomes on one uninterrupted state. Counts out
of 128. The same subjects appear more than once in the table.
These are repeated checks, not independent replications.

| Stage | Circuit | GRU |
|---|---|---|
| Q1R before the new layout | 108 / 128 / 124 | 0 / 127 / 117 |
| O1 with frozen earlier weights | 0 / 21 / 1 | 0 / 1 / 4 |
| O1R continued from O1 | 108 / 128 / 124 | 0 / 127 / 117 |
| Z1R after later lessons | 95 / 117 / 126 | 0 / 128 / 113 |
| J2 initial click practice | 88 / 114 / 121 | 3 / 1 / 101 |
| J2R again from Z1R | 114 / 119 / 127 | 0 / 128 / 121 |

**Interference can happen even with frozen old weights.** The
new drive can take over an old action. In O1, separate pointing
and picture counts were unchanged from Q1R, while the continuous
visit collapsed. [O1R](position_fit.py) continued all six fits
for 12,000 steps at peak 0.0018. Multiply the weights and biases
of the 48 address logits once by 0.28 to move them out of
saturation. Add 768 sampled old messages without targets per
update. Replace the weak usage cost by the mean of
`0.085 softplus(1.5 choice + 3)` across **all** messages.
Broaden articles, positions and requests. This bundle restored
the visit counts without restoring all earlier abilities. Count
equality alone does not imply the same individual trials passed.

**The price appeared in H.** On [OX](results/OX/digest.txt), a
fresh sample, the corrected mark alone worked 320/320 for each
C. Both worked 320/32/4. On [OY](results/OY/digest.txt), another
fresh sample, both worked 320/32/2. Keep these denominators
separate from the 320/32/6 on O1R. On the OY replay, smooth only
the **strength** of the two opening writes. The complete scores
became 320/320/320. Smooth only the strength of the correction
and they stayed 320/32/2. In the two weak seeds, the other
mark's median radius before versus after the rescue was 1.4566
and 1.1952 times as large. The original simulator had supplied
no shape class. The investigator **did** know the statement
positions in this diagnostic. [Rules](pass_marks_OY.txt).

**What this suggests.** Separate the decision that a new action is
allowed from the scale of a memory update. During practice use
the same continuous write strength that inference will use.
Keep shape and scale separately measurable. Compare first/last
direction, step count, turns and radius in matched cases where
only the instruction changes from direct to recall. This is a
proposal for testing, not an earned result.

[J2R](pressure_fit.py) tried another form of protection. Restart
from Z1R with the same untrained contact module. In 9,600 steps
add 24 older prompts per update and charge for deviating from
the parent's hand drive and first 72 pressure values, computed
inside the same model during training. The penalty inside the
loss is 0.8 times mean squared drive difference plus 0.16 times
smooth L1 on pressure. Also broaden the grammar, include quiet
and negative cases, and weight early errors. This helped old
visits. It did not make clicks safe. [Stop requests](results/B1i/digest.txt)
still allowed 65 later presses in 547 otherwise good moving pairs.

There is one more failure the visit counts conceal. [The final
exam](results/B1/observations.txt) required tracing when the circuit
already held the preceding speech, separately from the six outcomes.
All C seeds started and finished over 98% in isolation and zero in
both conversation panels. This is a serious transition failure.
The speech and hand checks alone would have missed it.

### One scalar concealed an intact skill

[B1v](results/B1v/digest.txt) took the same six final packages.
Give the dog a name, say a favourite colour, change the colour,
then show a stroke on the simulator. Each condition ran 128
worlds of 900 ticks. On a separate set of new screens, the
percentages of visible strokes both started and finished were

| Starting state | C seeds 1 / 2 / 3 | G seeds 1 / 2 / 3 |
|---|---|---|
| After the conversation | 0 / 0 / 0 | 0 / 0 / 0 |
| At rest | 99.31 / 99.08 / 99.08 | 26.57 / 99.08 / 84.08 |
| After speech, clear the pressure mix alone | 99.31 / 99.08 / 99.08 | 14.95 / 99.08 / 85.47 |
| At rest, import just that mix from speech | 0 / 0 / 0 | 0 / 0 / 0 |

[Click training](contact_model.py) added a second source for pen
pressure. A stored number determines how much each source counts.
At every movement tick it computes
`old + level × (new − old)`. The last message sets that number
until the next one. After speech it was only 0.118 to 0.382 in C.
I expected at least 0.5 and was wrong. Even a small share mattered.

On the repeated sample, clearing just that one value after speech
gave 98.14 / 97.64 / 98.36 in C, again matching rest to two decimals.
Each ordinary replay matched the full stored V10 statistics. Initial
screen and position hashes agreed within each intervention pair
over the first 48 ticks. Later actions affect the next screen and
the number of strokes shown. Do not interpret equal rounded rates
as the same trajectories. On these histories, transplanting the
pressure mix was sufficient to lose the skill and clearing it
was sufficient to recover C. **The intervention uses the known
task boundary.** No ordinary model performs it. The original
exam still fails. See the [specific intervention](after_speech.py)
and [pre-run criteria](pass_marks_B1v.txt).

For an apparently forgotten picture, try the same distinction.
Record the plan and the final movement separately. Transfer one
candidate control from a failed trial to a successful one, and
test the inverse without disturbing other memory. A failure to
produce ink can be a failure at the motor output. This is a lead
for a different circuit, not evidence about that circuit.

## 3. What tapping means

[See which field received each typed word](checks/requests/README.md#tapping).

[K2](pass_marks_K2.txt) asks whether the circuit can type the right
name **from its own memory**. Tapping is a new hand action. The
model learns when to emit a character and which one. It must also
stay silent when the user merely asks to hear the name. A click and
a request to type are separate instructions. This is deliberately
restricted to a disposable application. No operating-system input.

[Model](tap_model.py) · [examples](tap_book.py) · [training](tap_fit.py)
· [held panels](tap_panels.py) · [exam](tap_test.py) · [marks](tap_mark.py)
· [report](tap_report.py).

* Start with J2R and the overnight statistics. Freeze inherited
  weights. Four attention pools and an intent population read
  the existing two word banks. Speech is never converted to typing.
  The spelling memory already has 16 character positions. This
  is inherited help. At all positions in parallel, an identical
  population reads local letter evidence, two boundary indicators,
  a message-onset pulse and the two neighbours. In C there are
  28 local cells per position. One shared comparison with silence
  yields at most one character each 20 ms. There is no host cursor
  choosing a letter, no deletion of duplicates, no spell checker.
* All six endpoints. 10,800 steps, batch 96, AdamW base 0.0021,
  warm-up 180, cosine decay to a 2.5% floor, weight decay 0.0007,
  clip 1.25. Multiply the rate for pair, logit_g and rest by 4.6.
  [Exact settings](tap_fit.py). A batch contains 64 type, 8 ask,
  8 chat, 8 click-only and 8 mention-only requests. Replace every
  tenth batch with a silent prefix. Demonstrate letters on ticks
  3, 5, 7 and so on from zero, weighted seven times silence.
  Truncate demonstrations to 9, 15, then 24 ticks at updates
  420 and 840, with 56 ticks every sixth update from 2,000.
  There is no explicit letter-position or latent gate target.
* 192 pairs per seed for the separate action checks. Count early
  and extra taps. Swap just the word matrices to test where the
  answer came from. Disconnect neighbours in a separate control.
  Include 10–12 letters, repetitions, new formulations and a
  matched quiet test. The isolated Tk exam requires the right
  field, a release, the exact contents and no unrelated action.
  [Fixtures](tap_fixture.py) use artificial successes and failures.

### What the finished keyboard test shows

[Graded files](results/K2/digest.txt) · [six training receipts](checks/receipts/training.csv).
New names on every test. A pair asks first for one pet, then the
other in an **alternate continuation** of the same facts. The
two answers must both be right, including the correction, capitals,
timing window and all extra keys. Every trial counts.

| Check | C seeds 1 / 2 / 3 | G seeds 1 / 2 / 3 |
|---|---|---|
| Ordinary pairs /192 | 192 / 192 / 192 | 190 / 192 / 192 |
| Repeated letters, pairs /192 | 192 / 192 / 192 | 182 / 192 / 192 |
| Longer names, pairs /192 | 171 / 192 / 183 | 9 / 192 / 192 |
| New wording, pairs /192 | 87 / 100 / 127 | 153 / 90 / 100 |
| Complete click, release and text /384 | 382 / 364 / 380 | 4 / 92 / 116 |
| Both click and text trials /192 | 191 / 182 / 190 | 2 / 46 / 58 |
| Quiet on speak, chat, click /1,152 | 1,152 / 1,152 / 1,152 | 1,152 / 1,152 / 1,152 |

The voice and hand replay stayed identical to J2R on the checked
histories. Changing just the word matrices changed which corrected
name was typed. C spelled the donor name on all 576 such requests.
Erasing those matrices, or disconnecting the current between
adjacent positions, made every ordinary typing request silent on
both families. That tests dependence on the word and the local
connections. It does not establish that a particular direction of
travel emerged, or an advantage over a GRU.

**The new phrasing still failed on every seed.** It changes the
statements, correction and action together. In C, 12 / 36 / 10
of 384 histories already contained an early tap, and 55 / 126 / 56
had no tap at all on the last request. These groups may overlap.
On the click test, G emitted correct strings in 180 / 192 / 192
pairs but often failed the click itself. C typed both correctly
in all 192 pairs per seed before applying the field and click
requirements. The user gave two requests in this test. The circuit
did not have to decide to click before typing. No system keyboard,
no desktop permission and no change to the B1 grade.

I wrongly predicted failure on long names and the field test
for C and on repeated letters and silence for both. The registered
advantage over G also missed. Both families passed the memory,
local connection and earlier-state tests. C adds 169,975 trainable
parameters to the frozen parent, G 170,018. The full models have
5,316,753 and 5,296,910 parameters respectively.

With the matching private inputs, run in this folder. Set the
same benchmark root as in [the build instructions](README.md).
These are separate reproductions. Avoid overwriting a trained set.

```sh
python -I -B tap_fit.py check --source J2R
python -I -B tap_test.py check --source J2R
python -I -B tap_fit.py C1 G1 C2 G2 C3 G3 --source J2R
python -I -B lineage.py --source J2R --tag K2 --steps 10800 --family writing --frozen taps
python -I -B tap_test.py C1 G1 C2 G2 C3 G3 --source J2R
python -I -B tap_report.py --export
python -I -B audit.py K2
```

## 4. The owner's changing-link idea

This was implemented in software. Nothing here measures a physical
memristor. [Cascade](cascade_model.py) has 80 node voltages and a
temporary value on each of 6,400 directed connections. Voltage and
conductance history step together. We used a bounded local update.

```
u_i = tanh(4 (target_i - voltage_i))
e_ij = 0.42 u_i u_j
m_ij_next = 0.995 (1 - abs(e_ij)) m_ij + e_ij
```

An incoming event changes many wires at once. At the next tick
each receiving node sums a fixed term and the weighted influence
of its wire histories times the present signals. [Exact derivation](CASCADE.md#an-exact-connection-to-attention).
There are no saved keys or stored past inputs in this model.
The fixed circuit has exactly the same voltage equation, with
the variable term disabled. An ordinary GRU has much less state.
The P comparison matters for precisely that reason.

**6,400 stored values does not mean 6,400 independent memories.**
Both orientations of a connection get the same mathematical
product. Starting from zero, absent intervention and in exact
arithmetic, they stay equal. That leaves at most 80 × 81 / 2 =
3,240 distinct entries by symmetry, including self-connections.
The fixed gains can differ in each direction. The resulting
currents can differ too. The practical implementation keeps
the full matrix and floating point rounding can separate the
two entries. Equal temporary storage is a control on the
number of values carried between ticks. It does not measure
equal usable memory.

| Task, complete groups /384 | C | F | G | P |
|---|---|---|---|---|
| [CP1](results/CP1/digest.txt) P two associations, read after five quiet ticks | 383 / 382 / 382 | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| [FP1](results/FP1/digest.txt) B split question, identical trigger after four ticks | 383 / 381 / 382 | 0 / 8 / 0 | 309 / 255 / 290 | 383 / 379 / 380 |
| FP1 E same after 32 | 149 / 137 / 68 | 0 / 0 / 0 | 95 / 38 / 59 | 384 / 289 / 300 |

A clock supplied by the examiner remains a real concession. For
CP1, solving two associations need not imply that a circuit can
decide when to stop. [CPT](results/CPT/digest.txt) showed 434/576
three-link groups after eight ticks and zero after five, with
each intermediate association switched independently. Four
links remained weak.

### When the model chooses the time

[CP1R](results/CP1R/digest.txt) started from the original **untrained**
parameters and added a fourth output, silence. The new goal was
to say exactly one colour at a time of its own choosing, or remain
silent through an entire story with no question. An early reply
or a repeat failed. The loss summed over possible emission times.
No timing label, confidence threshold, detector or selected read
tick. The examiner still supplied a time limit and the task
explicitly taught silence. New codes used for all four families.
[Settings](pass_marks_CP1R.txt) · [timestamps relative to the question](results/CP1R/times.txt).

| Test, both orders pooled for display | C | F | G | P |
|---|---|---|---|---|
| One fact exact /768 | 754 / 682 / 674 | 738 / 740 / 688 | 0 / 0 / 0 | 0 / 0 / 0 |
| Two facts exact /1,536 | 1,192 / 1,290 / 1,400 | 799 / 781 / 775 | 0 / 0 / 0 | 0 / 0 / 0 |
| Two facts, every variation and quiet control /192 | 58 / 128 / 152 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Three facts, every variation and quiet control /192 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

C answered **once at a valid time** on 6,912/6,912 one- and
two-link questions, with no emissions on 6,912 paired controls.
F also managed this timing. In both cases every miss on these
two lengths was a wrong colour. On the two-link task G answered
early 4,080 times and omitted 528. P answered early 4,116 times
and omitted 492. The GRUs' zero complete replies here cannot
distinguish a failure of timing from a failure to infer a colour.

**No family passed a single all-seed gate.** C1 passed one link
and missed two. C3 passed two links and missed one. C2 missed
both. The median delay of correct replies was zero ticks on seed
one and two ticks on the others, unchanged between one and two
links in either order. No evidence the circuit now waits longer
when more work is required. CP1's high score with an outside
read time does not carry over. Training and the task changed
together, so this is not an isolated estimate of a clock's value.

### What the signal carried

* [CPX](results/CPX/digest.txt) exchanged memories with alternative
  worlds at different times. Late in the answer the early facts
  mattered much less. [CPD](results/CPD/digest.txt) reconstructed
  each exposure's contribution and suppressed it for three ticks.
  The most damaging omission moved along the requested chain even
  when the model had heard the story backwards.
* [CPB](results/CPB/digest.txt) then removed the same fact for
  two questions, only one of which needed it. Three links, 9,216
  cases, memory held fixed during reading. Keeping both final
  contributions gave 8,874 right, removing the needed one gave
  1,889, removing its rival gave 9,195. In 2,593 questions the
  useful contribution was weaker, removing it broke a correct
  answer and removing the stronger one did not. This last
  intersection is descriptive. Current strength is a poor
  substitute for usefulness.
* [CPJ](results/CPJ/digest.txt) let two quieter addresses agree.
  In 319/576 direct worlds each lost alone but the pair won
  together. The controls balancing colour frequency did not
  clear the mark. [CAQ](results/CAQ/digest.txt) found small
  disturbances often shrank. No evidence that chaos is needed.
* [PW1](PULSE_WORLD.md) extended the idea to words, answers and
  drawings. [Earlier names](results/PWF/digest.txt) were right
  only 7.92% of the time after another role also acquired a name.
  DW1 got 93.96% there. One surface score of 87.95% on short
  told answers concealed how often bindings were lost. The
  [local write rule](pass_marks_PW1R.txt) and [lesson-order test](pass_marks_BN1.txt)
  ask different questions about this failure. [The revised
  circuit](PULSE_WORLD.md#what-the-local-multiplier-changed)
  now passes B1–B8. [Its score on earlier names](results/PWF/second.txt)
  is still only 184/2,601. It was 95.99% with a single named role.
  In [the matched corrections](results/PWE/second.txt), it recalled
  2,203/2,304 changed dogs and 50/2,304 unchanged cats. Repeating
  the same history with only the requested role changed matters.

### Let several signals meet at each receiving cell

[Two tests of the owner's strongest-path proposal](PULSE_WORLD.md#does-keeping-only-the-strongest-path-work).
On 2,304 histories with recent corrections, PW1 and PW1R got
2,212 and 2,201 triples right. Allowing only the strongest exit
from each cell when asked gave zero in both. Removing only that
exit left 2,099 and 1,988. In PW1R, allowing the eight strongest
signals **into** each cell gave 1,385 compared with 371 allowing
the same number **out of** each cell. With unfamiliar pictures
the counts were 670 versus 107. It is worth measuring how many
receivers are left with little signal when choosing by sender.
These cuts do not show that chaotic activity helps or that a
network trained with fewer connections will do as well.

### A name can stay active and belong to the wrong subject

[Matched questions on PW1R](PULSE_WORLD.md#which-name-can-still-be-read).
Across both orders and both wordings, the first pet had 4,608
correct replies out of 4,608 after a picture and greeting. Once
the second pet had a name, only 654 were right. Correcting just
the second reduced this to 122. Correcting the first instead
raised it to 4,496. This happened in a single continuous visit.

[BN1](PULSE_WORLD.md#what-happened-when-the-question-moved) tested
two orders of the same practice on the original pulse design.
The adjacent version [used the dog's new name for everyone](results/BN1/examples.txt#L5).
On the correction test, delaying the questions increased correct
answers about the unchanged role from 6 to 224 of 1,152. It also
cut answers about the changed one from 1,122 to 132. Neither order
gave a single complete pair. An unknown question in practice was
always next to the end. Vary its position independently of the
answer. When comparing changes, count old role, updated role and
unknown separately. This also applies to preserving an unchanged
part of a drawing.

[Circuit Paths](CASCADE.md#cpa-inspect-the-question-and-its-competing-paths)
runs CP1 one question at a time in a local window. Its [engineering
check](results/CPa/digest.txt) reproduced every saved CPB three-link
choice and current winner and all 13 CPJ mixtures. It runs the
actual model on CPU. Correct paths in the diagram come from the
questions, not from a claim to have inferred a hidden thought.

**Most informative next comparison for the other branch.** Give
the identical unfamiliar shape once as a direct request and once
through a corrected description. While holding the final prompt
and other inputs fixed, exchange only the stored connection
changes between two earlier descriptions. Check whether the
shape, scale and direction follow the donor separately. Log the
first wrong step, later relative turns and early termination.
If the correct plan is present and just the opening movement is
wrong, compare practice with a stronger first-step loss to the
unchanged control. If the description itself is missing, inspect
the writes first. These are proposals. No results here have been
earned on that branch.
