# How close is the circuit to v1?

Updated 2026-12-17 04:23:21 UTC. This scorecard separates the released v1.1 weights, the earlier companion and the new experiments. [Round three evidence](round3/TESTS.md) · [Assumptions](ASSUMPTIONS.md) · [All seeds](RESULTS.md) · [Costs](COSTS.md)

## Assessment after the new tests

**Strong enough to inspect and teach in a small simulator. Unreliable as an unattended desktop companion.** Some new models combine several actions in one state, but none has passed the whole owner specification. Keep every gate attached to the actual model that was tested.

| Owner's requirement | Best relevant evidence on this branch | Still needed |
|---|---|---|
| Clear conversation over many turns | In a [v1.1 stress test](round3/README.md#r3d--whose-name) the released fits got 45.80 / 34.47 / 45.31% of 1,024 delayed replies exactly right with their own history. The separate [spelling experiment](round3/results/R3ZR/per_panel.csv) got 768/768 direct name questions in each circuit. | The latter uses a special spelling pathway and a familiar carrier sound. One seed lost 3.65 points on counting. Test the same model on unscripted wording, delayed multi-role changes and all earlier skills. |
| Learn a new word from seeing an effect | [R3LEX](round3/results/R3LEX/per_panel.csv) transferred a change on a tile to a route. The circuit got all nine responses and three edit decisions right on every taught history. | [R3LEXR](round3/results/R3LEXR/per_panel.csv) raised missing-lesson histories from zero to 100% on all six fits. On its new taught tests C got 99.61 / 99.61 / 100%. Tool indicators, word matching and the legal edits are supplied. |
| Ask a helpful follow-up | In [R3ASK](round3/results/R3ASK/per_panel.csv) each circuit filled in both names and sketches and followed both alternative replies in 256 worlds under three word sets. [R3YR](round3/results/R3YR/paired.csv) handled many follow-ups with familiar names but missed inventions. | The question frame, two alternatives and legal actions are supplied. No open-ended generation or proof of the full conversation gate. |
| Words and hand in one live model | [R3FINDR](round3/results/R3FINDR/per_panel.csv) holds nine reports and three graph decisions in a test that also requires movement, withholding and a question. Every duplicate reply and unique landing succeeded on the four main conditions. | Only 35/48 panels passed because of mistakes when a requested picture was absent. These are short commands and a supplied two-way question. The [earlier drawing model](round3/results/R3PORTB/per_panel.csv) also failed on unfamiliar wording. |
| Same word as action and name | [R3ROLER](round3/results/R3ROLER/per_panel.csv) reached 192/192 in all three circuit fits, even with two intervening words and independent outcomes. | Nine words maximum. The four practice cues and supplied spelling test do much of the work. The GRU nearly tied. |
| Recognize a picture at a different size | [R3ZOOMR](round3/results/R3ZOOMR/per_panel.csv) met all main gates. In 192 visits with smaller pictures, C scored 182 / 183 / 185. | Just 6 / 6 / 3 under a new image filter. A later [relative comparison](round3/results/R3FINDR/differences.csv) helped on new images, with errors on absence. |
| Remember across a restart | [R3SLOW](round3/results/R3SLOW/per_panel.csv) passed two process exits with 8,640 personal bytes in learned connections. [Reply Lab](round3/REPLY.md) also restored 48 travelling pulses exactly in fresh instances. | Learned persistence here covers a fixed set of name roles. Exact snapshot restoration is separate from learning new facts overnight. No all-skills durability result. |
| Draw and stop | [R3OR](round3/results/R3OR/per_panel.csv) got 768/768 open and 768/768 sloping drawings exact for C, with 0/768 successful closed examples. Other [field experiments](round3/results/R3FIELDR/per_panel.csv) used a different mechanism. | Reliable closure and release, richer unseen multi-stroke scenes, original design from intent, and tracing from real screen pixels. The six-height sketch in Reply Lab is a much easier output. |
| See and use a mouse | [R3STILL](round3/results/R3STILL/per_panel.csv) reached 1,871/1,871 new and 117/122 power-on targets per circuit fit, median holding error around 0.4 px, quiet in every measured stretch. [R3LOOK](round3/results/R3LOOK/per_panel.csv) selected among seven synthetic buttons. | These use different tasks. Candidate geometry, extra labels and movement rules remain. Real-screen pointing, clicking, release, dragging and keyboard control need independent tests. |
| Notice an unexpected visual change | [R3DRIFT](round3/results/R3DRIFT/per_panel.csv) kept, redirected or withdrew a movement on 640/640 triplets per fit. [R3DRIFTR](round3/results/R3DRIFTR/per_panel.csv) recovered 384/384 short visible scroll sets. | Stay reliable during actual UI changes. An opaque pointer can conceal the only distinguishing pixels. Accepting the visible portion produced a false move on every hidden twin. |
| Distinguish discussion from permission | [R3STAMPR](round3/results/R3STAMPR/request_intervals.csv) stopped a direct prohibition. | Imagining the edit or asking whether it happened still produced unwanted changes in 50% of trials per circuit seed with those wordings. Keep it in the simulator. |

The [published v1.1 baseline](https://github.com/Bosonoo/hybrid-circuit-ai/tree/48fda5cece46f08a745b438f975d94fcc64514dc/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/run3) achieved 94.09 / 92.05 / 92.92% on its own mixed told-item task. The deliberate repeated-name stress case is different. Its 21.75 / 17.06 / 18.49% name scores do not estimate failure rates in ordinary chats. There is no matched GRU for those existing weights. The new comparisons use matched GRU controls or explicitly identify the diagnostic exception.

## Earlier assessment through round two

Updated 2026-12-15 21:57 UTC. The ChatGPT tests use three training seeds.
A pass needs all three. A similarly sized GRU gets the same practice. [Full record](RESULTS.md) · [Tests and predictions](LOG.md)
· [What survived new lessons](round2/HISTORY.md) · [Cost](round2/COSTS.md)

[The owner named run 2 on Claude's branch v1.](https://github.com/Bosonoo/hybrid-circuit-ai/blob/1f96cbb73334ccc4962eda59a5d06befc790fd97/shared_board/claude/LOG.md)
Our B1 companion is a separate research model with its own
examination. It cannot qualify a different model for release.
The pulse, memory and transfer tests inform later design choices.
Weights and private conversations stay outside this repository.

**A working research companion on a small simulated desktop.** One
model can hear a correction in text, act on it and remember it after
drawing a picture. It has yet to show that you can rely on it in a
free conversation or let it work unattended on the computer.

## What the chosen v1 demonstrated

[Run 2's own examination](https://github.com/Bosonoo/hybrid-circuit-ai/blob/3a94d940dbe18769f8d2ebf7ba5f8379da70e102/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/run2/digest.txt)
is a character and pen-step task with three training seeds. It
has a different scorecard from our nine gates. Of eight checks
including the comparison of initial states, six passed across
seeds. The extra requirement that the same model pass all six
ability measures failed.

| Measure | Result across seeds |
|---|---|
| Facts in 6–20 turns | 83.84–90.52% exact replies |
| At least 11 turns after hearing or changing a fact | 67.42–78.09% |
| Unknown answers declined | 94.96–96.52% |
| Sessions of 30–48 turns | 73.38–81.00% |
| Carried state and fresh starts | 0.01–0.03 points apart on told facts (rounded) |
| Close and reopen | 6 of 6 repeated outputs on each run |
| Picture named in a request | 87.80–94.22%, two runs below 90% |
| Picture from memory after a correction | 82.04–85.03%, all below 90% |

Wiping the changing links after every line reduced recall to
0–0.04%. With eight withheld pictures the score for named requests
was 53.05%, 15.49% and 0.94%. Drawing those pictures from memory
gave 0%, 14.88% and 0%. Closing and reopening a test establishes
repeatability on those six examples. It leaves our separate question
about surviving two nights with only changed weights open. Run 2
has no paired GRU in its digest. Neither this test nor DW1 measures
free conversation or controlling a general desktop.

## A second route to one model

[DW1](round2/results/DW1/digest.txt) learnt speech and simple pen steps
together from scratch. Both families passed the eight core marks of
a [smaller typed world](round2/MIXED_WORLD.md). Across two reader
sets the circuit got **93.54%** of short visits and **67.03%** of long
visits completely right. The GRU got 80.73% and 25.88%. The circuit
got 47.54% of unfamiliar pictures right from memory on short visits.
The GRU got 60.42%. That extra gate failed. There are complete
messages, fixed words and a pen on a grid. This branch of the work
has no pixel or real mouse input. It cannot add passes to I1R or B1.

[Giving the pen a sense of direction](round2/results/DW1R/digest.txt)
failed to transfer consistently. Of 1,730 named drawings the circuit
runs made 0, 1,720 and 231 exactly. [After another 1,684 requests](round2/results/DPY/digest.txt)
the first circuit was wrong only at the first step in 1,350 cases.
[A matched check](round2/LEADS.md#where-an-unseen-picture-breaks)
gave the first circuit 765/768 exact descriptions, 768/768 correct
first directions and only 370/768 whole recalled drawings. The GRU
drew 454. For the big upward line the circuit drew a longer shape
on 92/96 attempts and never got the full answer right.
[At the first mistake](round2/LEADS.md#a-missed-stop-or-a-wrong-turn),
a repeated picture name rescued 92/164 failures to stop but only
15/204 failures at a turn. G rescued 45/55 and 46/214.
The original [Sketchbook](round2/MIXED_WORLD.md) remains the preview
to try first. Both versions save the live state. This is separate
from keeping only changed weights overnight.

[PW1](round2/results/PW1/digest.txt) replaced DW1's memory with
the owner's pulse idea. On its first two reader pairs it got
87.95% of told answers on short visits. The circuit trained with fixed links got 12.38%, a GRU
16.34% and a GRU with equal temporary state 10.77%. A brief input
followed by three quiet steps worked. Reading the pulse immediately
gave 23.70%. Clearing only the changing links between turns gave
zero. It completed 70.99% of short visits but only 8.75% of long
ones. One run missed the corrected-picture threshold by four.
[Watch a pulse or follow one wire](round2/PULSE_WORLD.md#follow-one-wire) on the private local model.

[Teaching the pulse circuit when to write](round2/PULSE_WORLD.md#what-the-local-multiplier-changed)
brought all three runs over all eight core lines in the typed test.
It now gets 71.77% of short visits and 9.65% of long visits entirely
right, versus 8.91% and 0.02% for G across three reader pairs.
On those same three pairs PW1 completed 70.88% and 8.82%.
[Unseen pictures](round2/results/DPA/totals2.txt) remain unreliable.
[An earlier name](round2/results/PWF/second.txt) is recalled in only
7.07% of attempts on the original four readers. The core marks
alone would have missed that failure.

[Repeatability](round2/results/PVR/digest.txt) was good for the pulse
circuits with and without local write control. All 1,867 replies per
seed matched between CPU and GPU. One GRU with temporary links (PW1R
P2) failed both training-state checks and changed 17 replies between
devices. [Replaying the questions](round2/results/PVS/digest.txt)
also changed 37/288 answers on a separate single precision check
of that GRU. Keep its scores separate as diagnostics.

[Learning with several names](round2/PULSE_WORLD.md#what-happened-when-the-question-moved)
also failed on the original pulse design. Delaying the questions
improved recall of the untouched role from 6 to 224 of 1,152, but
the one just changed fell from 1,122 to 132. No complete pairs in
either order on unfamiliar name and role combinations. Those fits
used only naming lessons and remain separate from the mixed models.

## Final companion exam

[B1](round2/results/B1/digest.txt) passed **five of nine** gates
for the circuit and **two** for the matched GRU. All three seeds
must pass. These are the actual final J2R models with the B1
state extension. [Measurements by seed](round2/results/B1/observations.txt)
· [Practice and package checks](round2/results/B1/practice.txt)
· [Pass marks](round2/pass_marks_B1.txt).

| Gate | Circuit | GRU | Circuit on the test |
|---|---|---|---|
| S short facts and prior language | Pass | Miss | Remembers, corrects, keeps another fact and declines unknown ones. |
| L long conversations | Miss | Miss | All eight right on 19, 32, 16 of 128 new wordings. Needed 64 per seed. |
| T follow-ups | Pass | Pass | Named the subject on 80%, 73%, 77%. Only 17, 16, 10 of 234 replies matched the reference exactly. |
| J words and hand | Miss | Miss | All 384 familiar targets on each run. Seed 2 lost 5.128 points of follow-ups against the five-point limit. |
| P pointing and stopping | Pass | Miss | 1,152 of 1,152 targets reached, 1,151 stopped within one pixel. |
| E tracing from pixels | Pass | Miss | In isolation, 98.08%, 98.36%, 98.35% started and finished. The second sample also passed. |
| D named shapes and pictures | Pass | Pass | 640/640 shapes each, then 163, 181, 192 of 192 twelve-stroke pictures. Known parts. |
| N remembering overnight | Miss | Miss | The circuit passed the full set of nights only on seeds 2 and 3. |
| U continuous session | Miss | Miss | After a dog name and a colour correction, 0% of displayed strokes were started and finished, in both samples. |

**The combined visit has two different measurements.** The six
later outcomes all worked in 114, 119, 127 of 128 visits and
110, 121, 128 on the fresh repeat. The trace immediately before
them is graded separately. It needs 90% and got zero. Counting
only the six would have hidden the most severe failure.
The desktop trial sends no real operating-system inputs.

[The reason for losing this trace](round2/LEADS.md#one-scalar-concealed-an-intact-skill)
was isolated on two panels. Clearing one held pressure setting
after speech gave 99.31 / 99.08 / 99.08% on new screens. Giving
that same setting to the rested circuit took it to zero. An
examiner chose when to intervene. The gate remains a miss.

## Current companion checks

[Same six B1 packages](round2/results/B1p/digest.txt) for every test.
[An evening and morning](round2/results/B1c/digest.txt) worked
in **353 of 360 visits** on C and 4 on G, including the new name,
a colour correction, a click, a named shape, the restart and
pointing from memory. Only the four fact replies were required
to be sensible. Some of the rest were plainly wrong. A fresh
conversation exposed a problem in how facts are told.
[All eight answers right](round2/results/B1f/digest.txt), out of
384 histories across the three seeds, always with unfamiliar values.

| Change to the words | Circuit | GRU |
|---|---:|---:|
| None | 377 | 368 |
| Only ask differently | 233 | 249 |
| Only correct differently | 257 | 248 |
| Only tell differently | 169 | 193 |
| Change all three | 67 | 87 |

[Keeping only the new weights overnight](round2/results/B1n/digest.txt)
gave the circuit 746 of 768 familiar replies and 1,252 of 1,536
on new wording. One seed got only 74 of 128 on one of the latter
groups. Both models also lost too many old facts on at least one
second night. Both missed the full gate.

[A typo in the subject](round2/results/B1t/digest.txt) made
the four roles reach the same dictionary entry. C got 270 of
2,304 exact answers and G got 323. Both got all 2,304 right
with clean questions, including an earlier correction.

## Earlier combined model

The revised combined model [I1R](round2/results/I1R/candidate.txt)
passed **six of its original eight tests** across seeds. The matched
GRU passed three. This is an earlier test of one fixed design. The
[final exam](round2/pass_marks_B1.txt) has nine gates and new material.

| I1R test | Circuit | GRU | What this means |
|---|---|---|---|
| Short facts | Pass | Pass | Remember, correct, keep a different fact and decline an unknown one. |
| Long conversations | Miss | Miss | With the second set of new wordings the circuit got all eight facts in 94, 40 and 99 of 128 sessions. Each needed 64. |
| Follow-ups | Pass | Miss | The circuit mentioned the right subject 76–82% of the time. Only 13–16 of 234 replies per seed matched the whole reference. Other valid replies may be possible. |
| Words and hand | Miss | Miss | The circuit reached 1,152 of 1,152 familiar named targets. Scrambling the words cut this to 415. One seed correctly reported a colour only 300 times in 384. |
| Picture from words | Pass | Pass | Both completed all 576 requested twelve-stroke pictures on this test. The objects and drawing conventions are limited. |
| Trace from pixels | Pass | Miss | All three circuits started and finished over 98% of strokes on the generated test. The design includes a moving patch and a 20 ms pen-lift delay. |
| Remember after restart | Pass | Pass | With guided rehearsal the circuit recalled 190 of 192 first-morning answers. It retained 48 of 48 and changed 46 of 48 in the primary second-night group. |
| Continuous visit | Pass | Miss | The circuit got both targets, the exact picture summary, every stroke and both later facts right in 369 of 384 visits. The GRU got 251. |

**The harder repeat matters.** [Fresh visits](round2/results/I1R/continuous.txt)
gave 360 of 384 for the circuit and 247 for the GRU. One circuit got
104 of 128 named targets and needed 109. Another made two unintended
pen contacts in 1,024 quiet stretches. Both families failed the repeat.
[New language](round2/results/I1R/additional.txt) also exposed large
differences between seeds. A good average can hide a bad run.

## What the other experiments add

* **Point or click.** [J2](round2/results/J2/digest.txt) clicked
  correctly on 556 of 576 familiar requests to the GRU's 575.
  With a long wait those counts were 559 and 109. With new words
  they pressed 25 and 51 times when asked to point only. Each
  sometimes chose a wrong button in a private application. Both
  lost earlier skills. [The revised lesson](round2/results/J2R/fresh.txt)
  kept the earlier skills and both models were still on every
  explicit prohibition. On two sets of point-only requests with
  new wording the circuit still pressed 11 and zero times, the
  GRU 26 and zero. The circuit also released on a wrong control
  5 and 3 times. [Stopping a movement](round2/results/B1i/digest.txt)
  is harder. Of the 547 moving pairs C would otherwise finish
  correctly, 65 still had a press after a familiar stop request.
  No actions reached the operating system.
* **Use a corrected name to choose a colour.** On [new names](round2/results/Z1R/fresh.txt)
  after two links, both families said the right colour all 1,152
  times. The circuit also reached it 1,036 times and the GRU 754.
  Blocking the route from the stored spelling reduced 1,036 to 25.
  One circuit missed the minimum for pointing. Six links reduced joint
  successes to 712. Changed words reduced them to 621. This stage,
  Z1R, also lost some earlier skills.
* **State.** A small feedback circuit tracked every swap in 200 new
  streams of 2,048 events per seed after practising on 32. Cutting the
  feedback took accuracy near chance. The GRU also succeeded. This is
  a separate, explicitly supervised toy, with no words to interpret.
* **One word per step.** Give three new names a colour each, change
  one and ask about all three plus a stranger. On [fresh tests](round2/results/CW1R/digest.txt)
  the revised pulse circuit got all four right in 986 of 1,152
  groups. Asking in succession gave 960. New wording gave only 647.
  A GRU with longer unchanged practice got 239, 29 and 62.
  With the same revised practice it got zero in each. These are
  single-word choices supplied at a fixed time.
* **Memory on the wires.** [A separate 80-node circuit](round2/results/CA1/digest.txt)
  recalled both versions of the same question in 2,303 of 2,304
  pairs. Swapping only the link histories swapped both answers in
  2,293 of those pairs. [Only the links between distinct nodes](round2/results/CAH/digest.txt)
  moved both answers in 2,291 pairs. [Keeping the strongest eight](round2/results/CAR/digest.txt)
  outside inputs per node while answering still got 2,280 pairs
  right. One got 1,068. [Fixing the list](round2/results/CAM/digest.txt)
  across stories got 1,611. It uses 6,480 temporary numbers to the GRU's
  58. [Demanding both parts of a question](round2/results/CAB/digest.txt)
  cut success from 92.5% to 50.3% with just one quiet tick between them.
  [Two crossings](round2/results/CAJ/digest.txt) between cells gave
  2,289 simple pairs, compared with 886 after just one in a controlled
  replay. [Leaving it to run](round2/results/CAT/digest.txt) gave
  1,587, 1,159 and 1,550 of the harder groups after two, three and four
  steps. No words, extra teaching labels or external store in this task.
* **Waiting for a second clue.** [Changing the exercises](round2/results/CAD/digest.txt)
  took the same circuit from 537 to 2,266 whole groups out of 2,304
  with twelve quiet steps between clues. The GRU got 331. At 24 steps
  the circuit got 2,104. With four associations it got just 1,135.
  [Trading only voltages](round2/results/CAB/second.txt) moved the
  unfinished question. [Trading only connections](round2/results/CAH/second.txt)
  moved the earlier facts. Different paired probes, same circuit.
  [One external input](round2/results/CAR/second.txt) per node gave
  1,252 simple pairs. Eight gave 2,297. [Removing only the largest](round2/results/CAS/second.txt)
  gave 2,300. The smaller signals together could carry the answer.
  There is no hard pruning rule.
* **Combine two new facts.** The [80-cell circuit](round2/results/CP1/digest.txt)
  got 1,147 of 1,152 complete groups when a first code pointed
  to another that gave a colour. Each had to be right in all eight
  versions. The fixed circuit got 2, both GRUs zero. Five silent
  steps were supplied. At three links, longer than practice, it
  got only 72 groups at five steps and 984 at eight. The registered
  five-step test failed. [A fresh prediction](round2/results/CPT/digest.txt)
  worked through three links. Changing even the middle link,
  C got 434 of 576 groups right after eight ticks and zero after
  five. The four-link prediction failed. An experimenter still
  chose when to read each colour.
* **Choose when to answer.** [CP1R](round2/LEADS.md#when-the-model-chooses-the-time)
  trained for silence without a question and one colour with it.
  The circuit and its fixed comparison both got the timing right
  on all 6,912 one- and two-link questions and remained silent
  on all paired controls. With two links C got 3,882 of 4,608
  colours, fixed links got 2,355. Both GRUs answered early or
  stayed silent. No family passed a gate on all seeds.
* **Which fact matters when?** [Swapping the whole link memory](round2/results/CPX/digest.txt)
  with another world's after two silent ticks gave an
  answer matching that world 5%, 96% and 97% of the time when
  the first, middle or final association differed. After five
  silent ticks the rates were 3%, 4% and 91%. The timing effect
  survived freezing the wires once the facts were in.
  [Remove one layer's contribution](round2/CASCADE.md#cpd-which-writes-are-needed-when)
  for three steps and the biggest loss moves from first to middle
  to final in the order required by the question.
* **A quieter signal can decide.** [In the same three-link test](round2/CASCADE.md#cpb-does-the-question-select-one-fact)
  the fixed-memory control got 8,874 of 9,216 right. Removing
  the final fact the question needed left 1,889 correct. Removing
  the alternative instead gave 9,195. The useful component had
  more squared current on only 60.7% of these questions.
* **Fixed voltage.** With a twelve-step wait between clues, a
  [brief final pulse](round2/results/CAV/second.txt) gave 2,255 of
  2,304 triples. Holding the full input for four steps gave 570.
  Four quarter-strength inputs gave 2,235. [Reading the brief pulse](round2/results/CAT/second.txt)
  immediately gave only 422. Three steps worked well and twelve
  lost more than half. This model was trained with three.
* **Identical pulse after a whole question.** [FP1](round2/results/FP1/digest.txt)
  gave each model the same signal irrespective of the answer.
  After a four-step delay C got 1,146 of 1,152 groups right.
  Removing the voltage history just before the pulse gave zero.
  At 32 steps C got 354 and the equal-memory GRU got 973.
* **Two weaker inputs.** [Fresh simultaneous questions](round2/results/CPJ/digest.txt).
  On direct associations each weak signal lost alone but together
  they won in 319 of 576 cases. On a harder control keeping the
  number of facts per colour fixed, both orders missed the mark.
* **Which paths should meet?** On [PW1 messages](round2/results/PWX/digest.txt)
  with recent edits the circuit gave all three changed answers
  in 2,212 of 2,304 cases. Keeping the single strongest outgoing
  contribution per cell during the question gave **zero**. Removing
  just that one left **2,099**. Keeping eight per receiving cell
  gave 1,752, versus 89 for eight per sender. The fourth answer
  about the other pet was still the problem. Only 69 intact cases
  got all four. [On PW1R](round2/PULSE_WORLD.md#does-keeping-only-the-strongest-path-work)
  the triple counts were 2,201 intact, 0 strongest exit only and
  1,988 without it. Choosing the strongest eight inputs per receiver
  gave 1,385 versus 371 per sender. These tests silenced signals
  after training. They do not establish that a smaller model can
  learn the same task.
* **When it happens.** [Two-pet test](round2/results/PWN/digest.txt).
  PW1 recalled the first name 4,608 times out of 4,608 alone. With
  a picture instead of the other name it got 4,602. With the other
  name it got 453. Changing which name came first merely reversed
  which pet was hard. Altering just the wording made little difference.
* **Whose name?** [Original conversations by order](round2/results/PWF/digest.txt).
  PW1 gets 94.56% on questions when only one role has a name and
  87.65% on the last name given when several have names. For an
  earlier name that falls to **7.92%**. The DW1 circuit gets 93.96%
  there on identical practice. Its memory is more structured.
* **Two pets and a picture.** With corrections close to the questions,
  [PW1](round2/results/PWE/digest.txt) got the changed dog's name
  2,216 times, the changed drawing 2,300 times and the unchanged
  cat's name only 72 times out of 2,304. Both changes followed the
  connections when moved to another conversation. All designs failed
  the mark requiring all answers.
* **An unwanted pulse.** While waiting for that last clue, [one
  stray input](round2/results/CAQ/digest.txt) with one percent of
  normal amplitude changed 0 of 6,912 replies. With ten percent it
  changed five. The median size of a tiny disturbance shrank to
  10–13% before the last clue. This measures a short wait, with
  randomly chosen directions.
* **Conversation.** On [Q1R](round2/results/Q1R/fresh.txt) both
  models got all twelve replies in all 1,536 familiar visits, including
  a change of order on a separate panel. With new wording that fell
  to 250 visits for the circuit and 276 for the GRU. Almost right on
  each turn can still mean a broken conversation.
* **Whose fact?** In [A1](round2/results/A1/digest.txt), letting
  the letters of a new name reach the memory address changed the
  circuit from 0 to 570 of 576 four-person groups correct. The GRU
  reached 557. With new wording the circuit got only 136, the GRU 287.
  When [changing a single part](round2/results/AX/digest.txt),
  unfamiliar introductions often caused more trouble than the
  question. These connections are outside the final B1 chain.
* **Several facts at once.** The [same Q1R listeners](round2/results/V2b/digest.txt)
  got all three names in 546 of 576 visits on C and 545 on G if given
  separately. When given in a single message, neither got all three
  even once. For these particular names, the memory update can leave
  at most two available. In [V2](round2/results/V2/digest.txt),
  letting each word change that same memory brought **both to
  576/576**. Changing two names while keeping one worked 576 times
  too. New phrasing brought them down to 253 and 223 respectively.
  [Changing just the questions](round2/results/VX/digest.txt) gave
  576/576 for both. Changing only the statement gave 268 and 220.
  This experiment is separate from the final exam.
* **Using one fact to find another.** [Two clues](round2/results/Z1/digest.txt)
  gave a striking split. A corrected name led to the right words
  and movement in 0, 0 and 384 of 384 circuit trials. The GRUs
  got 4, 318 and 332. All three GRUs could say the right colour.
  The single successful circuit lost 354 of its 384 cases when the
  name signal was cut. Neither family passed across seeds.
* **Its own choices.** On a [separate model](round2/results/R1/digest.txt)
  both families recalled their own colour in 2,304 of 2,304 familiar
  conversations. Only the circuit passed the combined short test on
  every seed. After 24 interruptions the circuit recalled 1,118 and the
  GRU 2,304. The speaker needs a way for what it says to affect its
  later thoughts. [Letting the reply change temporary connections](round2/results/R1R/digest.txt)
  lifted circuit recall to 2,298 of 2,304 on a fresh long test.
  The GRU got all of them. With different phrasing both completed
  only about four in ten short visits.
* **Reasoning through changes.** In the [first spoken game](round2/results/Y1/digest.txt),
  the circuit acknowledged every move but after eight commands named
  the right colour only 390 times in 1,152. The GRU got 1,141.
  [Five continuations](round2/results/YX/digest.txt) exposed that the
  circuit had no reliable grasp of location and direction together.
  [Revised feedback and practice](round2/results/Y1R/digest.txt)
  brought correct speech AND pointing after eight familiar moves
  from 2/1,152 to 1,121/1,152. After 256 moves the three circuit
  runs got 10, 22 and 383 of 384. Even the last moved too early.
  [Short continuations](round2/results/YC/second.txt) worked in
  every run. Sustained reasoning is still unreliable.
* **Drawing.** On [O1R](round2/results/O1R/digest.txt) the circuit
  could draw single named shapes and direct pairs on blank paper.
  [A corrected plan](round2/results/OX/digest.txt) kept the edited
  shape 960 times but the entire drawing only 356 times. [Replays](round2/results/OY/digest.txt)
  traced many errors to how strongly it stored the other shape.
  The observer supplied timing in that diagnosis. No live fix claimed.
* **Two nights without rehearsal prompts.** The [full-memory comparison](round2/results/N2R/digest.txt)
  kept only weights across restarts. The circuit got 576 of 576 exact
  first answers, kept 279 of 288 and changed 288 of 288. One earlier
  skill lost 3.098 points against a limit of 3. The smaller design failed.
* **Body.** The circuit stopped within one pixel on all 1,152 I1R
  single targets. Tests use small artificial scenes and taught
  movements. They do not establish safe clicks, typing, a natural
  hand, general vision or autonomous use of Paint.

## What Claude independently found

These are different tests from the other branch. They do not add
passes to this model. They help narrow down the problem.

* [Pilot 5 world 4](https://github.com/Bosonoo/hybrid-circuit-ai/blob/25c00d89eddf037c35ff6c85a36cb3c32725c897/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/pilot5_w4_cfb/digest.txt)
  gave the model a target sequence of leg directions in its answer
  before drawing. Some exercises also specified the legs directly.
  Held pictures drawn from memory reached 95.00%, 90.00%, 89.17%.
  That pilot's B1–B8 passed. Its separate fifteen-point improvement
  gate on named requests missed with 14.9935 points. The comparison
  used two training and test streams. [What to compare next](round2/LEADS.md#a-result-on-the-other-branch-worth-following).
* [A switch on the feedback cells](https://github.com/Bosonoo/hybrid-circuit-ai/blob/claude-v1-hand/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_hold/digest.txt)
  let a small circuit hold, count, toggle and track the cup through
  2,048 events. All three main seeds passed. This is independent
  evidence that an internal loop can work for a long time.
* [A stroke planner and a hand](https://github.com/Bosonoo/hybrid-circuit-ai/blob/claude-v1-hand/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/draw_wish/digest_cj1b.txt)
  together drew 97.43%, 97.59% and 97.42% of requested shapes in
  Claude's test. The planner and hand are separate models with an
  interface between them. That leaves the single-model question open.
* [Character-by-character conversation](https://github.com/Bosonoo/hybrid-circuit-ai/blob/claude-v1-hand/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_lang/digest.txt)
  is a hard counterexample. On fresh sessions the looped circuit
  with the hold switch got zero exact answers to questions about
  supplied facts on all three seeds. GRU scores were 66.82%, 0% and
  49.72%. Starting from rest after continuous practice is a confound.
  These are different inputs and training conditions from I1R.
* **Character evidence.** [Claude's CL5](https://github.com/Bosonoo/hybrid-circuit-ai/blob/3a94d940dbe18769f8d2ebf7ba5f8379da70e102/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_lang5/digest.txt)
  traded some of the cascade's width for a stateless addition.
  Mean recall on told facts was 55.31% in the original cascade,
  52.25% with circuit attention, 52.40% with a small transformer,
  53.53% with a plain network. The width trade matters.
  [Claude's CL6](https://github.com/Bosonoo/hybrid-circuit-ai/blob/3a94d940dbe18769f8d2ebf7ba5f8379da70e102/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_lang6/digest.txt) gave
  a cascade 6,144 changing links. On the same format of questions
  it got 78.04%, 76.67% and 83.77% against 56.14%, 55.85% and
  53.95%. Clearing the changes at line ends took each run to zero.
  These are separate studies of the smaller character models.
  They do not establish that attention always loses to a circuit.

## What still needs proving

The next model needs a reliable transition from speech to tracing,
robust updates when an introduction changes, and memory of old facts
after the second night. Earlier [routes](round2/results/Y1R/digest.txt),
[two clues](round2/results/Z1R/digest.txt) and [clicks](round2/results/J2R/digest.txt)
highlight the cost of keeping multiple actions ready at once.
[Typing](round2/results/K2/digest.txt) in a disposable text field
worked in a separate extension of J2R. The circuit completed
382 / 364 / 380 of 384 clicks with correct text after a second
request. The GRU got 4 / 92 / 116. Neither reliably understood
new ways of requesting an action. No operating-system input is enabled.

The researcher chooses the circuits, memory arrangement, message
boundaries, pixel sampling, training examples and action demonstrations.
The model learns what to say and how to act inside that setup.
[Circuit Companion](round2/README.md#circuit-companion) opens B1.
The earlier Circuit Desk still uses I1R. All six packaged models
passed [the local speed and state checks](round2/results/B1p/digest.txt).
There are no model files on this branch.
