# Proposal: teaching a hold point to write, then seal (11 December 2026, 10:23 am)

Status: **proposal only, not approved to run.** The owner asked for it to be written up. Run it after circuit E's
conversation practice and the vision rerun are reported, not instead of them. Before any code, copy the marks and
predictions below into a new `pass_marks_write_and_seal.txt`, time-stamped, as usual.

Origin: a review of the memory results by another model (Gemini), sent the design and results of this bench. Its
second reply proposed a four-arm test. This proposal adapts that test to this bench's rules: three seeds, a
same-size standard network as the ceiling, and marks written before the run. Where we disagree with that review, it
is noted at the end.

(11:29 am) Two notebook tests were added at the end, N1 and N2, at the owner's request. (11:58 am) A third, N3,
a paged notebook with a map, was added the same way. They are separate
experiments on circuit E's notebook, not part of the seal test.

## Why

What has been measured so far (`pass_marks_memory_density.txt`, `pass_marks_hold_points.txt`, `proposal_answer_fix.txt`):

- **Keeping charge works.** A shut switch keeps 0.9 V for 1 s within 3e-7 of its leak curve, and the High-Z part
  kept 81-87% through 60 s of silence.
- **Using it does not.**
  - Every network so far stored the string as activity timed to the practised 10-beat gap. Stretched to 1 s without
    retraining, both the circuit and the GRU kept 0-3 bits.
  - The hold points' switches never learned to shut: openness was 0.43-0.83 both during the string and during the
    gap.

The review adds a reason, and it fits our setup. The hold switches started about half open: each one opens as
inner point j rises past a threshold of 0.3-0.7, and inner points rest near 0.5. A switch that starts open is in a
dead zone. Over a long gap with openness s, a stored offset decays as exp(-Λ), where Λ grows with s and the gap
length. The gradient that would shut the switch is proportional to Λ(1 - s)e^(-Λ), so it vanishes on long gaps
before anything survives to be rewarded.

LSTMs had the same problem. The standard fix was to start the "keep" gate almost fully on, so memory survives from
the first update and training only has to learn when to open it.

Two more gaps in the old test:

- **The gap was silent.** A network can pass a silent gap by going quiet everywhere, which is not holding.
- **All gaps were one length.** So holding still never paid.

## The task

`memory_density.py`'s store task (16 symbols, 4 bits each, one per 20 ms beat), at **load 8** (32 bits offered;
earlier best 13.8-15.2 bits with hold points), with three changes:

1. **A store lane.** It is lit with each symbol of the string to keep. Symbols arriving without it are distractors,
   on the same 16 lanes. So the network must open its stores on the store lane and keep them shut otherwise. Without
   this the task cannot say which symbols to keep. (The review proposed distractors but did not say how the network
   tells them apart.)
2. **Distractors in the gap.** On half of the practice strings, each gap beat carries a random symbol with chance
   0.2 (no store lane).
3. **Gaps that grow in stages.**
   - Stages: 0.2 s → 0.5 s → 1 s → 2 s (10 → 25 → 50 → 100 beats).
   - The run moves on a stage when held bits at the current gap reach 75% of its best at 0.2 s, or after 1,500
     updates in a stage.
   - A quarter of each batch repeats earlier stages.
   - At most 6,000 updates of 64 strings in all, 2 and 4 steps a beat mixed, scored at 4.
   - Practice stops at 2 s on purpose. The longer tests below are never practised, which shows whether the network
     learned to hold or learned a timing.

No noise in practice. Noise is tested only, without retraining.

## Arms

All arms have 16 inner points and 16 hold points (or the same count of trainable numbers), three seeds each.

| Arm | What it is | What it tests |
|---|---|---|
| 1 | `hold_points.py`'s circuit as it is (switch = links × sigmoid(a·v_j + b), starting about half open), on the new task | Whether the new practice alone is enough |
| 2 | Arm 1, but each switch starts shut: about 0.005 open at its inner point's rest voltage, at least 0.5 open when that point is fully up (for example a = 12, threshold 0.94) | The dead zone: does starting shut let it learn to open for a write? |
| 3 | Arm 2, but the switch can reach exactly zero: openness = clamp(a·v_j + b, 0, 1), with a smooth stand-in gradient below zero, (1 + γ\|u\|)^-2, so a shut switch can still learn to open | Whether a leak of exactly zero and a working gradient matter |
| 4 | Arm 3, plus positive self-feedback on each hold point (its own voltage opens a pull-up when high and a pull-down when low, links that do not pass through the switch). The feedback gain is 0 for the first half of practice, then raised steadily until each point snaps to 0 or 1 | Whether 1-bit latches beat analog levels under noise |
| 4c | Arm 4 with the full feedback from the first update, seed 1 only | Control: the review predicts this fails to train |
| G | `NoisyGRU` with the same number of trainable numbers, its update gate started at "keep" (bias +3) | The ceiling, given the same fix |

Arm 4 warning (from the review): if the feedback ends up stronger than the strongest write, a point can no longer be
written. Report the largest write conductance against the feedback conductance at the end.

## Tests

No retraining. 2,048 strings, or 1,024 for the 60 s test, at 4 steps a beat. Bits by Fano's bound, as before.

- **T0**: 0.2 s quiet gap. This is the base capacity.
- **T1**: 10 s quiet gap (500 beats).
- **T2**: 60 s quiet gap (3,000 beats).
- **T3**: 2 s gap carrying 20 distractor symbols at random beats.
- **T4**: 5 s quiet gap with 0.01 V noise per beat on every point.
- **Switch openness**: the median during gap beats (quiet and distractor), and the largest during store beats.

## Marks (draft; every seed must pass)

- **Validity:** every arm holds at least 12 bits at T0. Otherwise the new practice broke basic storage, and that arm
  says nothing about sealing.
- **S1, sealed:** median openness during the gap is under 0.01, and the largest openness during store beats is over
  0.5.
- **S2, long silence:** T1 keeps at least 80% of T0's bits, and T2 at least 65%.
- **S3, distractors:** T3 keeps at least 70% of T0's bits.
- **S4, noise:** T4 keeps at least 90% of T0's bits. For arm 4 against arm 3, the review's mark is a loss under 2%;
  report it.

## Predictions (chance every seed passes; ours, then the review's)

| Arm | S1 | S2 | S3 | S4 | The review's prediction |
|---|---|---|---|---|---|
| 1 | 10% | 15% | 10% | 30% | fails; openness stalls at 0.05-0.20; under 25% kept with distractors |
| 2 | 40% | 45% | 25% | 35% | passes 10 s silence; under 40% kept with distractors |
| 3 | 55% | 55% | 45% | 40% | passes S1-S3; 80% or more at 10 s; 70% or more with distractors; loses 10% or more to noise |
| 4 | 45% | 50% | 40% | 45% | as arm 3, plus under 2% lost to noise; 0.85-0.95 bits a point |
| 4c | - | - | - | - | fails to train |
| G | (no switch) | 35% | 40% | 50% | not included |

Our reasons for lower numbers than the review's:

- Starting shut fixes the gradient but not the wiring. Switch j is still driven by inner point j, which also has to
  take part in everything else.
- Annealed feedback can disturb what the switches have already learned.

## A cheaper check to run first (eval only, minutes)

The stream network falls back to earlier subjects in long sessions: 18% naming in session against 76% fresh. The
review offers a second explanation besides "no sense of which note is newest". The notebook writes a note on every
character, so a subject mentioned three times has about three times the notes, and so about three times the
attention.

Rerun `stream_shared`'s long-session test and record, for each answer that names the wrong subject:

- how many notes belong to that subject and to the asked subject;
- how old each subject's notes are;
- how much of the copy path's attention went to each.

If note count predicts the wrong answers better than age does, the fix is to merge a note into an existing one when
its key matches closely, not to add note ages. If age predicts better, add note ages as the review describes:

- an amount added to each note's match score, scaled by a query node;
- age counted in characters written, not in seconds, so a pause does not erase the order.

## Cost and where it runs

- The processor only: these circuits have 32 points. It can run beside the GPU work.
- 16 runs.
- Sequences are 3-4 times longer on average than `hold_points.py`'s, which took 15-72 min a run. So about 1-4 h a
  run, roughly 6-10 h in all with four at a time.
- The 60 s tests add a few minutes a run.

## Code plan

- A new `seal.py`, importing `memory_density.py` and `hold_points.py` unchanged. It holds:
  - the task with a store lane, distractors and stages;
  - switch versions for arms 2-4 (start shut, exact zero with a stand-in gradient, annealed self-feedback);
  - the keep-biased GRU.
- Selftest first:
  - a shut switch passes exactly 0 conductance;
  - the stand-in gradient is not zero below the threshold;
  - a latch at full feedback holds 0 and 1 through 60 s with 0.01 V noise;
  - distractor beats never light the store lane;
  - arm 1 on the old task (no store lane, no distractors, 10-beat gap) gives `hold_points.py`'s numbers.

## Where we disagree with the review

- **It took the density test as proof of a storage ceiling.** That test failed its own validity mark, and both
  networks held less as the string got longer. A store with a fixed size would level off instead, so that points to
  practice failing. We agree with its larger point: holding a voltage is not the same as looking up and copying a
  word. The notebook and copy path exist for that reason.
- **It says the non-negative weights make a selective write mathematically impossible.** That is too strong: gate
  signals can be effectively zero (links start near 1e-13). The real limit is that a link follows one gate signal,
  so "write this value into this slot" needs an in-between node or a series link. The hold points already have a
  soft series switch.
- **Noise and energy.**
  - On the FPGA board the circuit is emulated digitally, so it has no analog noise.
  - Thermal noise on 1 pF is about 0.06 mV, so 0.01 V a beat is not optimistic.
  - The simulator's units are not physical, so Joules from it can only compare these arms with each other, not with
    digital chips.
  - The energy comparison is left out here.

## Added 11 December, 11:29 am: two notebook tests (the owner asked for them to be added)

These came from discussing another design: a model sitting in-line on a looped wire, with the computer at the other
end as its memory. On the board, the wire between the circuit and its notebook already is that loop, so most of the
idea is already built. Two parts are new and testable:

- N1: the circuit chooses what to write.
- N2: the store is much bigger.

Both come after the cheaper check above, because that check says whether repeated notes cause the long-session
drift.

### N1. The circuit decides when to write

Now a note is written after every character heard, and old subjects crowd out new ones. The stream network names
the subject 18% of the time in a session against 76% fresh.

- **Change:** one extra inner node, the write node.
  - Write strength u = sigmoid(a · v_write + b), the same gate form as every link.
  - It starts at a = 8, with b set so u is about 0.95 at rest, so the network begins as E.
- **In training:**
  - Every note's weight, in the lookup and in the copy path, is multiplied by the u it was written with (log u is
    added to its match score).
  - A cost of 0.02 × mean u per character is added to the loss, so writing is not free.
- **When talking and in tests:** a note is written only when u > 0.5, and the ring of 256 moves on only when a note
  is written, so 256 notes reach further back.
- **Arms:**
  - E plus the write node, practised from circuit E's trained network for 350 more updates of 12-turn runs.
  - E with the same 350 extra updates and no write node, so extra practice is not mistaken for the switch.
  - The same pair on H (GRU plus copy path), which trains in minutes, to check the result is not specific to the
    circuit.
- **Marks** (seed 1 first; seeds 2 and 3 only if seed 1 passes):
  - W0 (validity): writing only when u > 0.5, with the ring moving on only at writes, names the subject and the
    follow-up subject within 3 points of the same network with soft writes. If not, the switch learned something the
    tests do not use, and nothing else is judged.
  - W1: it writes on at most half of the characters heard.
  - W2: naming, follow-ups and in-session naming each within 3 points of the control, or better.
  - W3: in the 60-turn session, naming in the last round of 12 is at least 10 points above the control's.
- **Reported:** where it writes (word starts, subject words, never in silence?), and how many notes are in use after
  60 turns.
- **Predictions:** W0 70%, W1 60%, W2 50%, W3 25%.
- **The risk:**
  - If the cost is too weak, u stays open everywhere; if it is too strong, u shuts everywhere.
  - One declared revision: the cost × 4 or ÷ 4, depending on which way it failed.

### N2. A notebook 16 times bigger

At 20 ms a character, reading a note from the board's memory chip or an SD card takes less than one character, so
delay is not the limit for a large store outside the circuit. Size is: 256 notes is about the last two or three
turns.

- **Eval only first:**
  - Use the trained circuit E and H, with the ring raised from 256 to 4,096 notes, and no retraining.
  - In code this is `start(B, ring=4096)`, and H's window in `seq_copy` likewise.
  - Compare with the same networks at 256.
- **Tests:**
  - **The 60-turn session as it stands.** Its subjects repeat every 12 turns, so it measures crowding: whether
    thousands of old notes pull answers towards earlier subjects. It does not measure reach, because each question
    contains its own subject.
  - **A new recall-at-distance test:** a never-seen subject, then k other turns (k = 1, 4, 16 and 40), then a
    question that points back to it. Only the notes can answer it.
    - The code step first checks that the conversation data has a phrasing that points back past the last turn.
    - The test and its marks go into the pass-marks file before any run.
  - **Reported:** how much of the copy path's attention lands on notes older than 256.
- **Marks:**
  - B0 (validity): at 256 notes, recall at k = 16 is at most 10%. If it is higher, the notebook is not the limit and
    the test is moot.
  - B1: at 4,096 notes, recall at k = 16 is at least 70% of recall at k = 1.
  - B2: at 4,096 notes:
    - naming and follow-ups at the usual distance are within 3 points of 256 notes;
    - naming in the last round of the 60-turn session is no more than 5 points lower.
- **Predictions:** B0 75%, B1 30%, B2 40%.
  - Our guess is crowding: the lookup has only ever practised choosing among up to 256 notes, never thousands.
  - Repeated subjects add more competing notes, the same concern as the cheaper check above.
- **One declared revision, if B1 fails from crowding:**
  - Retrain H only (it is fast) on 40-turn runs with 4,096 notes, nothing else changed.
  - Retrain circuit E only if H then passes.
- **For the board:**
  - 4,096 notes of 8-bit keys and values (32 of each) plus each note's next character come to about 270 KB.
  - That fits easily in the board's 32 MB memory chip.
  - If B1 passes, a large store outside the circuit is worth building. If it fails, N1 or merging notes comes first.

### N3. A paged notebook with a map (added 11:58 am, at the owner's request)

This came from the owner's idea of combining Apple's "LLM in a Flash" paper with the wire loop: a constantly
streamed map of where the model can fetch anything it needs, from the SD card or any other part.

- **The paper:** it runs models too large for working memory by keeping weights in flash and fetching only what the
  next word needs. It does three things:
  - predicts which parts will be active, and fetches only those;
  - keeps recently used parts close;
  - stores together what is used together, so one read brings it all.
- **Here, the thing fetched is notes, not weights.** Circuit E's 2.1 million links (about 2-8 MB) already fit in the
  board's 32 MB memory chip.
- **Our limit is choosing, not delay.** At 20 ms a character, every store answers within one character if asked one
  character ahead: the chip's memory, the board's memory chip, its flash chip, an SD card (about 1-5 ms a read), and
  the PC over the cable. N2 is expected to fail from crowding, and a map that narrows the search first is the answer
  to crowding.

**The design.** The whole map cannot be streamed into 32 recall lanes, so the map lives in the host (the FPGA's
logic beside the store), and the circuit streams its query out as now.

- **The store:**
  - up to 65,536 of the network's own notes;
  - grouped in pages of 256 notes, in the order written;
  - each page has a summary key, the mean of its notes' keys, kept by the host.
- **Each character:**
  - the query is matched against every page summary;
  - the 2 best pages arrive one character later, as from an SD card;
  - the lookup and the copy path then see the usual ring of the latest 256 notes plus those 2 pages, 768 notes in
    all.
- **The match-strength line:** the host also returns how strongly the best page matched. This is a "feeling of
  knowing": something relevant exists, before the details arrive. In part 1 it is logged, not fed in.
- **For the board:**
  - a note is about 65 bytes, so a page is about 17 KB, and 65,536 notes about 4.3 MB, which still fits in the
    memory chip; an SD card is needed beyond about 500,000 notes;
  - in an SD card's slowest mode, about one page arrives per character;
  - each page is stored in one piece, so one read brings it whole (the paper's third idea).

**Part 1 (eval only):**

- Use the trained circuit E and H, with no retraining.
- Run N2's recall-at-distance test, extended to k = 1, 4, 16, 40, 100 and 200 turns back. A 200-turn session is
  about 20,000 notes, or about 80 pages.
- Conditions:
  - the plain 256-note notebook;
  - N2's flat 4,096 notes;
  - paged, as above;
  - paged with an **oracle**, where the host always fetches a page holding the asked subject's notes. The oracle
    separates "the map chose wrongly" from "the network cannot use an old page".
- **Fetch delay (added 12:06 pm, at the owner's request):**
  - Every paged condition, the oracle included, is run with pages arriving 1, 5 and 25 characters after they are
    asked for. That is about 20 ms (the board's memory chip), 100 ms (a busy SD card or the PC) and 500 ms (a
    network).
  - P0-P4 are judged at 1 character.
  - In a conversation the subject word is heard several characters before the answer starts. A page asked for then
    can still arrive in time, even though this network never practised asking ahead.

**Marks:**

- P0 (validity): the plain 256-note notebook recalls at most 10% at k = 16 (as N2's B0).
- P1 (using a fetched page): with the oracle, recall at k = 40 is at least 70% of recall at k = 1. If not, the
  network cannot use old pages without practice, the map is not judged, and part 2 comes next.
- P2 (the map finds the page): for questions at k ≥ 16, a page holding the subject's notes is among the 2 fetched at
  least 80% of the time. Chance is about 2 in 80.
- P3 (recall through the map): at k = 40 and k = 200, recall is at least 70% of recall at k = 1.
- P4 (no harm nearby):
  - at k = 1, within 3 points of the plain notebook;
  - in the 60-turn session, last-round naming no more than 5 points lower.
- P5 (asking ahead; judged only if P3 passes): at a 5-character delay, recall through the map at k = 40 is at least
  80% of the same at 1 character.
- **Reported, not marked:**
  - recall at every delay, 25 characters included;
  - which pages were fetched, by k;
  - whether the match-strength line separates right answers from wrong ones;
  - the comparison with N2's flat 4,096 notes.

**Predictions:** P0 75%, P1 55%, P2 30%, P3 20%, P4 55%, P5 45% (given that P3 passes).

- Our guess is that a time-ordered page's mean key is blurred: a subject's few notes are averaged with 250 notes of
  other text.
- If N1 shows the network can learn to write only notes that matter, pages would become clearer. That is one reason
  to run N1 before N3.

**One declared revision:** pages by topic instead of by time.

- Each new note joins the page whose summary it matches best.
- A new page starts when no page matches above a threshold, fixed in the pass-marks file.
- Nothing else changes.

**Part 2 (only if P2 passes and P1 fails, or P3 fails):**

- Practise H with the paged store in the loop: 40-turn runs, pages arriving late, and the match-strength line fed in
  as an input.
- Then circuit E, if H passes.
- **The method, training from hindsight** (added 12:06 pm, at the owner's request):
  - Page choice comes from a separate set of 32 fetch-query nodes, so the lookup's own query is left alone.
  - After each character, it is known which page the lookup and the copy path actually drew on. In practice this is
    measured with a lookup that can see the whole store, which is affordable in simulation.
  - Shifted back by the fetch delay, that page is the target for the fetch query at that earlier moment: "this page
    should have been asked for then".
  - The loss is cross-entropy over the page summaries' scores. Characters where the latest 256 notes already held
    most of the attention are skipped, since there was nothing to fetch.
  - No gradient has to pass through a store or a fetch. Learned prefetchers are trained this way, from recorded
    access patterns.
  - The delay is drawn from 1, 5 and 25 characters, and fed in on one input line, so one network can serve a fast
    or a slow store. A delay of 10 characters, never practised, is reported.
- Its marks are written then.

### Order and cost

- **Order:**
  1. The cheaper check above (minutes).
  2. The N2 eval (under an hour, on the GPU or the processor).
  3. N1.
  4. N3 part 1 (eval only). On the GPU, circuit E's 200-turn sessions take minutes to an hour a condition; H's
     take minutes.
- **N1's cost:**
  - Circuit E's 12-turn updates take 14-26 s, so each 350-update arm is about 1.5-2.5 h.
  - The H pair takes minutes.
- **When:** all of it after circuit E's conversation practice and the vision rerun are reported, like the rest of
  this file.
- **Code:**
  - A new `notebook_tests.py`, importing `remember.py` and `stream.py` unchanged.
  - N2's first step needs no training code.
  - N3:
    - A subclass in `notebook_tests.py` that adds the fetched pages to the notes the lookup and the copy path see.
    - Selftest: with no pages fetched, it equals `remember.py`'s own step exactly.
    - Selftest: no page is ever fetched from the future.
