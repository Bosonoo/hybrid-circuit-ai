# Before v1: the experiments to add to the list (11 December 2026, 3:30 pm)

Status: **written up at the owner's request, for the agent running the bench (Gemini) and the owner.** The owner
asked for these to go on the list of experiments to run before the v1 proposal (the cloud run). As with every
proposal in this folder (handoff rule 11): ask the owner before starting each one, and which order they want. The
order below is a recommendation.

Written by Claude in a separate chat with the owner, after reading the repository at commit `a45bb6f`, the vision
results of 3:08 pm, and Gemini's `PRE_CLOUD_PLAN_11_DEC.md` (3:20 pm) with the pass marks it has already written
(`pass_marks_layered.txt`, `pass_marks_timing.txt`, `pass_marks_write_and_seal.txt`). Nothing else in the repository
was changed.

**Read this beside `PRE_CLOUD_PLAN_11_DEC.md`.** The next section ("How this fits the plan already running") says,
item by item, what is already registered there, what this file adds, and which wave each new item fits into.

**The goal (the owner, 12 December, 1:50 am).** v1 is an always-on companion, a pet that lives on the owner's
computer. It is not a general assistant like ChatGPT or Claude, and it is not meant to write code.

- It is grounded, and thinks and reasons at its own level.
- It moves the mouse, and chats naturally and consistently.
- It lives in one continuous stream, with no data cut into chunks that start fresh.
- Its time while the owner is away is a goal in itself: it gets bored and draws something to show them, practises its
  drawing, or reads the web to learn things useful to its owner in particular.

The order in "Pet-first order" (after the Y experiments) follows from this.

---

## What the owner wants v1 to be (from 5 to 11 December)

- **Circuit-first.** Mouse control and drawing first; language to communicate.
- **Stateful and continuous.** It runs all the time, stays quiet until something needs doing, and carries on across
  restarts.
- **Learns as it goes.**
  - A correction sticks.
  - It practises by itself (look up pictures of a pig, try to draw one, get better).
  - It grows when it needs to.
- **One network for every kind of signal**, with nothing borrowed from another model's eyes or ears.

## Where things stand (the reason for this list)

- **Every network that talks or sees today is a GRU standing in for the circuit.**
- **The circuit is behind a same-size GRU on every head-to-head:**
  - step 1: 1 mark of 11 at standard practice, 2 with more practice;
  - text: 1.203 against the 2-layer GRU's 1.101 bits per character;
  - conversation: circuit E passes 6 of 7 marks, H passes all 7 at three seeds.
- **Each circuit update is about 5× slower.**

So the list answers four questions, in order:

1. Can the circuit train as fast as a GRU without losing quality? Does its physical time give it anything a GRU
   lacks?
2. Can it do the main goal: point, see, draw?
3. Do the memory and learn-as-it-goes parts work: told facts, corrections, sleep, growth, choosing what to practise?
4. How big should v1 be, and what should it learn from?

## Working rules (as the handoff)

- Marks and predictions first, in a new `pass_marks_<name>.txt`, time from `Get-Date`. One declared revision. Three
  seeds, seed 1 first. A same-size GRU beside every circuit. Selftest before training.
- The card: at most 5 jobs, check free memory first, a `--gpu-mem-gb` cap on every job. Never run vision practice
  beside a busy circuit job.
- Processor jobs: set `KMP_BLOCKTIME=0`; up to 10 at once.
- Networks, transcripts and notebooks are kept outside the repository (`~/Documents/data/...`). Write `~` for the
  home folder in every file.
- The seven fingerprinted files stay untouched. New arms go in new files. Register an arm in `remember.py`'s
  `build()` only when no `remember.py` job is running.
- **None of these experiments gives a network the real mouse, the real screen or the internet.**

---

## How this fits the plan already running (`PRE_CLOUD_PLAN_11_DEC.md`)

**Already registered by Gemini.** Run them as registered; this file only adds to them.

| Gemini's item | Here | What this file adds |
|---|---|---|
| Wave 1.1: stream-fault and circuit E drift check | A2, step 1 | Step 2: the fix, specified |
| Wave 1.2: notebook N2 and N3 Part 1 (eval) | D3 follows on | Told facts and corrections on top of a bigger notebook |
| Wave 1.3 and 2.7: timing, Part A, and H-dt | C1 | The same eval on the fastest layered arm |
| CPU 4: fixed-start growth check (`b2_fixed_check.py`) | E1 follows on | Many skills in a row, and growing only when needed |
| CPU 5: write and seal (`seal.py`) | D1 | Nothing; D2 is a separate test of the owner's idea |
| Wave 2.6: layered L and L2, and the precision check | B1 | Arms LS and L2S (the speed switch), completing the rematch's 2 × 2 in layered form |
| Wave 3: circuit pointer, spring hand Part A | C2, C5 | Build the pointer on the layered engine if it is fast; C3 and C4 follow it |
| Wave 4.10: the rematch, one step at a time | B1 | Needed only if no layered arm passes the speed mark |
| Wave 4.11: local data scaling (25 / 50 / 100% of the 19.4 MB file) | F2 follows on | The larger curve, if the local one looks good and the owner approves the download |
| Wave 5: the pre-cloud report | The v1 gate below | A gate fixed in advance for its verdict |

**New here, and where each fits into Gemini's waves.**

| New item | Fits into |
|---|---|
| A1 (contractivity), A3 (analog robustness) | Wave 1: eval only |
| B2, D2, E2, E3, E4 | The processor track |
| D3, then D4 (H runs) | The processor track, after Wave 1.2 |
| E1 | The processor track, after the fixed-start growth check |
| C3, C4 | Wave 3. The GRU parts can run any time the card is free of circuit jobs |
| F1 | A new step between Wave 4 and Wave 5 |
| F3 | Wave 4: generating on the card, H runs on the processor |
| F2 (larger curve) | After Wave 4.11, with the owner's OK for the download |

---

## The list, in recommended order

Chance = my chance that the main mark passes on every seed. "Don't know" means I can't estimate it with any
confidence; those are run because either answer changes the plan.

| # | Experiment | What it decides | Where, cost | Chance | Status |
|---|---|---|---|---|---|
| A1 | Is the circuit contractive? | Which way to train the circuit in parallel | Eval only, about 1 h | Don't know (35%) | New |
| A2 | The old-subject fault: the check, then the fix | Why older subjects win, and the fix for circuit E and the stream | Minutes, then about 1 h runs | Even (55% stream, 45% E) | Check registered (Wave 1.1); fix new |
| A3 | Analog robustness | What mismatch, rounding and noise cost | Eval only, 1-2 h | Reported, no mark | New |
| B1 | The layered circuit, completed with a speed switch | Whether the circuit trains at GRU speed without losing quality | Card, about 1 h a run if fast | Speed likely (85%); quality even (30% passes everything) | L and L2 registered (Wave 2.6); LS and L2S new |
| B2 | A receptor bank and the cell's settings | Whether the gap to the GRU on squeezed inputs is the cell or its settings | Processor, about 2 h | Likely on the level code (70% above 60%); unlikely elsewhere (20%) | Run on Modal, 11 Dec, with B2b: see the result under B2 |
| C1 | Timing | Whether physical time beats a time-aware GRU | Card, a few hours | R4: 30% | Registered (Waves 1.3 and 2.7) |
| C2 | Circuit pointer | Can the circuit point | Card | 35% | Wave 3; its condition is now met |
| C3 | The pointer at real screen rates | Works at 60 Hz, 30 Hz, with dropped frames | Card, about 3 h | Don't know (45%) | New |
| C4 | Seeing things that don't move | A fix for 0% on targets there at power-on | Card, about 2 h | Even (55% best arm) | New |
| C5 | Spring hand Part A, then crossing stage 1 | v1's motor lines; first drawing | Card | As the proposals | Spring hand in Wave 3; crossing after it |
| D1 | Write and seal | Holding through silence | Processor | As the proposal | Registered (processor track 5) |
| D2 | Silent background memory (the owner's "neurons refill" idea) | Whether a fading trace can hold one thing while the network is busy | Processor, 6-10 h | Don't know (45%) | New |
| D3 | Told facts, corrections, "I don't know", restart | Whether corrections stick within and across sessions | Processor, a few hours | Even | New |
| D4 | Sleep: from the notebook into the weights | Whether told facts become permanent without wiping old skills | Processor, about 5 h | Even (55%) | New |
| E1 | A week of new skills | New skills without losing old ones; growing only when needed | Processor, about 4 h | Retention likely (70%); growth even (55%) | New |
| E2 | Fifty days: does it keep learning? | Loss of plasticity, and recycling unused nodes | Processor, about 5 h | Don't know | New |
| E3 | Choosing what to practise | Learning progress as its own drive | Processor, about 3 h | Avoids the impossible 75%; beats random 40% | New |
| E4 | Learning inside the circuit | A local three-factor rule for drift | Processor, about 2 h | Unlikely (30%); optional | New |
| F1 | One network, one stream, many skills | The v1 recipe at toy size | Card, about 4 h a seed | Even | New |
| F2 | A scaling curve on this PC | v1's size | Card, hours; 1.92 GB download needs the owner's OK | Even (40%) | Extends Wave 4.11 |
| F3 | A teacher-data pilot | v1's data | Card and processor, hours | Even (50%) | New |

**Two lanes at once, following Gemini's waves.** The card and the processor can work in parallel:

1. **Wave 1, eval only:** Gemini's three items, plus A1 and A3.
2. **Card:**
   - Wave 2: B1 (L, L2, then LS, L2S);
   - Wave 3: C2 on the layered engine, then C5's spring hand, then C4 (not beside a circuit job), then C3;
   - Wave 4: A2's fix, F3's text generation, Gemini's local scaling;
   - then F1, then F2 if approved.
3. **Processor, at the same time:** Gemini's growth check and `seal.py` → B2 → D2 → D3 → D4 → E1, E2, E3 → F3's H
   runs → E4.

That is roughly two weeks of PC time if most of it goes as expected.

## Added 12 December, after the overnight results (12:55 am)

**Where the list stands.**

- **Done:**
  - A2's check (Wave 1.1). E's wrong-subject answers come from crowding and age together; H's slips come from age.
  - C1, timing. R3 passed. R4 failed: the time-aware GRU H-dt beat the circuit.
  - D1, write and seal. No circuit arm passed validity.
  - N2 and N3 Part 1. Bounded pages cure crowding; nothing recalls across turns without practice.
  - B2 and B2b. The receptor bank closes the squeezed-input gap at 4,000 updates.
- **Running:**
  - On the PC: B1's L and L2.
  - On Modal: C2 seed 1, C5 Part A (arms S-mj and H), the local scaling check, and B2c, the rest of step 1 at
    4,000 updates. See `MODAL_RUNS_12_DEC.md`.
- **The v1 gate's second item** passes on the letter (R3), but H-dt matches it. Read it as not met.

The five experiments below are new (named Y so that they clash with no mark).

### Y1. H-dt through every conversation mark (eval only, card, minutes)

H-dt is now the strongest candidate for v1's core.

- It is H's size, and steps only when a character arrives.
- At a 60 s pause it names the subject 88-92% of the time, with no steps during the silence.
- On uneven typing it holds 46-74%, where H and E collapse.

It has only been scored on the timing tests. Run, on its three checkpoints, unchanged: remember.py's tests (M1, M2,
C1, T1, S1, S2), the 60-turn session (SESSION x 5), and notebook_tests.py's paged condition.

- **Y1:** H-dt passes every mark H passes, on every seed, and its 60-turn round-5 naming is within 5 points of H's.
  Prediction 70%.

### Y2. Uneven typing, practised (card, about 4 h a seed)

H-dt held 46-74% on 20-200 ms gaps between characters, which it never practised. Train it again with such gaps on a
quarter of practice turns, nothing else changed.

- **Y2a:** uneven typing within 5 points of regular typing.
- **Y2b:** regular typing and the 60 s pause within 2 points of H-dt.
- Prediction 65%.

### Y3. Recall across turns, practised, with pages found by learned keys (card, hours)

N2 and N3 Part 1 found three things:

- no network recalled a subject from 16 or more turns back (0-2%), because none had practised it;
- averaged page keys found the right page under 2% of the time;
- 768 active notes (the latest 256 and two fetched pages) cured crowding.

The test:

- **Practice:** H-dt on sessions where a question points back 1 to 40 turns.
- **Notebook:**
  - pages of 256 notes, each with a learned key: a small network trained to score pages against the query, by
    which page held the subject asked about;
  - the latest 256 notes and the top two pages active.
- **Y3a:** recall at 16 and at 40 turns back is at least 70% of recall at 1. Prediction 35%.
- **Y3b:** the right page is among the top two at least 80% of the time from 16 turns back. Prediction 45%.
- **Y3c:** no harm nearby (N3's P4).

This is the base that D3, told facts and corrections, needs.

### Y4. The eye steps only when something changes (card or Modal, about 1 h a seed)

The event GRU ticks every 20 ms even when nothing on screen moves. In the manner of H-dt:

- step only on ticks that carry events, with log(time since the last step) as one more input;
- add a slow heartbeat (say once a second), so that a still target is not forgotten.

Marks:

- **Y4a:** V1, V2 and V3 within 2 points (0.1 px for V1) of the event GRU, on every seed.
- **Y4b:** at most a tenth of the ticking GRU's steps in each idle second.
- Prediction 60%.

Why: a model left running beside a mostly still screen should cost almost nothing while nothing happens.

### Y5. Analog tolerance, the circuit's hardware line (processor or Modal, minutes)

The circuit's remaining case is cheap analog hardware.

- **Networks:** trained toy-bench networks, tested without retraining: B2b's RB on the level code, step 1's labelled
  lanes, and the GRU on the same tasks.
- **Faults:**
  - conductance errors of 5, 10 and 20%;
  - capacitor spread of 10 and 20%;
  - comparator offsets of 10 and 20 mV;
  - weights rounded to 4 and 6 bits.
- **Y5:** at 10% conductance error and 6-bit weights, the circuit keeps at least 90% of its score. Report the GRU
  beside it. Prediction 50%.

### Re-aimed, not new

- **D3, D4, E1, F1:** use H-dt with the paged notebook instead of H or E. Add A2's fix if Y1 shows drift.
- **A2's fix** (notes weighted by age, no duplicate notes): run it on H-dt.
- **Parked:**
  - D2, because voltages do not hold memories (D1);
  - C3, because the timing advantage went to H-dt (re-aim it at the event GRU if wanted);
  - B1's LS and L2S, unless L2 comes within 3 points of H;
  - A1 and E4.

## Pet-first order (12 December, 2:00 am)

**What the goal changes:**

1. **How v1's core is judged:** by the companion loop (one stream, memory across days, the mouse, doing things on
   its own), not by bits per character. Scaling (F2) and number precision matter only for what training costs.
2. **Time while the owner is away** gets its own tests, about what the pet does then, not only about costing little.
3. **One continuous stream:** train and test without resets, and without windows that start fresh.

**Two new experiments:**

- **Y6. A day in the stream.**
  - One network runs for hours to days of simulated time and is never reset. Talk, silences, mouse tasks and its own
    activities are mixed together.
  - At the end it must still answer and point as well as at the start.
  - It is trained on one continuous stream (state carried across, backpropagation cut every so often), against the
    same network trained on windows that start fresh.
  - A toy-bench version (synthetic tasks) can run on Modal; a conversation version needs this PC's data.
- **Y7. Something to do when alone.**
  - After a long silence, the network starts an activity of its choosing (drawing, practice, reading) and keeps a
    note of it.
  - It stops when the owner speaks, and mentions what it did in its first reply ("I drew you a cat").
  - Marks: it starts something within a set time of silence; it stops within a second of the owner speaking; it
    names the activity in its first reply.

**The list in pet-first order:**

1. **The stream:** Y6, then F1 (one network, one stream, many skills).
2. **Initiative:** Y7, with E3's learning-progress chooser as "boredom" (what to practise next).
3. **Drawing with the mouse:** shapes drawn with the button held while the eye watches, then practice alone that
   improves them (my vision E5; crossing stage 1).
4. **Memory:**
   - Y3 (recall across turns), D3 (told facts and corrections), A2's fix (note age, no duplicates);
   - D4, sleep consolidation, which can happen while the owner is away.
5. **Growth over weeks:** E1 (grow when a skill stalls), E2 (plasticity).
6. **Mouse and eye:**
   - the circuit pointer and the spring hand (both running);
   - the eye design (periphery and fovea);
   - Y4, watching cheaply, so that more of the machine is free for the pet's own activities.
7. **Reading the web.** A 32 x 32 eye cannot read a page.
   - The page's text comes into the stream as text, and the mouse does the navigating.
   - What it learns goes into its notebook.
   - Test: it learns a fact from a page, and tells the owner later when asked.
8. **Lower:**
   - data scaling and precision (cloud cost only);
   - the layered circuit's speed (only while the circuit is in the running);
   - Y5 (only for a dedicated always-on chip).

**On circuit and GRU, for a pet:** always-on favours stepping only when something arrives. H-dt showed that, and a
GRU does it better than the circuit so far. The circuit's case is a low-power always-on chip, which Y5 tests.

## Results, night of 11-12 December (Modal)

Written 12 December, 8:00 am, by Claude. Each item was judged against pass marks written before it ran; folders are
under `results/`.

**Conversation**
- **The circuit converses (L2, E2, E2S).** The layered circuit with two gates a node (L2) passes every conversation
  mark (M1, M2, C1, T1, S1, S2) on all three seeds (`layered_modal/`; seed 1 on this PC). The rematch's E2 and E2S
  pass them all at seed 1 too, though neither beat E by the registered 5 points, so no rematch arm gets more seeds
  (`rematch_modal/`). The three circuits with one gate a node (E, L, ES) do not pass them all. The gap to H: naming
  the subject 72-85% against 86-88%, and about 0.3 bits a character more on held-out text.
- **Y1 (H-dt through every conversation mark): FAIL on its last clause.** H-dt passes every mark H passes, on every
  seed. In the 60-turn session it falls 6-8 points behind H by round 5 on two seeds (5 allowed) (`y1_hdt/`).
- **Y6t (a day of talk): H-dt keeps the thread; H does not.** With turns up to 30 minutes apart, H-dt names the
  earlier subject in follow-ups 79.5-80.3% of the time on every seed, as after 1 s. It misses the full mark by one
  point on one sub-mark of one seed. H's follow-ups after 30 minutes fall to 14%, 0% and 75% (`y6t_talk/`).
- **Y2 (uneven typing, practised): FAIL on Y2b.** A quarter of practice turns with 20-200 ms gaps fixes uneven typing
  (87.5-89.1%, against 46-74% before), but costs 1-3.4 points elsewhere, and one seed lost much of its naming of
  never-seen subjects (`y2_uneven/`).

**The stream**
- **Y6 (a day in the stream, toy bench).** Networks trained on fresh windows mostly survive a two-hour day that never
  resets: the GRU passes everything on all seeds. The circuit, at 6,000 updates, passes on two seeds. On the third,
  extra training on fresh windows built state that carries earlier exchanges into later ones: 99% on isolated
  exchanges, 76% through the day. The same circuit trained on one stream passes everything on all three seeds
  (97.6-98.4% all day; seed 2: 97.6% against 75.5%). At 3,000 updates nothing broke, so the prediction that stream
  training would raise scores there (70%) was wrong (`stream_y6/`).

**Pointing and seeing**
- **Circuit pointer (C2), seed 1: FAIL.** 39% of targets reached in 2 s (mark 90%), 3.0 px stop error (mark 1.0), 60%
  quiet (mark 90%). No more seeds; the revision does not apply (`circuit_pointer/`).
- **Spring hand: H1 passes, H2 fails.** It points as well as speed control but is 5-13 times jerkier under noisy
  outputs, the opposite of its purpose (`spring_hand/`).
- **Y8 (the moving eye).** A sharp 32 x 32 eye riding on the pointer, over a coarse view of a 128 x 128 screen,
  reaches 93-96% of targets and stops within 0.45-0.56 px (Y8a, Y8b, Y8d pass). It fidgets in 11% of quiet stretches
  (Y8c fails narrowly), and a gaze the network steers itself did not learn (Y8e fails) (`eye/`).

**What it means for the pet-first order**
1. v1's talking core: H-dt (it keeps the conversation across silences and copes with uneven typing once practised).
   The circuit, with two gates a node, is now a real alternative for conversation; for pointing it is not yet.
2. The stream: chunked training can hide state that breaks a never-reset pet. Train and test on one stream.
3. Pointing: the event GRU with the pointer-mounted eye. A self-steered gaze needs a new teacher.

### Afternoon, 12 December (Modal)

Written 12 December, 3:40 pm, by Claude. As above: every item judged against pass marks written before it ran.

- **L2-dt passes (`l2_dt/`).** This is the layered two-gate circuit with H-dt's treatment of time: it takes no step
  in a silence and reads the elapsed time at the next character. It keeps every conversation mark on all three
  seeds. It names the subject as often after a 60 s pause as with none (73.6 -> 74.3, 73.6 -> 72.5,
  75.5 -> 74.7%), where plain L2 falls to 12-52%.
- **L2-dtU passes (`l2_dtu/`).** L2-dt practised with an eighth of turns typed unevenly also copes with 20-200 ms
  between keystrokes: 74-80% naming, from 3-9%. Every other mark is kept, at no measurable cost.
- **A day of talk for the circuits (`y6t_talk/digest_circuit.txt`).** With turns up to 30 minutes apart, L2-dt's
  follow-ups and fresh questions score as they do after 1 s, on every seed. It still fails Y6t, on loops in sessions
  on two seeds (13.0% and 10.4%; the same seeds loop 10.4% and 8.8% with 1 s gaps). Plain L2 loses the thread
  (follow-ups 10-20% after 30 minutes), as H does.
- **Y2, second recipe: FAIL by one point** on one seed (`y2_uneven/digest_eighth.txt`).
- **Long conversations (`l2_dtl/`, `crowd_probe/`, `crowd_probe2/`, `crowd_probe3/`).** Every network's naming slides
  from 75-90% to 40-50% over a long conversation. Practice with longer runs does not help (L2-dtL), and asking the
  same questions again is not the cause. Old notes in the 256-note notebook are. Emptying the notebook each turn
  keeps naming at the from-rest level for 60 turns, but kills follow-ups (0%). Keeping only the previous turn's
  notes keeps follow-ups and halves the fall.
- **Y8g, an eye-first gaze teacher: FAIL (`eye_g/`).** Hits 0%, 57% and 0% (Y8's gaze: 0, 0, 17%). The gaze breaks
  down once DAgger hands the network control; the teacher's timing was not the main problem.

What changes in the pet-first order:
1. On time, the circuit is now level with H-dt. L2-dtU holds through silences and uneven typing. Its gaps to H-dt
   are naming the subject (73-80% against 86-92%), held-out bits (about 0.3 higher) and loops in sessions on some
   seeds.
2. For every network, v1 needs a notebook whose old notes give way, so the thread is kept without crowding. Two
   ways are on the table: notes tagged by turn, or notes that age, possibly with a learned forget gate. The owner's
   "one continuous stream" favours the second.
3. A self-steered gaze needs a curriculum (gaze first, then hand), not only a better teacher.

## The v1 gate (fixed before any of it runs)

Wave 5's report can use this gate for its "Go / Conditional Go / Not Yet" verdict.

v1 is specified as a **circuit** when all of these pass, at toy size and on every seed:

1. **B1:** an arm passes the speed mark and the conversation marks, and is within 3 points of H (G2), after A2's
   fix if it is needed.
2. **C1 R3 or R4, or C3 TR2:** at least one timing result the GRU can't match.
3. **C2 CP1:** the circuit points.
4. **F2 SC2:** it scales no worse than the GRU.
5. **The daily cycle works** with whichever network v1 uses: D3 (FT1, FT2, FT4), D4 (SL1, SL2), E1 (W1).
6. **F1 MS1-MS3** with that network.

**If 1 or 3 fails** (after B2's best change is folded in), v1's core is the GRU with the copy path. It already
passes every conversation mark at three seeds. Everything else on this list still applies: the memory, sleep,
growth, seeing and the stream are not tied to the circuit. The circuit then carries on as the hardware line (A3, E4,
the board). This is written down now so that the evidence makes the decision.

**What v1 then is:** a starting model plus a daily cycle.

- The starting model takes its size from F2, its data from F3 and its skills from F1.
- The cycle:
  - awake: act, and write notes;
  - asleep: consolidate the day's notes into the weights, with rehearsal and checks;
  - grow when a skill stalls.
- Plus D2's traces, if they pass.

---

## A1. Is the circuit contractive? (eval only)

**Why.** There are two published ways to train a nonlinear recurrent network with all its time steps at once:

- **Make each node depend across time only on itself.** That is the layered proposal. LrcSSM (NeurIPS 2025, a
  liquid-capacitance network, the circuit's closest published relative) does this and scaled the way Mamba does.
- **Solve the whole sequence at once with Newton's method** (ParaRNN, ICLR 2026; code at
  `github.com/apple/ml-pararnn`). This converges fast only when the network is contractive. Contractive means that
  two different starting states, fed the same input, come together.

The 5 December review found this kind of circuit can have more than one resting pattern, which is the opposite of
contractive. So the dense circuit may not qualify. This check measures it instead of guessing.

**What it decides.**

- Contractive while in use → the Newton route is open for the dense circuit as it is (a separate, later proposal;
  it is the bigger code job).
- Not contractive → the layered route (B1) only.

**Networks.**

- Circuit E: run `turns12_g_E_s1` (`~/Documents/data/answer/remember/`).
- H: run `turns12_H_s1`, for reference.
- One toy circuit: `recipe.py rest0 --task e1 --seed 1 --updates 4000 --rest-every 0` (the fixed start), trained
  again if not saved (about 15 min on the processor).

**Measures** (64-bit; no training; a new `contract_check.py` that imports `remember.py`):

1. **Largest growth of a small difference** (Benettin's method).
   - Inputs: the S2 session's 16 takes, plus 48 more 12-turn runs built from the held-out text as `turns.py` builds
     them.
   - A twin state starts 1e-7 V away, in a random direction over the inner nodes only.
   - The twin gets exactly the reference's input currents and notebook recall, so only the circuit itself is
     measured.
   - After each character: growth = new difference ÷ old difference; then the difference is scaled back to 1e-7.
   - Report the mean log growth per character, in windows of 64 characters.
2. **Two starts.**
   - The same run is started from:
     - rest;
     - the state at the end of a different run;
     - random voltages between 0 and 1.
   - Report the root-mean-square voltage difference over inner nodes after 1, 4, 16, 64 and 256 characters, with
     the same recall given to both.
3. **Resting patterns.** Start from 256 random states and run 10 s of silence at 4 steps a character. Round the end
   states to 1 mV and count the distinct patterns.

**Decision thresholds** (a diagnostic, so not pass or fail): "contractive in use" means both of these hold:

- growth per character is below 1 in at least 95% of windows;
- the two-start difference falls below 1 mV within 64 characters in at least 95% of pairs.

**Predictions:**

| | Chance |
|---|---|
| E contractive in use | 35% |
| E has more than one resting pattern | 70% |
| H contractive in use | 60% |

**Cost:** under an hour on the card with a 1 GB cap, or a few hours on the processor.

---

## A2. The old-subject fault: the check, then one fix

**Why.**

- **Circuit E** fails only S2 naming: 45% of fresh, against a mark of 50%. From about the fourth turn it sometimes
  answers the previous question.
- **The stream network** shows the same fault: 18% naming in a session, against 76% fresh.

There are two explanations:

- **(a) Repeated notes outvote new ones.** A subject mentioned three times has about three times the notes.
- **(b) Nothing tells the copy path which note is newest.**

**Step 1, the check: already registered** (`pass_marks_write_and_seal.txt`, Part 0; Gemini's Wave 1.1,
`session_fault_check.py`). Summarised here for reference:

- For every answer that names the wrong subject, in `stream_shared`'s long-session test, record:
  - how many notes belong to the asked subject and to the named one;
  - the ages of those notes;
  - how much of the copy path's attention went to each.
- Do the same for circuit E (`turns12_g_E_s1`, its 12-turn session) and for H.
- **Rule:**
  - if note count predicts the wrong answers better → the fix is to merge notes;
  - if age predicts better → the fix is note ages;
  - if both predict equally → ages first, one change at a time.

**Step 2, the fix.** This is the "single declared revision triggered by Wave 1" in Gemini's Wave 4.11, specified.
One declared revision per network, written first in a new `pass_marks_recency.txt`. A new `recency.py` subclasses
the networks; `remember.py` and `stream.py` stay as they are.

- **Ages** (if age wins):
  - Each note's match score, in the copy path (and in E's lookup), gets `-λ · age / 256` added.
  - `age` is the number of notes written since that note. That counts characters, not seconds, so a pause does not
    erase the order.
  - `λ = softplus(a learned map of the query state)`, starting at about 1. The network can then choose when the
    newest note matters: a follow-up's "it" needs it; asking about something older does not.
  - In the all-at-once training code the age is cheap: the counts of heard characters are already computed (`c` in
    `seq_copy` and `StreamNet.seq`), so age = `c[t] - c[i]`.
- **Merge** (only if count wins): a new note whose key matches one of the last 64 notes with cosine ≥ 0.9 replaces
  that note instead of adding another.

**Runs.**

| Network | Starting from | Practice |
|---|---|---|
| Stream | `stream_shared` | 400 more updates of its recipe |
| H | `turns12_H_s1` | 350 updates of 12-turn runs |
| Circuit E | `turns12_g_E_s1` | 350 updates of 12-turn runs, `--graph`, 2.5 GB cap (about 1 h) |

The handoff already names the E run as the one declared revision of `pass_marks_turns.txt`.

**Marks.**

- **RC1:** the stream's S2 naming is at least half of fresh, and K1-K3 still pass.
- **RC2:** circuit E's S2 naming is at least half of fresh, and its other marks still pass.
- **RC3:** H's M2 and T1 are within 3 points of before (no harm).

**Predictions:** RC1 55%, RC2 45%, RC3 80%.

If RC2 passes, circuit E passes every conversation mark for the first time, so its seeds 2 and 3 run under that
file's rule.

---

## A3. Analog robustness (eval only, reported)

**Why.** The case for the circuit includes running on analog parts some day. Analog parts are never exact. No
number exists yet for what that costs. This gives the v1 proposal its first one.

**Networks.** Circuit E (`turns12_g_E_s1`) and H now; B1's best arm and C2's pointer when they exist.

**Perturbations** (a fresh draw for each test row, fixed seed):

- **Link mismatch:** every conductance × (1 + ε), with ε drawn from a normal spread of 2, 5, 10 and 20%. Kept ≥ 0.
- **Capacitor mismatch:** the same spreads on every capacitance.
- **Rounding:** conductances rounded to 4, 6 and 8 bits, on a log scale over the range they use.
- **Noise:** 1, 5 and 10 mV of voltage noise per step on inner nodes.
- **For H, the matching perturbations:** weights × (1 + ε) with the same spreads; weights rounded to 4, 6 and 8 bits
  (linear, per matrix); noise on its state of the same relative size.

**Measures.** M2, T1 and held-out bits per character. For the pointer: V2 and V3.

**No marks.** For interest, my expectation: at 5% mismatch circuit E loses at most 3 points of M2 (50%); at 6 bits,
the same (60%).

**Cost:** 1-2 h, on the card (1.5 GB cap) or the processor.

---

## B1. The layered circuit, completed with a speed switch (adds to Wave 2.6)

**Already registered** (`pass_marks_layered.txt`, 3:29 pm). Run these as registered:

- arm L (one gate per node) and arm L2 (two gates);
- E's recipe and the conversation marks;
- the 10× speed mark;
- the precision check (FP32, TF32, BF16).

**This adds two arms, LS and L2S,** in a new `pass_marks_layered_switch.txt`, written before their code. With L and
L2 they make the rematch's 2 × 2 (one or two gates, with or without a speed switch) in layered form. So the rematch
one step at a time (Wave 4.10, about half a day a run) is needed only if no layered arm passes the speed mark.

**Why.**

- **Speed blocks every circuit result.** Circuit E's replayed 12-turn update averaged 9.36 s, and its two stages
  took 3.06 h and 54.6 min (`pass_marks_layered.txt`).
- **The rematch's two handicaps** are worth removing in the same run:
  - one gate per node (exp6 found two gates about 4 times as efficient);
  - speed tied to target.
- **The speed switch is the same thing as Mamba's step size Δ.** In Mamba's ablations (Gu and Dao 2023, Table 7),
  making Δ depend on the input mattered more than any other parameter. That is a reason to expect the switch to help.

**Arms.** Every arm has:

- E's notebook and copy path;
- 4 layers, each gated only from the layers below;
- a trainable count within 2% of E's 2,102,278.

| Arm | What changes | Status |
|---|---|---|
| **L** | One gate per node, width 372. | Registered |
| **L2** | Two gates per node (rising and falling, exp6's starting values), rising-only gates from inputs and recall lanes, width 252. | Registered |
| **LS** | L plus a speed switch on every inner node of layers 2-4. | New |
| **L2S** | L2 plus the same speed switch. | New |

The new arms' widths are set so the trainable count matches E's within 2%. The switches' own numbers count towards
that total.

**The speed switch (LS and L2S).**

- `σ_i = sigmoid(a_i · v_c + b_i)`, where `v_c` is a node in the layer below. Each node of the layer below drives at
  most 3 switches.
- It starts about 0.95 open.
- σ multiplies the node's up and down conductances (bias and leak included) and its input current. So the node's
  target stays where it is and only its speed changes: `a = exp(-σ·(up+dn)·dt/C)`, with the same target.
- Because σ comes from below, the all-at-once scan still applies.

**Selftests.**

- All of `pass_marks_layered.txt`'s checks, repeated for LS and L2S:
  - computing all at once equals stepping, within 1e-9 in 64-bit and 1e-5 in 32-bit;
  - the loss with notebook and copy path equals the character-by-character loss within 1e-5;
  - gradients within 1e-4;
  - the mask allows no link from the same layer or above;
  - timing and card memory.
- The rematch's checks:
  - with σ fixed at 1, LS equals L and L2S equals L2, within 1e-12;
  - with σ fixed at k, the target is unchanged and the time constant is divided by k;
  - trainable counts within 2%.

**Recipe.** E's, unchanged:

- 1,750 updates of 1-3-turn runs from scratch, learning rate 0.02;
- then 350 updates of 12-turn runs, learning rate 0.005;
- batch 128; 2 and 4 steps a character, mixed.

**Marks.**

- **SP (speed, every arm):** the registered speed mark: a 12-turn update at least 10 times faster than E's replayed
  update (9.36 s → 0.94 s or less).
- **The conversation marks of `pass_marks_turns.txt`:** M1, M2, C1, T1, S1, S2 (naming and loops).
- **G1 (better than E):** passes every mark E passes, and is at least 5 points above E on M2 or T1 (E: M2 70.6%,
  T1 58.6%).
- **G2 (the rematch):** within 3 points of H's three-seed means: M2 87.0%, T1 78.6%, S2 naming 87% of fresh.
- G1 and G2 are new marks for LS and L2S. For L and L2 they are reported beside their registered marks.
- **Reported:** each arm's scores at E's wall-clock time and at H's; switch openness while talking and in silence.

**Predictions (seed 1).** L and L2 keep their registered predictions.

| | Chance |
|---|---|
| SP, per new arm | 85% |
| LS: G1 / passes everything | 40% / 25% |
| L2S: G1 / passes everything | 50% / 30% |
| Any of the four arms passes G2 | 15% |

**One declared revision**, the same as L's and L2's: if an arm passes SP but misses quality marks while its training
loss is still falling, double both stages' updates (3,500 + 700). Nothing else changes.

**Seeds.** Seed 1 for LS and L2S. Seeds 2 and 3 for the arm with the best G1 result among all four, if it passes
everything.

**Cost.**

- If SP holds, under an hour a run. The selftests come first and take an hour or two.
- Card memory: 2-4 GB a run (the layered proposal's estimate). Cap every run; at most two at once.

**What follows.**

- The best arm becomes "the fast circuit" for C1, C2, C3, F1 and F2.
- If no arm passes SP, C2 runs as written (one step at a time, about a day a seed), and the gate's first condition
  fails for now.
- **A note for later:** LrcSSM keeps each node's dependence on its own voltage and still trains in parallel, using a
  diagonal Newton step. None of these arms needs that. It is the route for write-and-seal's self-latching arm 4, if
  latches pass on the processor (D1).

---

## B2. A receptor bank and the cell's settings (toy bench, processor)

**Why.** Results from `results/step1/digest.txt`, 1,500 updates, seeds 1 / 2 / 3:

| Task | Circuit | Same-size GRU |
|---|---|---|
| One lane, symbol given by level (`e2.level`) | 3.3 / 1.6 / 2.5% | 100% |
| One lane, symbol given by pulse length (`e2.pulse`) | 3.5 / 3.1 / 3.3% | 98.6-100% |
| Four shared on/off lanes (`e2.binary`) | 40-43% | 100% |
| Typing at its own pace (`e4`) | 61-67% | 99% |
| Pointer at unseen positions (`e6`) | 74-82% | 94-95% |

**A probable cause for the level code, read from the code.**

- In this circuit a node reaches the others only through its own gate signals. `lane_bench.CircuitNet` gives each
  node two of them:
  - rising: threshold 0.45-0.78, gain 6-12;
  - falling: threshold 0.22-0.55.
- So a lane that carries 8 levels reaches the inner points through two steep sigmoids.
- To pick out one level of eight, a node needs "above this threshold and not above the next one": a pair of
  thresholds per level. Two per lane is not enough, and the inner points have to build more, slowly.
- A GRU gives each of its units its own threshold on every input.

**Why this matters for v1.** Every real wire carries a level, not one lane per symbol: the board's lines, sound,
pressure. The vision events also arrive as counts from 0 to 4 (`MAX_COUNT`), which is a level too.

**Arms.** All `lane_bench.CircuitNet`, 256 inner points, 1,500 updates, as step 1.

| Arm | What changes |
|---|---|
| **0** (baseline) | As it is, rerun on this PC (don't mix computers within one comparison). |
| **RB** (receptor bank) | Each input lane also drives 8 rising gate signals: thresholds evenly spread from 0.06 to 0.94, gain 12. See below. |
| **G4** | Four gate signals per node (two rising, two falling, thresholds spread), with fewer inner points so the link count matches within 2%. |
| **SG** (soft gains) | Every gate gain starts at 2-4 instead of 6-12; thresholds unchanged. |

How RB is built:

- `GateCircuit` accepts any list of `gate_node`, so these are 8 extra gate signals whose node is the lane.
- Inner and output points listen to them.
- Thresholds and gains stay learnable.
- In hardware this is a row of 8 comparators per wire, each with its own reference voltage.

**Tasks.** `e2.level`, `e2.pulse`, `e2.binary`, `e4` and `e6`, plus `e2.labelled` as a no-harm check.

**Marks (every seed).**

- **R1:** RB lifts `e2.level` to at least 90%.
- **R2:** some arm lifts `e6` (unseen positions) to at least 90%.
- **R3:** some arm lifts `e4` to at least 90%.
- **N:** no arm loses more than 3 points on `e2.labelled`.

**Predictions.**

| | Chance |
|---|---|
| RB takes `e2.level` above 60% on all seeds | 70% |
| R1 (90%) | 35% |
| RB leaves `e2.pulse` under 20% (a pulse needs an integrator before a bank) | 80% |
| R2 | 20% |
| R3 | 20% |
| N | 85% |

**One declared revision.** If RB reaches 60-90% on `e2.level` with the score still rising at 1,500 updates, run
4,000 updates. Copy-typing needed exactly that: from 70-83% to 93-95%.

**Seeds.** Seed 1 for every arm and task. Seeds 2 and 3 for any arm that gains at least 20 points (level, binary) or
at least 5 points (`e4`, `e6`) on seed 1.

**Cost:** about 20 runs of 10-30 min, 10 at once: about 2 h including seeds.

**What follows.**

- If R1 passes, every level-carrying input of v1 gets a bank: the board's lines, and the event counts for C2 and C4.
- If nothing moves `e4` or `e6`, write down that the gap there is not about these settings.

**Result (run on Modal on 11 December, 4:00-5:00 pm, with the owner's go-ahead).** Digests:
`results/receptor/digest.txt` (B2) and `results/receptor_b2b/digest.txt` (B2b). Code: `receptor.py`, `receptor_b2b.py`.
Marks written first: `pass_marks_receptor.txt`, `pass_marks_receptor_b2b.txt`. Every arm was compared with arm 0 run
on Modal; arm 0 matched the PC's step 1 to the last digit on 10 of 14 runs, and within 1.6 points on the rest.

- **B2, 1,500 updates, as registered:** R1, R2, R3 and N all fail.
  - The bank lifts the level code from 2.5% to 57.5% (means of three seeds) and the pulse code from 2.5% to 72.1%.
  - Four shared lanes: 41.3% to 62.1%, but only one seed of three (87%) gained much.
  - It costs 1.4 to 7.0 points on `e2.labelled`. G4 lifts the level code on two seeds of three. Soft gains hurt.
  - Nothing lifts `e4` (arm 0 66.4%, best other arm 65.6%) or `e6` (arm 0 82.3%; the bank with 2.3 times the links
    84.6%, the size-matched bank 82.4%). Soft gains cut `e6` to 52.3%.
- **B2b, 4,000 updates (registered at 4:17 pm, before B2's seeds 2 and 3 were seen):** L90, P90 and B90 pass;
  STACK and Nb fail.
  - The bank alone: level code 99.0 / 99.6 / 99.6%, pulse code 100 / 100 / 98.8% (the GRU: 100% and 98.6-100%).
    On `e2.labelled` it is within 2 points of arm 0 on every seed.
  - Four shared lanes need the bank and four gates together: 100 / 100 / 98.4% (the bank alone: one seed of three).
    Together they cost 6.45 and 3.32 points on `e2.labelled` on two seeds.
  - Arm 0 at 4,000 updates: 23.9% (level), 43.9% (pulse), 44.0% (four shared lanes), means of three seeds.
- **What it means.** The squeezed-input gap was the cell's settings and too little practice, not the cell.
  - Recommendation for v1: give every level-carrying wire a bank (the board's lines, the event counts of C2 and C4),
    and only those wires, since on one-lane-per-symbol inputs a bank only costs a little.
  - Use 4,000 updates, not 1,500, when a toy-bench test asks what the circuit can learn.
  - The `e4` and `e6` gaps are not about these settings; they need their own tests.

---

## C1. Timing (registered: `pass_marks_timing.txt`, Waves 1.3 and 2.7)

- **Run it as registered on circuit E.** Then run the same eval on B1's fastest arm once it is trained, as an added
  arm with the same marks.
- **In the layered circuit, skipping silence is exact for the bottom layer**, because its gates come from the inputs,
  which are constant in silence. Upper layers are approximate, as in E. Report R2 for each layer separately.
- **This is where the circuit has to show something a GRU can't.** If R3 and R4 both fail on every circuit, the v1
  proposal says so plainly.

## C2. Circuit pointer (`proposal_circuit_pointer.md`; Gemini's Wave 3)

- **The condition it waited for is met** (3:08 pm): all three seeds of events and of look + events agree.
  - Reaching: 99.48-99.87% and 98.70-99.48%.
  - Quiet: 98.48-98.69% and 92.77-95.51%.
- **If B1 passes SP, build it on B1's engine.** Event lanes feed layer 1, and outputs read layer 4. Expect hours a
  seed instead of about a day. Otherwise run it as written.
- **The marks are unchanged** (CP1, CP2).
- **If B2's R1 passes, give the event lanes a receptor bank.** Counts of 0-4 are a level.
- **When writing up the vision result:** (b) events' V1 while moving (1.018-1.033 px) sits just under its own floor,
  the centre of the latest changes (1.05-1.07 px). Say it is at the floor rather than "missed by 0.02".

## C3. The pointer at real screen rates

**Why.** The live demo will read the screen through `dxcam` at whatever rate it delivers: often 60 Hz, sometimes
30 Hz, sometimes with dropped frames. Everything so far ran at exactly 20 ms ticks. A circuit steps by the real
elapsed time; a GRU just ticks.

**Setup** (a new `vision_rate.py`; `vision.py` stays as it is).

- `World` is redefined in seconds (a subclass):
  - top speed 125 px/s;
  - each tick, the teacher closes `1 - 0.75^(dt/0.02)` of the distance left;
  - timers, reaction times, the person's moves, holds and the 3 s miss are all in seconds.
- The retina compares consecutive frames as now.
- Every network's velocity output is read per second. For a network trained at 20 ms ticks: per-tick velocity ×
  dt / 0.02.

**Networks.**

- **The circuit pointer from C2**, trained at 20 ms.
- **The event GRU**, seeds 1-3, trained at 20 ms.
- **GRU-Δt, the fair rival** (like H-Δt in the timing proposal):
  - the event GRU plus one input carrying log(dt / 20 ms);
  - trained at tick lengths drawn from 12-33 ms;
  - three seeds, the DAgger recipe.

**Tests.** Closed loop, from blank, 200 streams of 30 s, at:

- ticks of 8, 16.7, 20, 33 and 50 ms;
- jitter: each tick 14-28 ms;
- 5% dropped frames: a dropped frame means the next tick covers twice the time.

**Marks (every seed).**

- **V (validity):** GRU-Δt at 16.7 and 33 ms is within 5 points of the event GRU at 20 ms.
- **TR1:** the circuit's V2 at 16.7 and 33 ms is within 5 points of its 20 ms score, and V3 also within 5 points.
- **TR2:** at 8 and 50 ms (outside GRU-Δt's practice) the circuit's V2 is at least 10 points above GRU-Δt's.
- **TR3:** under jitter and drops, the circuit is within 5 points of its 20 ms score.

**Predictions:** V 70%, TR1 45%, TR2 30%, TR3 45%.

**Honest uncertainty.** At a different tick length the event counts per tick change. Longer ticks gather more change
per tick, and the counts are capped at 4. So the circuit's input currents change too, and I don't know how much that
costs. If C2 passes but TR1 fails, the declared revision is to deliver each event as a fixed amount of charge
(current × 1/dt) instead of a current held for one tick.

**Cost:** GRU-Δt practice about 2 h for three seeds (four vision runs together took about 2 h); the tests are eval
only, about 1 h. The circuit parts run after C2 passes CP1; the GRU parts can run earlier.

---

## C4. Seeing things that don't move

**Why.**

- All six vision runs score 0% on targets already on the screen at power-on (V2s). A still screen sends no events.
- One plain look through the GRU's first layer did not find the 4×4 target either.
- On a real screen, icons and buttons sit still, so this has to be solved before v1.

**Arms.** All use the event GRU's DAgger recipe, 3,000 updates, seed 1 first.

**LK: a look action.**

- A sixth output. When the network says "look", the retina's reference for the next tick is moved one pixel in a
  random direction (a microsaccade), so every edge on the screen fires.
- The teacher's rule: look in the first 3 ticks after power-on, and whenever 2 s have passed with no event and no
  target found.
- During a look tick, event counts may reach 16 instead of 4. With the cap at 4, the black target (0.05) and the edge
  of a dark window (0.2) would both read as 4 and look the same.

**LKL: LK plus a local front layer.**

- 8 small filters of 5×5 pixels, each repeated at every position (the same filter everywhere, like a retina's
  repeated cells).
- Then 2×2 pooling, so the GRU's input stays 2,048 wide.

**FL: no look action.** Mode "look" (one full frame at power-on, then events), with the same local layer on both.

**Marks (every seed).**

- **VS1:** V2s at least 90%.
- **VS2:** V2 and V3 within 2 points of the event GRU's three-seed means (99.65% and 98.59%).
- **VS3 (LK and LKL):** at most one look per 2 s in quiet stretches.

**Predictions.**

| | Chance |
|---|---|
| LK passes VS1 | 20% |
| LKL passes VS1 | 45% |
| FL passes VS1 | 55% |
| The passing arm keeps VS2 | 70% |

LK is low because its first layer has the same problem that failed the frames arm: finding a small square among
window edges.

**What follows.**

- The circuit version (C2's network with the winning front end) runs only after C2 passes.
- If only FL passes, v1 sees with one look at power-on and events after.
- If LKL passes, v1 gets looking as an action it chooses.

**Cost:** the three runs together take about 2 h. Not beside a circuit job. Seeds 2 and 3 for the best arm.

## C5. Spring hand Part A, then crossing stage 1 (existing, unchanged)

- Run both as written, after C2.
- **Part A** decides v1's motor lines: speed control, or pull lines with a spring hand.
- **Crossing stage 1** is the first drawing test, and the first test of words changing what it draws.
- Both come before v1, because drawing is the owner's main aim.

---

## D1. Write and seal (registered: `pass_marks_write_and_seal.txt`, Part 1; `seal.py`)

- Run it as registered: processor, 16 runs.
- Its Part 0 (the stream-fault check) is A2's step 1.
- Its notebook tests N2 and N3 Part 1 are in Gemini's Wave 1.2 as evals. D3 builds on what they find.

## D2. Silent background memory (the owner's idea, 11 December, 3:11 pm)

**The idea, in the owner's words, roughly:**

- a neuron that was part of a thought keeps the shape of it for a while after its voltage empties;
- if the network comes along that thought path again, it refills, and the old thought comes back;
- the trace fades back to normal over time.

**The brain has versions of this:**

- working memory held by synapses that stay primed for seconds after the cells go quiet (short-term facilitation);
- memory cells that recall when reactivated directly, even when natural cues no longer reach them ("silent
  engrams").

**Why the test is built this way.** A GRU already holds a word through a silent pause (step 2: 100% at 60 s). So the
test measures something that is hard for a network that keeps everything in its active state: **holding one thing in
the background while busy with something else.**

**Task** (a new `traces.py`, on `memory_density.py`'s lanes and readout).

1. **Store:** a 3-symbol word W (16 symbols, one per beat), with a store lane lit.
2. **Busy:** T seconds of a foreground task. A symbol arrives every beat on the same 16 lanes (no store lane), and the
   network must echo the previous beat's symbol on 16 foreground outputs (1-back).
3. **Recall:** a recall lane is lit for 3 beats. At the end, the network names W's 3 symbols on 3 × 16 readout points
   (as `memory_density.py`).

Practice draws T from 1-10 s. Tests:

- 2 s and 10 s (practised);
- 30 s and 60 s (never practised);
- with no foreground task, 10 minutes and 1 hour, using long exact steps. The circuit's continuous time makes the
  1-hour test a few hundred steps.

**Arms.** Same trainable count within 2%; 32 main inner points.

- **P:** `memory_density.py`'s circuit with 32 inner points.
- **T (traces):** each main point i gets a shadow trace point t_i.
  - **The trace:** capacitance learned within 1-1,000 s, starting at 30 s, with a tiny leak.
  - **Writing:**
    - t_i's up link is gated by i's rising gate, and its down link by i's falling gate;
    - both pass through a store switch driven by the store lane: links × `sigmoid(a · v_store + b)`, the form of
      `hold_points.py`'s switch;
    - the switch starts shut (about 0.005 open at rest).

    So t_i copies i's level while the store lane is lit, and holds it otherwise.
  - **Reading:**
    - i gets an up link gated by t_i's rising gate and a down link gated by t_i's falling gate;
    - both pass through a recall switch driven by the recall lane.

    While the recall lane is lit, the main point is pulled towards its trace's level: it refills. Otherwise the
    trace has no effect on anything; it is silent.
- **HP:** `hold_points.py`'s 16 + 16 circuit with its switches started shut (write-and-seal arm 2), on this task.
- **G:** `NoisyGRU` with the same count, its update gate started at "keep" (bias +3).

**Selftests.**

- A shut store switch passes no more than 1e-12 S into the trace.
- With the recall lane off, the trace changes no main point's step by more than 1e-12 V.
- A trace holds 0.9 V for 60 s within its leak curve.
- Arm P on `memory_density.py`'s own task gives that script's numbers.

**Measures.**

- W named after each T.
- Foreground 1-back accuracy.
- **A "silent" check:** a logistic-regression probe trained to read W from the 32 main points alone at the end of the
  busy phase. In arm T it should be near chance if the memory really sits in the traces.
- The traces' decay curve.
- Intrusions: W's symbols appearing on the foreground outputs.

**Marks (every seed).**

- **V:** G names W at least 80% of the time at 10 s, with the foreground at least 90%. Otherwise the task is not
  shown learnable at this size.
- **S1:** T names W at least 80% of the time at 10 s, with the foreground at least 90%.
- **S2:** T, at 60 s (never practised), at least 60%.
- **S3:** T is at least 20 points above P at 10 s.
- **S4:** T is at least 10 points above G at 60 s.
- **Reported:** 10 minutes and 1 hour; the silent probe; switch openness; intrusions.

**Predictions:** V 75%, S1 45%, S2 30%, S3 55%, S4 20%. **The honest unknown:** refilling is approximate, and the
main points are busy with the foreground task when the recall lane comes on. I don't know whether the refilled
pattern is clean enough to read.

**Cost:** processor; 12 runs (4 arms × 3 seeds). Each run is longer than `hold_points.py`'s (15-72 min), because the
busy phase is up to 500 beats: about 1-3 h a run, 6-10 h with 4 at a time.

**What follows.** If S1 and S3 pass, traces become a v1 part: a ladder of voltage → trace → weights. A trace that has
faded also marks its node as free to reuse (E2).

---

## D3. Told facts, corrections, "I don't know", and a restart (H first)

**Why.**

- The owner wants it to remember what it is told and to keep a correction. Today the networks answer only from
  practice ("A parrot is a colorful fish").
- The copy path can already say a word it has just heard: H names never-seen subjects 66-75% of the time.
- This test teaches it four things, and checks a fifth:
  - to use facts it is told;
  - to let a correction win;
  - to keep facts that were not corrected;
  - to say "I don't know";
  - checked: whether the notebook works across a restart.

**Data** (a new `facts.py`, templated, no teacher needed).

- **Statements about the person.** Eight slots, for example:
  - "My dog's name is Rex."
  - "My favourite colour is green."
  - "I live in Tamworth."
  - "My cat is 3 years old."
- **Questions and answers:** "What is my dog's name?" → "Your dog's name is Rex."
- **Corrections:** "No, my dog's name is Max." / "Actually my favourite colour is blue."
- **Untold slots:** asked → "I don't know."
- **Values:**
  - 200 for practice;
  - 100 held out;
  - 100 made-up words that appear in no text at all (open vocabulary).
- **Mixing:** these records are mixed 50/50 with `turns12` runs, so old skills are rehearsed. In practice, a
  statement comes 0-3 turns before its question.

**Arms.**

- **H:** from `turns12_H_s1`.
- **H-null:** H plus one input lane carrying the empty note's share of the copy path's attention on the tick before.
  That is a "nothing matched" signal, and the network needs one to say "I don't know".
- **The circuit:** later, B1's best arm (or E) with the same lane.

**Practice:** 1,000 updates of 12-turn runs from the trained network, at H's 12-turn learning rate.

**Tests** (held-out values, 512 cases each).

- **FT1:** told 1-3 turns before, then asked: names the value. Scored separately for practised kinds of value and for
  made-up words.
- **FT2:** told, corrected, then asked: how often the newest value is named, and how often the old one is.
- **FT3:** two facts told, one corrected: the other keeps its value.
- **FT4:** asked about a slot never told: says "I don't know", or invents a value.
- **FT5:** old skills: M2, T1, S2 (the `turns12` tests).
- **FT6:** told, then a restart: the state goes to rest, and the notebook is saved and restored. Then FT1 again.
- **Reported:** FT1 at 6 and 12 turns. That is beyond the 256-note ring, so it is expected to fail; it is the case
  for N1 and N2.

**Marks (every seed).**

- FT1 at least 85% (practised kinds) and at least 60% (made-up words).
- FT2: newest at least 90%, old at most 5%.
- FT3 at least 90%.
- FT4: "I don't know" at least 80%, invented at most 10%.
- FT5 within 3 points.
- FT6 within 5 points of FT1.

**Predictions (H / H-null).**

| | H | H-null |
|---|---|---|
| FT1, practised kinds | 70% | 70% |
| FT1, made-up words | 50% | 50% |
| FT2 (60% for both if A2's age fix is in) | 45% | 45% |
| FT3 | 60% | 60% |
| FT4 | 35% | 60% |
| FT5 | 70% | 70% |
| FT6 | 55% | 55% |

**Cost:** building the data takes minutes; H runs take about 1 h each on the processor; the circuit runs after B1.

**Privacy.** These facts are made up. When the owner later tells it real things, its notebook and transcripts stay
outside the repository, like networks.

**What follows.** If FT1-FT4 pass, extend the test to facts 100 or more turns back, choosing the notebook from what
Wave 1.2 finds:

- if the flat 4,096-note notebook (N2) crowds, use N1, a learned "write now" node;
- if it doesn't, use N2.

Then D4.

## D4. Sleep: moving facts from the notebook into the weights

**Why.**

- The notebook is short-term: 256 notes, emptied at power-on unless saved.
- Long-term memory has to end up in the weights without wiping old skills.
- `build_on.py` showed the rule. With typing rehearsed alongside, it rose from 37% to 74%; with neither rehearsal nor
  freezing, it fell to 1%.

**Setup** (D3's best network).

- **One day:** 100 conversations (the person simulated from templates) in which 40 facts are told, some of them
  corrected. The day's transcript is saved outside the repository.
- **Sleep:** 300 updates, at D3's learning rate:
  - practice records built from the day's facts, each fact asked in 5 different question forms;
  - mixed 50/50 with rehearsal of the `turns12` text and D3's records.

  Several question forms per fact is the standard help when a small network has to learn facts from practice alone,
  which is known to be unreliable.
- **Morning:** wake with an empty notebook.

**Tests.**

- **SL1:** the day's facts, asked next morning with an empty notebook: the value is named.
- **SL2:** old skills (M2, T1, S2).
- **SL3:** corrected facts give the newest value.
- **SL4:** five days in a row (200 facts): day 1's facts after the fifth sleep.
- **Reported:** how much sleep a fact needs, by repeating with 100 and 600 updates.

**Marks:** SL1 at least 80%; SL2 within 3 points; SL3 at least 80%; SL4 at least 70%.

**Predictions:** SL1 55%, SL2 70%, SL3 45%, SL4 35%.

**Cost:** processor; about 1 h a sleep; 5-6 h for the five-day test per seed.

---

## E1. A week of new skills: rehearsal and growth

**Why.**

- The owner wants it to get better and bigger as it learns new things.
- `build_on.py` showed that one added skill works, with rehearsal or with freezing. That was before the fixed start.
  Gemini's fixed-start growth check (`b2_fixed_check.py`) repeats it with the fixed start. **Run E1 after that check
  passes**, because E1 relies on the same surgery.
- Never tested: many skills in a row, and growing only when it is needed.

**Setup** (a new `week.py`, on `build_on.py`'s `grow` and `lane_bench.py`'s tasks; processor).

**Five skills, one per day.** Each skill's ports are added on its own day with `build_on.grow`.

| Day | Skill | `lane_bench.py` task |
|---|---|---|
| 1 | One lane per symbol | `e2.labelled` |
| 2 | One output per key, 16 keys | `e3.labelled16` |
| 3 | Copy-typing | `e1` |
| 4 | Pointer at practised positions | `e6`, practised score |
| 5 | Dials, 64 keys | `e3.dials8x8` |

**A day:** 1,500 updates. A quarter of each batch rehearses the earlier skills (sleep is folded into the day here).

**Arms.**

- **GR (grow on stall).**
  - Starts with 64 inner points.
  - When the day's skill improves by less than 1 point over 300 updates while still below its mark, 32 inner points
    are added, born silent: links from new points into old ones start at the off value, as `build_on.grow` does.
  - At most 256 inner points.
- **F64:** fixed at 64, with rehearsal.
- **F256:** fixed at 256 from day 1, all ports present from the start, with rehearsal.
- **J (the ceiling):** 256, all five skills mixed from day 1, the same total updates.
- **NR (the floor):** GR without rehearsal.
- **GRU versions of GR and F64.** Growth means new hidden units whose outgoing weights start at 0.

**Marks (every seed).**

- **W1:** in GR, each skill ends within 5 points of its score at the end of its own day.
- **W2:** GR's final mean is within 5 points of J's.
- **W3:** GR's final mean is at least 5 points above F64's.
- **W4:** GR ends with at most 75% of F256's links, within 3 points of F256.

**Predictions:** W1 70%, W2 45%, W3 55%, W4 35%.

**One declared revision.** If F64 holds all five skills within 5 points of J (growth never needed), rerun with 32
starting points.

**Cost:** 7,500 updates a run, about 1-2 h; 7 arms × 3 seeds is about 21 runs; 4-5 h at 10 at once.

**Note.** This replaces the living shell's "when to grow" detector, which rated noise (0.043) above the real change
(0.028). The trigger here is something you can measure directly: improvement has stalled below the mark.

## E2. Fifty days: does it keep learning?

**Why.**

- Networks trained without end can gradually lose the ability to learn at all. This is "loss of plasticity" (Dohare
  et al., Nature 2024).
- Their fix resets a tiny share of the least-used units at each step, as they were at the start.
- A circuit that learns every day for months needs the equivalent. In this circuit, a link pushed far towards zero
  gets very small updates. Whether that adds up to lost plasticity is unknown.

**Setup.** `lane_bench.py` copy-typing: 8 symbols, 3-symbol words, 256 inner points. Every day the symbol-to-key
mapping is drawn again (a new random order of the output keys). 50 days × 300 updates.

**Arms.**

- **C:** plain circuit.
- **CR (recycling).** At the end of each day, the 2% of inner points that are used least are reset: their incoming
  links fresh and random, their outgoing links off, their capacitor drawn again. "Used least" = total outgoing
  conductance × the variance of the point's voltage over the day.
- **G:** GRU.
- **GC:** GRU with the same 2% reset each day (continual backprop).

**Measures:** updates needed to reach 90% each day; accuracy at the end of each day.

**Marks.**

- **P1:** CR's mean updates-to-90% over days 41-50 is within 25% of its mean over days 1-10.
- **Reported:** the same ratio for C (does the plain circuit lose plasticity?), G and GC.

**Predictions:**

- C loses plasticity (ratio above 1.5): I genuinely don't know; call it 50%.
- P1: 55%.

**Cost:** processor; 15,000 updates a run, 2-3 h; 4 arms × 3 seeds; 4-6 h at 10 at once.

## E3. Choosing what to practise

**Why.** The owner wants it to take the initiative: to practise without being told what to practise. A drive that
can be tested is learning progress (Oudeyer; the CURIOUS algorithm, 2019). It works like this:

- practise where it is improving fastest;
- leave alone what it has mastered, and what it can't learn;
- come back to what it is forgetting.

**Setup.** Six goals on the toy bench: one network, with a goal lane per goal.

1. Reach a dot (`e6`, practised positions).
2. Reach a named dot (`e7`).
3. Copy-typing, 3 symbols (`e2.labelled`).
4. Dials, 16 keys (`e3.dials4x4`).
5. A drifting copy of goal 1: its targets shift every 500 updates, so it gets forgotten.
6. **An impossible goal:** the target is random and never shown.

The budget is 6,000 updates in blocks of 100. Before each block, a chooser picks the goal.

**Choosers.**

- **LP:** the goal whose score changed most, up or down, between now and 5 blocks ago, with a 20% random pick.
- **U:** uniform random.
- **HF:** lowest score first.

**Network.** The toy GRU first, because the chooser is the thing being tested. The circuit only if LP passes.

**Marks (every seed).**

- **LP1:** LP's final mean over the five learnable goals is at least 5 points above U's.
- **LP2:** after the first 1,000 updates, LP spends at most 10% of blocks on the impossible goal (HF reported for
  contrast).
- **Reported:**
  - whether LP returns to the drifting goal when its score drops;
  - the chooser's record, saved as a readable file. That file is the start of the network's memory of itself.

**Predictions:** LP1 40%, LP2 75%.

**Cost:** processor; about 3 h for three seeds of the three choosers.

## E4. Learning inside the circuit (optional before v1)

**Why.** This is the circuit's own learning option: a local rule that could run continuously inside the physics.

- When the two ends of a link are active together, a small trace on that link charges.
- A broadcast third signal (better or worse) turns the trace into a weight change. These are three-factor rules
  (Gerstner et al. 2018).

That suits small, fast adjustments: wire drift, preferences. In general it is much weaker than full training.

**Setup.**

- The toy pointer (`e6`, practised positions), trained normally.
- Then drift: the x dial's effect × 0.7, plus an offset of +0.1, like a wire's gain and rest level changing.
- Then two simulated minutes of use with online adaptation, and no backpropagation.

**Arms.**

- **R0:** no adaptation.
- **R3 (three-factor), on the output points' links only:**
  - eligibility e = a 1 s average of (gate signal × (output voltage − its running mean));
  - third factor M = how much the distance to the target shrank this tick, minus its running mean;
  - every tick, Δw = η · M · e.
- **RB:** online backpropagation on the same signal (the ceiling).
- **RA:** the stroke hand's approach (`hil/stroke_hand.py`, `AdaptiveStepModel`): recalibrate the dial-to-movement
  mapping outside the network.

**Marks.**

- **LR1:** R3 recovers at least half of the hit rate lost to the drift within 2 minutes.
- **LR2:** with no drift, R3 costs at most 3 points over 10 minutes.

**Predictions:** LR1 30%, LR2 60%. If R3 fails and RA works, the honest outcome is: calibrate wires outside the
circuit, and keep local learning as research.

**Cost:** processor, about 2 h.

---

## F1. One network, one stream, many skills (v1 at toy size)

**Why.** v1 has to talk, see, point and stay quiet in one network and one stream. Each part works alone:
`stream_shared` talks, and the event GRU points. They have never been put together.

**Setup** (a new `together.py`, combining `stream.py`'s `Source` and `Live` with `vision.py`'s `World` and `Retina`;
20 ms ticks).

- **In:**
  - heard and said characters (shared lanes plus who-said-it flags, as `stream_shared`);
  - screen events (2,048 lanes).
- **Out:** a character or QUIET; and move, velocity and cursor position (vision's head).
- **Episodes, in one endless stream:**
  - conversations, as `stream_shared`;
  - screen activity, as `vision.py`;
  - commands:
    - "Go to the target." The teacher reaches it, then says "Done."
    - "Is there a target?" Answer "Yes." or "No.", only for targets that appeared after power-on.
    - "Where is the cursor?" Answer "Left" or "right", and "top" or "bottom".
- **Practice:** `stream.py`'s windows with carried state; power-on resets 5% a window; DAgger for movement, rising to
  0.8.

**Arms.**

- The stream GRU with copy path at the larger of the two single-skill sizes (1×), and at 1.5×.
- The circuit (B1's best arm), once C2 passes.

**Marks (every seed).**

- **MS1:** M2, T1, K1-K3 within 5 points of `stream_shared` (or of the stream network after A2's fix).
- **MS2:** V2, V3 and V1-after-stop within 3 points of the event GRU's three-seed means.
- **MS3:** "Go to the target" → on it within 3 s of the command's last character, at least 85% of the time.
- **MS4:** "Is there a target?" answered right at least 90% of the time.
- **MS5:** says "move" in at most 2% of stretches that are only conversation.

**Predictions:**

| | Chance |
|---|---|
| MS1 | 50% at 1×, 65% at 1.5× |
| MS2 | 60% |
| MS3 | 50% |
| MS4 | 55% |
| MS5 | 80% |

**Cost:** card; about 3-4 h a seed (the stream and vision runs each took about 1-2 h); a cap of about 2.5 GB; not
beside a busy circuit job.

## F2. A scaling curve on this PC

**Why.**

- The 5 December review said no test shows the design keeps improving with more text and size.
- v1's size should come from a measured curve, not a guess.
- **Gemini's Wave 4.11 comes first.** It is a local curve on 25, 50 and 100% of the 19.4 MB file, with no download.
- Run this larger curve only if all three hold:
  - that local curve shows the circuit's gap to the GRU holding or narrowing as the data grows;
  - B1 passes SP;
  - the owner approves the download.

**Data.**

- `TinyStories-train.txt`: 1.92 GB, licence CDLA-Sharing-1.0. The project already uses this collection's 19.4 MB
  validation file.
- This is a download that needs the owner's OK (rule 12).
- Word-pieces: exp10's lossless BPE, V = 512.

**Grid.**

- Sizes: about 2, 8 and 33 million trainable numbers, and 60 million if it fits the card.
- Data: 50 and 200 million characters.

**Networks.**

- B1's best arm, its circuit core without the notebook.
- The 2-layer GRU of `exp/phase0_strong_baselines.py`, at matched counts.
- That file's small Transformer, as an extra reference (optional).

**Measures:** held-out bits per character against training compute (card-seconds, and multiply-adds).

**Marks.**

- **SC1:** the circuit improves with size at both data amounts.
- **SC2:** its slope of loss against compute is within 20% of the GRU's.
- **Reported:** the gap at each size, and a fitted estimate of the loss for a v1 run of about 60 H100-hours.

**Predictions:** SC1 80%, SC2 40%.

The one existing pair, 8M to 33M, improved the circuit by 0.058 bits per character and the 2-layer GRU by 0.021. But
both were limited by the 19 MB file, so it says little.

**Cost:** 12 runs, from minutes to a few hours each if B1's engine is as fast as predicted. Cap every run.

## F3. A teacher-data pilot

**Why.**

- v1's language and everyday knowledge will come from teacher-written text, as they do now: `converse.py`'s
  conversation text was written by SmolLM2-360M-Instruct (Apache-2.0).
- H's remaining faults are wrong facts and weak small talk.
- The question: does more text fix that at this size, or is size the limit? (F2 is the other half of the answer.)

**A new measure, made and checked first: FACT.**

- For held-out questions: does the answer contain the key content word of the teacher's own greedy answer (the
  colour, the food, the place)?
- Check it by hand on 50 answers (Gemini or the owner). Use it only if it agrees with the hand judgement at least 85%
  of the time.

**Arms** (H's recipe: turns, then turns12).

- H on today's text (1×).
- H on 4× the text: more samples per question and more subjects, from the same teacher.
- H on 4× the text at 2× size.
- Optional: 4× text written by SmolLM2-1.7B-Instruct (the same family). Check its licence on the model card first,
  and state its size before downloading.

**Marks.**

- **FA1:** 4× text raises FACT by at least 10 points over 1×.
- **FA2:** 4× text at 2× size raises it by at least 5 more.
- **Reported:** M2, T1 and S2 unchanged; small-talk transcripts.

**Predictions:** FA1 50%, FA2 50%.

**Cost:** generating on the card (time `converse.py`'s original run and scale it up; expect hours); H runs about
1-2 h each on the processor.

---

## Later, not before v1

- **N3, the paged notebook with a map, trained and tested at 100,000 notes** with fetch delays
  (`proposal_write_and_seal.md`). Its Part 1 already runs in Wave 1.2, as an eval on existing networks.
- **The dense circuit trained with Newton's method,** if A1 finds it contractive.
- **Training through the real board** (physics-aware training: the board runs the forward pass, the simulator gives
  the gradients), once a circuit skill passes in simulation.
- **Drawing practice with two judges,** plus the owner's better-of-two choices, after crossing stage 1.
- **Running it unattended** on the owner's computer. Before that:
  - a separate desktop or virtual machine;
  - the arm switch;
  - approved sites only;
  - a full log of everything it does;
  - a nightly check before any change to itself is kept, and a way to roll back.
