# Further research avenues

Written 5 December 2026. This page lists every idea raised so far that is not settled: the owner's, the other agent's and the reviewing agent's. "Not settled" means no test of it has passed a mark that was fixed in advance. Each entry says whose idea it is, where it stands, and the first test I would run. The order follows the owner's priorities: natural mouse control and drawing first, language only as far as needed to communicate.

Scores are per cent right at toy size (256 inner points) unless stated. The numbers come from `lane_bench/results/` and the project's `runs/` files.

## A. The main goal: natural mouse control and drawing

1. **A pointer that works at positions it never practised** (plan step 3; owner's goal).
   Stands at 74 to 82% after 1,500 updates and 80 to 85% in the earlier recipe study, against a mark of 90%. A same-size standard network reaches 94%. The fixed start did not move it.
   First test: flat pixel lanes against weight-shared local patches (the other agent's idea). Marks first.
2. **Pointing at a named target** (a word selects where to go).
   Stands at 28 to 47% against a mark of 85%. The standard network reached 79% on the one seed run so far, so the task itself may need more practice. A 4,000-update run was queued.
3. **Following a path and drawing a smooth stroke between shown points.** Not started.
   First test: closeness to the path, and a speed profile compared with recorded human strokes.
4. **Natural movement learned from human examples** (reviewing agent's suggestion).
   Recordings of the owner drawing with a mouse or pen would be the best source. Not started. Any recordings stay private unless the owner decides otherwise.
5. **Drawing while seeing its own canvas** (closed loop, raw pixels in, pointer out). Not started.
   The project's one vision test (exp3) failed its own marks: on a moving target it did worse than simply finding the bright spot (0.241 against 0.228). So the seeing part is open.
   Proposal (11 Dec): see the screen as a stream of brighter/darker changes, as an event camera does, beside the owner's "every pixel into one state" idea, on a made-up screen first. See `lane_bench/proposal_event_vision.md`.
6. **Drawing a named simple shape, then a recognisable doodle, stroke by stroke.** Not started.
   This is the realistic first drawing milestone. Research models trained on millions of human sketches do it (for example Sketch-RNN on the Quick, Draw! collection). Using such a collection is a download the owner would have to approve.
7. **"Genuinely artistic."** No automatic test can judge it.
   Avenue: the owner, a designer, chooses the better of two attempts, and those choices become the training signal (see C).

## B. Common sense

8. **Where the common sense comes from** (open decision for the owner).
   - A pretrained model as a teacher during training only. The circuit still does all the seeing and moving.
   - A pretrained model that also hands the circuit an "idea" signal while it works. The project's exp12 is close to this: the pretrained model reads the screen and a standard attention layer finds the button.
   - No outside model. Nothing so far suggests a small circuit can pick up common sense from toy runs or from text training at this size.

## C. Teaching it by feedback, so that corrections stick (owner's wish)

9. **Feedback by showing and by better-or-worse choices.** Not started.
   The owner draws the stroke as it should be, or picks the better of two tries. A short practice session after each correction makes it permanent. Earlier tests showed new learning can be added without losing old skills if the old part is frozen or rehearsed, and not otherwise.
   Needs: a way to undo the last correction, and a check after each one that older skills still pass.
10. **A small set of practised correction words** (smoother, bigger, slower, further left). Not started. It is the same kind of ability as entry 2.
11. **Free sentences.** Last. They need a language model to turn a sentence into the corrections of entry 10, which is the same teacher question as entry 8.

## D. Holding something in mind across a pause

12. **Read, wait in silence, then act** (plan step 2; three-way test agreed with the other agent). Running when this was written; see [CONTINUE_HERE.md](CONTINUE_HERE.md).
    If no version passes, candidates for the one allowed second round: a fully settled starting state, and showing each symbol for longer than one 20 ms beat.
13. **Recalling a stated fact.** The re-run champion holds charge for minutes but cannot use it after a pause of a few seconds and cannot recall a stated fact. The project's exp11 scored 2 to 9% with its memory part against 0 to 6% without, where guessing is 1.6%. No test has passed.

## E. Signals in and out (the owner's lane ideas)

14. **How a symbol arrives.** One lane per symbol: 97 to 99% (passed). Four shared on/off lanes: about 41%. One lane by level or by pulse length: at guessing.
    Avenue: whether the squeezed forms work with more practice (queued) or with each symbol shown for longer.
15. **A general lane that gets a copy of everything.** It only learns when the labelled lanes are switched off part of the time, and then reaches 18 to 34% with those lanes off (mark 90%). With no labelled lanes at all the circuit stays at 2 to 3%, where the standard network reaches 97%.
    Avenue: other switching-off schedules, and a wider general lane.
16. **Keys or dials on the way out.** One output per key reads 97 to 100% of symbols. Two dials read 71 to 75% for 16 keys and 88 to 89% for 64 keys.
17. **Typing through a function at its own pace.** 61 to 67% against a mark of 90%. The fixed start did not move it.
18. **Rising gates only on the input ports** (the other agent). Untested. Sound and cheap to try. A closed gate is still slightly open, so "zero current" is too strong.
19. **A separate fast readout** (the other agent). The bench's outputs already do not feed the inner pool. The project's files show 6 to 14 times less drift per step with it, but that experiment changed other things at the same time.
20. **Pruning the dedicated lanes after training** (the owner's prune test). Kept 61 to 76% of the skill against a mark of 80%.

## F. Building on a model you already have

21. **Growing a trained circuit** (new port, new inner points, new outputs). Works if the old part is frozen or rehearsed.
    Avenue: growing many times in a row, which is what learning from feedback (C) would need.
22. **Whether toy findings hold at larger size.** Not tested. The champion's own training was steady. The unsteadiness found at toy size was a fault in the reviewing agent's bench (the start was recomputed during training), so the fixed start is a rule for the bench and a check to make on any new training script.

## G. Hardware and scale

23. **The board.** Its place is at the end of each skill, not the start. It is where a circuit that already works in simulation is run with real wires and real timing. It does not help the circuit learn.
    - Now: one narrow test. Repeat the board loop test that missed its mark (44% against 50%), unchanged, five times.
    - First real milestone: take a toy skill that has passed in simulation (the pointer or the pause test) and run the same trained circuit through the board. The mark is the same score, within a small margin fixed in advance.
    - Later: the pointer's output wave leaves through the board in real time. The main goal does not require this, because the pointer can also be driven by a function in software. It matters for the wider aim that any signal on a wire can go straight into the circuit.
    - To check: whether the board runs a digital copy of the circuit's equations or has real analog parts. The reviewing agent did not inspect the board's design files. What the result files show is that messages to and from the board work (708 of 708) and that the "rewiring" in the one recorded test was done by the program on the PC. See [CONTINUE_HERE.md](CONTINUE_HERE.md).
24. **A paid cloud run.** Not yet. A text run gives a better small text model and none of the abilities above. It becomes worth paying for when the pause test and the pointer test pass at toy size, and then for pointer and drawing practice, not for text.
25. **Running the toy bench faster.** Setting `KMP_BLOCKTIME=0` made a practice update take 2.9 s instead of 4.0 s on a busy PC and changes no number.

## H. Does the circuit grok? (owner's question, 5 December)

26. **Late, sudden generalisation after long practice ("grokking").** Not tested, so not known.
    In standard networks it is not a matter of size. It was first seen in networks about as small as the toy circuit (which has about 280,000 adjustable values), on small rule-based tasks. It needs three things: a limited set of practice examples that can be learned by heart, practice that continues long after those are all right (often 10 to 1,000 times longer), and a steady pressure toward simpler solutions (weight decay).
    The toy runs here cannot show it. Their pools of practice examples are large and they stop after 1,500 to 4,000 updates. What they show is gradual gain with practice: copy-typing reaches 70 to 83% at 1,500 updates and 93 to 95% at 4,000.
    First test: the pointer test, because it has a fixed set of practised positions and is the main goal. Run it 20 to 50 times longer, with and without weight decay, circuit and standard network side by side, recording the practised and the never-practised scores throughout. A late jump on never-practised positions would be grokking. Marks and predictions first. Check first whether the training recipe already contains any such pressure; I have not seen one in it.

## I. Language for communication (owner's question, 5 December)

27. **Conversation text instead of story text.** Not tested. It fits the aim better than stories, since language is only for communication.
    Cheapest first test: continue the champion's training on a small public collection of everyday conversations. That is about an hour or less per try on a desktop graphics card, so no cloud run is needed. Then score two things: replies to openings it never practised, and whether it can use something said two turns earlier.
    Expect chat-shaped replies without understanding. The champion cannot recall a stated fact or use what it holds after a pause of a few seconds (see D).
28. **A small command-and-correction language tied to the pointer** (reviewing agent's suggestion). A few hundred request and correction phrases, each tied to an action it has practised: "draw a circle", "bigger", "further left", "what are you drawing?". This serves the main goal more directly than general conversation and can be tested at toy size. It builds on entries 2 and 10.
29. **Letting a pretrained model do the talking.** The project's original plan pairs a pretrained language model with the circuit: the model understands and speaks, the circuit sees and moves. It is the quickest route to something the owner can talk to, and it is the same decision as entry 8.

## J. Words about itself (owner's question, 5 December)

30. **Asked "what does the circuit feel like?" after text-only training.** It would type whatever the training text makes likely, or nonsense. The words would not be connected to its own signals, because nothing in text-only training makes that connection. This is not cross-domain thinking: only one kind of signal ever went in.
31. **Grounded self-report** (the testable version of the idea). Teach it words for a few of its own measurable states: where its pointer is, which lane is active, whether it is holding a word. Then ask about states and combinations it was never taught to describe, and check the answers against the recorded signals. Correct answers there would be language tied to its own senses and actions. It is the reverse of entry 2 (a word selects an action), and "what are you drawing?" in entry 28 needs it. Not started.
32. **Crossing between two kinds of signal.** Cross-domain ability can only be shown when two kinds of signal are learned and the test pairs them in a way that was never practised. For example: shapes learned by drawing and shape words learned from text, then a request in words for a pairing never practised. Not started.
    Whether the circuit feels anything is not something a test can show. What can be shown is whether what it says about itself is true.

## K. Memory across the machine (owner's idea, 11 December)

33. **The circuit as a memory manager for a large model.** A small, always-running network on the bus predicts which weights, memories or device readings a large model will need next, and fetches them from slow storage (an SD card, flash, the PC, other devices) before they are needed. It combines Apple's "LLM in a Flash" (weights kept in flash; only what the next word needs is fetched) with the circuit living on the wire. It can be trained from hindsight: after each step it is known what was actually used, and that, shifted back by the fetch time, is the target, so no gradient has to pass through the storage.
    Not part of the current line, which is circuit-first: this serves a large model (entry 29's route). Small learned prefetchers for large models are already an active research area (the side chat named MoE-SpeQ, SPICE and SpecMD for mixture-of-experts models, and CacheScout for agents; not checked here). A circuit would have to beat those predictors on stall time to add something. The circuit-first version, the circuit fetching its own notes, is N3 in `lane_bench/proposal_write_and_seal.md`. Kept as an idea. Not started.

## Settled, for reference

- **Saving and reloading a circuit is exact.**
- **The unsteady toy training** was the bench's fault and is fixed by one fixed start.
- **Copy-typing** passes at toy size with 4,000 updates (93 to 95% on three seeds).
