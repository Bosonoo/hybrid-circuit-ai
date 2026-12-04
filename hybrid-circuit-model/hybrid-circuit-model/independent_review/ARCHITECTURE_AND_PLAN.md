# The architecture I would proceed with, and the plan

5 December 2026. Written by Claude (an AI assistant made by Anthropic), working as an independent reviewer for the project owner. Plain language first. Every statement is marked with how well it is supported:

- **Checked** means I compared it with a result file in this repository or re-ran it myself.
- **Toy** means it was shown on my small test bench (256 inner points, about 300,000 links), on the seeds stated.
- **Proposal** means nobody has tested it yet.

## The goal, in the owner's words (spelling tidied)

> "The main goal of the circuit model isn't really to beat transformer reasoning. It's to create a more grounded reason with native mouse control for drawing, and being able to take in any information that can travel through the circuit without bootstrapping modalities."

The circuit is meant to type through a fixed function driven by an output wave, not to produce text tokens. The aim for now is to consolidate the experiments into one useful architecture.

## The architecture in one paragraph

One circuit. Signals come in on many labelled lanes. The outputs are voltages, and fixed functions outside the circuit turn them into key presses and pointer movement. The cell is the two-gate capacitor the project already has. Every word or episode starts from one fixed starting pattern that is saved with the model. The circuit is trained on tasks that need what it is meant to do (read, wait, then use; point; draw), and not only on guessing the next letter. It is grown in stages, by adding ports and inner points to a trained circuit while the old part is protected. Nothing bigger than this PC is needed until the staged tests below pass.

## Part by part

| Part | What I would build | Why | Support |
|---|---|---|---|
| **The cell** | Two gates on every capacitor (one opens as a voltage rises, one as it falls), conductances that cannot go negative, capacitor sizes spread evenly from small to large, exact stepping. This is `model/gpu_circuit.py` with `gates_per_node = 2`. | It is the one clear gain in the project. At 8 million links the text score went from 1.347 to 1.263, about five times the run-to-run wobble. The 33.6-million-link run scored 1.203, and my re-run from nothing gave the same score to every digit. | **Checked** |
| **The inner pool** | One pool of inner points with capacitors from a few thousandths of a second up to a few seconds. No separate memory part for now. | The memory part adds 0.002 to the score, which is inside the wobble. In my tests the champion's capacitors do hold their charge, but the model cannot use it after 5 to 20 seconds of silence. | **Checked** |
| **The start** | A fixed starting pattern, kept with the model and applied at the start of every word or episode. The simplest one is enough: every inner and output point at the middle voltage. In hardware this is a reset line. Never work the start out again from the weights during training. | This kind of circuit has more than one resting pattern. Working the start out again during training let it flip between them, and the score collapsed each time. With a fixed start the collapses went away and copy-typing passed its 90% mark on three seeds (93 to 95%), two of them held back from the choosing. The flat start scored the same within half a point. | **Toy** (three seeds, copy-typing; also one lane per symbol) |
| **Lanes in** | Wide ports with one lane per thing. Text: one lane per character or per word-piece. Pictures: one lane per pixel. The pointer's own position: its own lanes. Sound, later: one lane per pitch band. Plus a general port of several lanes for anything new. | Spreading a signal over many lanes made it far easier to learn, in the circuit and in a standard network. In the first tests one lane per symbol reached 67 to 84% where four shared lanes reached 31 to 34% and a single squeezed lane 0 to 4%. The standard network needed two to three times longer for the single lane too. Those circuit scores were measured before the fixed start, but the order was the same on every seed. With the fixed start and twice the practice, one lane per symbol reached 99.6 to 100%. The project's word-piece run points the same way: 512 lanes in, and a better score at equal practice (1.144 against 1.261), though other things changed in that run too. | **Toy** (three seeds) and **Checked** |
| **The general port** | Train it by switching ports off in turn, so that neither the labelled lanes nor the general lanes become the only thing the circuit relies on. | A general lane that simply receives a copy is ignored: 0% once the labelled lanes go quiet, in both kinds of network. | **Toy** (one seed) |
| **Lanes out: typing** | One output per key, plus a "no press" output. A fixed function outside reads the highest output and presses that key. The circuit chooses when to press. | Keys were easier than dials for typing (94% against 72% of symbols). Choosing its own pace cost nothing (66% against 60% at a fixed pace). | **Toy** (one seed) |
| **Lanes out: pointer and pen** | Two dials for movement, and one more output for pen up or down. | A pointer steered from raw pixels landed on target 99.7% of the time at positions it had practised, with nothing borrowed from another model. | **Toy** (three seeds) |
| **Training** | The champion's recipe with the fixed start. Mixed 2 and 4 steps per beat, and the 8-step score reported every time. The trainer's notes saved with the model. Pass marks written before each run, three seeds, and a standard network of the same size trained on the same signals as the ceiling. | Stop, save, close, load and carry on gave the same circuit to the last digit, as long as the trainer's notes were saved too. | **Toy** |
| **Growing** | Add a new port, new inner points and new outputs to a trained circuit. Freeze the old part, or practise the old skill alongside the new one. | With the old part frozen, typing stayed exactly as it was. Practised alongside, it kept improving (37% to 74%). With neither, it was wiped out within 200 updates (1%). | **Toy** (one seed) |

## What I would leave out for now

| Left out | Why | Support |
|---|---|---|
| **The self-growing "living shell"** (the detector that decides when to grow, and the sleep gate that decides what to freeze) | The detector did not work in the saved board run: it rated noise (0.043) above the real change (0.028) and fired on neither. The sleep gate failed both times it was used (0.41 V against a limit of 0.05 V). Growing by hand, as in the last row above, already works. | **Checked** |
| **LFM3 as the circuit's eyes** | It works as a bridge, but the reading is done by LFM3 and the locating by a standard attention layer. That is borrowing a modality, which is what the goal says to avoid. | **Checked** |
| **Teaching the circuit LFM3's answers** | It recited the 48 pairs it was trained on and got none of six new questions right. | **Checked** |
| **"Thinking time" as a feature** | The test kept its input switched on and used only puzzles it had practised. It showed an output that takes 40 to 60 thousandths of a second to settle. | **Checked** |
| **The paid cloud run** | Every run so far used one 19 MB text file, and no test shows the design keeps improving with more text. The first paid tier is the size of a run this PC did in 55 minutes. | **Checked** |

## What is still missing for the goal

1. **Using something after a pause.** The champion cannot, and nothing in the project trains for it. For "grounded reasoning" this is the biggest gap.
2. **Carrying over to things it has not practised.** The toy pointer lands on target at least 99.9% of the time at positions it practised and 80 to 85% at new ones. The fixed start did not change that, and the standard network reaches 94 to 95%. Typed words longer than the ones practised: 0 to 3%. New questions: 0 of 6.
3. **Speed of learning.** A standard network of the same size reaches a better text score in 5.6 minutes than the circuit does in 54.7. On the toy bench, with the fixed start, the circuit needs two to four times as many updates as the standard network to reach 90% (copy-typing: 1,900 to 2,500 against 600; one lane per symbol: 800 against 400). Before the fix it looked far worse than that.
4. **Drawing.** There is no test of it yet.

## The plan

Each step has its pass marks written down before it runs, three seeds, and a standard network beside it. All of it runs on this PC.

| Step | What | Pass mark | Cost |
|---|---|---|---|
| 0 | Steady training at toy size | Done: see `reports/02_lane_experiments_2026-12-04.md`, section 6 | Done |
| 1 | Run the first set of lane tests again with the fixed start, at the original practice | The same eleven marks as before. It passed none then, with the faulty start | 1 to 2 hours |
| 2 | A task with a pause in it: read a word, silence for 0.2 to 5 seconds, then type it. Once with capacitors up to 2 seconds, once with capacitors up to 20 | 90% of unseen words after a 2-second silence. This decides whether a memory part is needed, and what kind | 2 to 3 hours |
| 3 | A pointer that carries over to positions it never practised | 90% on target at new positions (the standard network reaches 94 to 95%) | 2 to 3 hours |
| 4 | Drawing at toy size: see a stroke on the pixel lanes, then draw it with the pointer dials and the pen output | To be set against the standard network's score before the run | Half a day |
| 5 | One small circuit with three skills, grown in stages: typing, then a picture port, then pointing and drawing. 1 to 8 million links | Each old skill within 5 points of where it stood before the next one was added | 1 to 2 days |
| 6 | Only then a larger run on this PC, with real text and the tasks from steps 2 to 4 mixed in. Decide on a paid run from the measured learning curves | Does the score still improve when the text is doubled? | To be estimated then |

**The rule for moving on.** If a step fails its marks on three seeds after one honest revision, stop and rethink that part. Do not scale past it.

## How sure I am

This is my best reading, on 5 December 2026, of evidence that is mostly toy-sized and from one to three seeds. The cell and the language scores are well supported. The lanes, the outputs, the fixed start and the growing are supported at toy size only. The plan is untested. Nothing so far shows the circuit doing something a standard network cannot do. The case for it is the one the owner gives: one substrate for every kind of signal, continuous time, and a path to real hardware.

## If a useful assistant is wanted sooner

The route this project started with still stands: LFM3 does the talking, seeing and hearing, which already works on this PC, and the circuit is its hand. That is a separate line from the one above. The two can share the output side: the pointer dials and the typing function.

## Where the evidence is

- The check of the project's results: [`reports/01_verification_2026-12-04.md`](reports/01_verification_2026-12-04.md), with code and raw results in [`verification/`](verification/).
- The lane tests and the fixed-start finding: [`reports/02_lane_experiments_2026-12-04.md`](reports/02_lane_experiments_2026-12-04.md), with code, pass marks and raw results in [`lane_bench/`](lane_bench/).
- The corrections to the public report: [`reports/03_corrections_to_public_report_2026-12-05.md`](reports/03_corrections_to_public_report_2026-12-05.md).
