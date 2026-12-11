# Hand-over: where the work stood on 5 December 2026, 10:35 am

> **11 December 2026: the newest hand-over is [HANDOFF_GEMINI_11_DEC.md](HANDOFF_GEMINI_11_DEC.md). Read it first.**

Written by the reviewing agent at the end of its session, for whoever continues: the project owner, the other agent, or a new session on another computer. Everything needed is in this folder. Read this page, then [ARCHITECTURE_AND_PLAN.md](ARCHITECTURE_AND_PLAN.md).

## In short

- **The aim, in the owner's order of importance (stated 5 December):** natural mouse control comes first. The goal is a model with some basic common sense that can draw a genuinely artistic picture with a pointer it moves itself. Typing and language are mainly for communication. Signals should reach the circuit directly, without borrowing another model's eyes or ears. It is not meant to beat transformers at text.
- **What that does to the plan:** the pointer work (step 3) moves ahead of everything about text. A paid text-training run does not serve this aim. See "What I would do next".
- **Also wanted (asked 5 December; not designed or tested yet):** to correct it in plain words and have the correction stick for good. My suggested order: first feedback by showing (the owner draws the stroke) and by better-or-worse choices between two attempts, made permanent by a short practice session in which older skills are rehearsed; then a small set of practised correction words (smoother, bigger, slower, further left); free sentences last, because they need a language model to turn them into those corrections. Nothing in the project learns from a correction yet, and the named-target test (a word that selects an action) is at 28 to 47% against a mark of 85%.
- **Plan step 1's main runs are done.** The first set of lane tests was run again with the one fixed start, on three seeds: all 45 runs finished and none failed to run. One mark of eleven passed. The declared second pass (more practice) was queued and had not finished.
- **Plan step 2 was started at 10:22 am and had no result yet.** It is the three-way pause test: read a word, wait in silence, then type it.
- **Nothing after step 2 has been started.**
- **Runs that finished after this page was written are on the first PC only** until someone copies them here (see "Results that finished later").

## Step 1: the first set again, with the fixed start

Marks and predictions were written before the runner existed: [lane_bench/pass_marks_step1.txt](lane_bench/pass_marks_step1.txt). 256 inner points, 1,500 updates, seeds 1 to 3, every seed counts. Scores are per cent right. The scored table is `lane_bench/results/step1/digest.txt`; it is made by `step1_digest.py` and shows the state at the last push.

| # | Test | Mark | Seed 1 | Seed 2 | Seed 3 | Result | Same-size standard network, seed 1 |
|---|---|---|---|---|---|---|---|
| 1 | Copy-typing, never-practised 4-symbol words | 90 | 79.3 | 82.8 | 70.3 | missed | 100 |
| 2 | One lane per symbol | 90 | 96.7 | 98.8 | 97.7 | **passed** | 100 |
| 3 | Four shared on/off lanes | 90 | 42.6 | 39.8 | 41.6 | missed | 100 |
| 4 | One lane, symbol given by level | 90 | 3.3 | 1.6 | 2.5 | missed | 100 |
| 5 | One lane, symbol given by pulse length | 90 | 3.5 | 3.1 | 3.3 | missed | 98.6 |
| 6 | Two dials for 16 keys (symbols right) | 95 | 75.2 | 71.0 | 73.8 | missed | 100 |
| 7 | Two dials for 64 keys (symbols right) | 90 | 89.0 | 88.5 | 88.4 | missed | 100 |
| 8 | Typing at its own pace | 90 | 66.6 | 60.5 | 64.5 | missed | 99.8 |
| 9 | General lane, tested with the labelled lanes off | 90 | 18.0 | 27.1 | 34.4 | missed | 100 |
| 10 | Pointer at never-practised positions | 90 | 81.5 | 79.1 | 74.1 | missed | 93.8 |
| 11 | Pointer to a named target | 85 | 46.8 | 28.0 | 47.2 | missed | 78.9 |

What it shows so far:

- **The fixed start helps most where a symbol has its own lane.** One lane per symbol went from 67 to 84% with the faulty start to 97 to 99%. One output per key reads 97 to 100% of symbols at 16 and at 64 keys (no mark was set for those two).
- **Copy-typing needs more practice, not a different design.** It misses at 1,500 updates (70 to 83%) and passes at 4,000 (93 to 95% on the same three seeds, run earlier: `lane_bench/results/recipe/e1_rest0_s*.json`).
- **Squeezed inputs stay hard.** Four shared lanes give about 41%. A single lane, by level or by pulse length, stays at guessing.
- **Three tests did not move with the fix:** typing at its own pace (61 to 67%), the pointer at new positions (74 to 82%) and the named target (28 to 47%). These are the ones a longer run may not rescue.
- **Two dials for 64 keys miss by a point or two** (88 to 89% against 90%). The second pass will show whether practice closes that.
- **Steadiness:** of 45 runs, one fell more than 25 points from a check above 50% (one output per key, 16 keys, seed 3: 29 points). I had predicted none.
- **My predictions:** right on the overall count (one pass of eleven) and on most single lines. Wrong on four shared lanes (I said 50 to 85%; it is about 41%), on seed 3 of the general lane (34%, I said under 30%) and on the steadiness line.

Still to come for step 1, all queued on the first PC, all declared in the pass-mark file before any run:

- **Second pass:** 4,000 updates for every marked run that missed (all but marks 1 and 2), with their no-mark partners. 39 runs, results in `results/step1/rest_4000/`. No third pass.
- **Flat start (side question, no mark):** the same 15 runs on 3 seeds from a flat 0.5 V start, results in `results/step1/flat/`. "As good" means no more than 5 points below the fixed start on at least two of three seeds.
- **Standard network on seeds 2 and 3:** `results/step1/gru/`.

## Step 2: read a word, wait in silence, then type it

Marks, decision rule and predictions: [lane_bench/pass_marks_step2.txt](lane_bench/pass_marks_step2.txt), written before the script existed. Script: `lane_bench/step2.py` (`selftest` passes). Scoring: `lane_bench/step2_digest.py`.

- **A**: the toy circuit as it was, no capacitor past 2 s.
- **B**: the last 64 of the 256 inner points get capacitors of 2 to 18 s. Nothing else changes.
- **C**: B, and those 64 points are isolated the way exp11 isolates its memory part, with voltages kept as 64-bit numbers.
- **Standard network**: the ceiling, and the check that the task can be learned at all.

The mark is 90% of never-practised 3-symbol words typed back after a 2-second silence, on all three seeds. The rules below are fixed. Whoever scores the runs applies them and does not choose:

1. If the standard network does not pass on all three seeds, the test is declared not valid as designed.
2. A passes: no large capacitors and no memory part are needed for a 2 s pause at this size. A does not pass and B does: large capacitors are enough. B does not pass and C does: the isolated memory part earns its place. If two pass, the simpler one is taken.
3. C in 32-bit (`step2.py C32`) is run only if C does better than B, as defined in the file.
4. If no circuit version passes: one second round on the same seeds with at most two changes. The changes and new predictions go into the pass-mark file, with the clock time, before it starts. No third round.

Each circuit run also saves its trained weights (`results/step2/weights/`, on the PC that ran it only, because the repository leaves out model files). They are there for looking inside before choosing second-round changes.

One thing I noticed after the marks were fixed, and left alone: the fixed start is the circuit's state 0.3 s after a flat 0.5 V start. The slow points of B and C have not settled by then, so they drift a little during a silence, in the same way for every word. It is the same start the project's own code uses. If the second round is needed, a fully settled start is a candidate change.

## How to run what is missing, on any computer

From `independent_review/lane_bench`, with the project's Python environment (PyTorch; the processor is enough; no graphics card is used):

```
python -I -B step1.py selftest
python -I -B step2.py selftest
python -I -B step1_jobs.py                 # prints the job lines for the main set
python -I -B step1_jobs.py second <runs>   # the second pass
python -I -B step1_jobs.py flat23          # flat start, seeds 2 and 3
python -I -B -u pool.py <jobs file> --slots 10 --logs <folder>
python -I -B step1_digest.py main second flat
python -I -B step2_digest.py
```

- **A jobs file** has one line per run, `<name> | <script and arguments>`, and a last line `END`. `results/step1/jobs.txt` and `results/step2/jobs.txt` are the two that were used. A pool that is started again runs every line again, so list only what is missing.
- **Set `KMP_BLOCKTIME=0` in the environment before starting a pool.** Idle threads then sleep instead of spinning. On a busy 8-core PC one practice update of step 2 took 2.9 s instead of 4.0 s. It changes no number.
- **Time on an 8-core desktop:** a step-1 run of 1,500 updates takes 9 to 14 minutes with ten jobs going. The nine step-2 circuit runs take roughly 3 hours together.
- **Do not mix computers inside one comparison.** The runs repeat exactly on one machine. On another machine the last digits can differ, and training can then take a different path. Run all seeds and versions of one family on the same machine.

## Results that finished later

At the time of this page the first PC was still working through its queue: step 2 (12 runs), step 1's second pass (39), the flat start (45) and the standard network on seeds 2 and 3. If their result files are in `lane_bench/results/` here, someone has pushed them. If they are not, either copy the bench's `results` folder from that PC over `lane_bench/results` (leave out `*.pt`, and check the logs for local paths and names first), or run them again with the commands above.

## What I would do next, in order

Every idea still to be tried, with where each one stands, is in [RESEARCH_AVENUES.md](RESEARCH_AVENUES.md). The short list:

1. Let the queue finish, score it with the two digest scripts, and write up steps 1 and 2 with the predictions that were wrong.
2. Apply step 2's rule as written, including the second round if no version passes.
3. Step 3 of the plan, now the most important one: a pointer that carries over to new positions. Compare flat pixel lanes with the other agent's weight-shared local patches. Write the marks first. After it, in this order: follow a path, draw a smooth stroke between shown points, draw while seeing its own canvas, then draw a named simple shape. The project's drawing hand (`hil/stroke_hand.py`) is the nearest existing part. Natural movement needs examples of natural movement: recordings of the owner drawing with a mouse or pen would be the best source, if the owner wants to make them.
   Where the common sense comes from is an open decision for the owner. A small circuit will not pick it up from a toy run, so the realistic source is a pretrained model used as a teacher, with the circuit still doing all the seeing and moving.
4. Fix one loosely worded cell on the corrections page if it still reads "There is no control without the memory part" (row 17): the exact statement is that the short-practice version was never run without the memory part. The build of this push already carries the corrected wording.

## The other agent's four suggestions, checked against code and result files

1. **Rising gates only on the input ports.** Sound and cheap to test. "Zero current" is too strong: a closed gate is still 0.0001 to 0.06 open at the bench's starting values, and the circuit loses its direct way to notice a quiet lane.
2. **Step 2 as a three-way test.** Agreed and done as above. It is the control exp11 lacks: its run without the memory part had capacitors capped at 0.35 s and long practice only.
3. **Weight-shared local patches for the pointer.** The right first candidate for step 3. Note that exp3 failed its own marks and lost to the bright-spot baseline on the moving picture.
4. **A separate fast readout.** The bench's outputs already do not feed the inner pool. The result files show 6 to 14 times less drift per step, not 10 to 35 times, and exp10 changed other things at the same time.

## The board

It is connected to the first PC. I would use it for one narrow test and nothing else for now: repeat the board loop test that the corrected report marks NOT PASSED, unchanged, five times, with its own marks left exactly as they are, and report each run's result file. In the one recorded run the error fell 44% against a 50% mark and the change detector fired on neither the real change nor the noise. Five repeats show whether that was a near miss or the usual outcome. Steps 2 and 3 are about what the circuit can learn, not where it runs, so the board cannot help with them yet. The project's board safety rules stay in force.

## Working rules that paid off

- Pass marks and predictions are written before the code that could meet them. One declared revision, never a third try.
- Three seeds, every seed counted, and a same-size standard network beside every circuit run.
- A claim is checked against the result file and the code that wrote it, not against a summary.
- The seven fingerprinted files in `lang/`, `model/` and `tests/` stay untouched. No model files go into the repository.
- Other agents share the graphics card on the first PC. The toy bench does not need it.
