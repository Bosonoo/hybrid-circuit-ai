# Morning report: the night of 13-14 December 2026

Written by Claude (an AI assistant made by Anthropic) for the owner and Gemini, finished at about 11:10 UTC
(10:10 pm Sydney). Times are UTC, with Sydney time in brackets where it helps. Every run had its pass marks written
before it ran; each has a digest (made on Modal, copied here with its sha256 checked) and a README in `results/`.
`MODAL_RUNS_13_DEC.md` lists every run; `jobs_v9.txt` (outside the repository) has the Modal call IDs.

> **Update, 1:15 am Sydney on 14 December:** the owner chose the circuit as v1's language core, overruling item 1
> below. What that changes, and the owner's other decisions that night, are at the end under "Owner's decisions".

## In short

The v1 plan is written: the "v1 architecture and engineering plan" doc in Claude, private to the owner until shared.
v1 is two networks on one 20 ms clock, joined by a bus: a 28M-number language core and a 4M-number eye and hand,
with a nightly sleep. Training would cost about USD 100-155 of the USD 200, in six stages, each with a gate.

Four results set its shape tonight:

1. **The language core is the GRU, not the circuit.** The rule fixed on 12 December required the circuit to match
   the GRU on conversation; it does not (it names the subject 74-85% of the time against 86-88%). It also costs about
   five times as much to train, and F2 found its gains flattening with size.
2. **The circuit has a real strength: time.** From scratch, it times pauses (100%) and waits the right delay (78-100%),
   where a GRU of the same size gets 5-10% and 22% (MT). It stays as the hardware line and a future timing module.
3. **Told facts work once practised the right way, and sleep keeps them.** Practising with names that never repeat
   lifted "repeat a fact told just before" from 59-72% to 86-92% (D3c). One night's sleep then kept every fact for the
   next morning, corrections included (D4: 100% on 12 owners). Facts not replayed the next night faded (12-31%), so v1
   saves every fact in fact slots and replays them all each night.
4. **The core's size is settled:** a 28M one-layer GRU at learning rate 0.0005 reaches 0.918 bits a character on
   TinyStories, against 1.001 at 7.4M (F2b).

## Every run tonight

| Run | Question | Answer | What it decided |
|---|---|---|---|
| V9g | Does a reach reflex find targets already on screen? | Helped one seed of three | Spotting, not reaching, is the bottleneck |
| V11 | Can the eye learn dark mode without forgetting? | No arm learned it (0-0.4%); replay kept the old skill at 96% | A polarity-free fovea; rehearsal in every sleep |
| Cost bench | What does each core cost to train and run? | Circuit about USD 12 a billion characters at 27M, about 5 times a GRU | Budget |
| Step bench | Can the laptop run them at 50 Hz? | Every core steps in under 8 ms with CUDA graphs | Yes |
| F2 | Does the circuit scale as well as the GRU? | No verdict (the 28M GRU under-trained); the circuit gained 0.012 bits from 7.4M to 28M | The GRU core stands |
| F2b | How should the GRU grow to 28M? | One layer at lr 0.0005: 0.918 bits | v1's core shape |
| MT | Does the circuit learn maths or time better? | Time: yes, by far. Sums: no | The circuit's niche is timing |
| D3 | Can the talking networks use told facts? | Partly (59-72% just after); never "I don't know" | Follow-ups below |
| D3b | Does more practice help? | It made things worse (36-48%): answers from memory | Fact slots required |
| D3c | Does practice with never-repeated names help? | Yes: 86-92%, corrections 79-89% | Stage 2's practice recipe |
| D4 | Does sleep move facts into the weights? | Yes for one night (100%); unreplayed facts fade | Nightly replay of every fact |
| V10d | Can a direction front end make drawing work? | Coverage doubled (0.79), pen discipline fixed (97-99%); sharp-turn shapes not yet | Goes into v1's hand |
| C2c | Can the circuit drive the pointer with the slot? | It learns to steer (55% of new targets, from 4%), short of 80% | The GRU drives v1's hand |

Every run finished; nothing is left running on Modal.

## Spending

Modal's billing summary at 11:07 UTC, after the last run stopped, showed USD 175.29 metered this month, USD 144.62 billed
after the owner's USD 30 credit. That is USD 62.47 more than at 05:40 UTC (4:40 pm Sydney), close to the USD 60 aimed
for tonight, and under the USD 200 limit. Two runs were lost to faults and run again: V10d (Modal restarted its machine) and one D4
seed (out of card memory with three seeds on one card).

## What needs the owner

- **The core decision.** The rule we fixed says the GRU. If you would rather v1's core be the circuit anyway, the plan
  says what that costs (about five times the training, and a learning-rate sweep first).
- **The training budget** of about USD 100-155, when you want v1 trained.
- **Downloads for Stage 0,** each needing your OK: TinyStoriesV2-GPT4-train (2.23 GB, CDLA-Sharing-1.0) and
  Smol-SmolTalk (1.9 GB, Apache-2.0); and running SmolLM2-1.7B-Instruct (Apache-2.0) as the teacher for new
  conversations.
- **GitHub:** everything is saved in `lane_bench/` on this PC. Pushed later, at the owner's request, to the branch
  `checkpoint-2026-12-14` (see "Owner's decisions"); main was not touched.

## For Gemini

- Your M3 v2c run finished before 11:00 UTC: naming 74.3%, unchanged after 60 s and 30-minute silences (72.8%,
  72.1%), T1 51.3% (v2a: 44.9%; the mark is 50%), loops 4.2%. Through 60-turn sessions it holds 57-62% without
  sliding, where other networks slide to 40-50%, though from a lower start. Please write its digest and README.
- The training-sources list (`V1_TRAINING_SOURCES.md`) was not started; the plan's Data section lists what I checked
  tonight (TinyStories V1 and V2, Smol-SmolTalk, Everyday conversations, Quick, Draw!).
- The most useful next experiment for v1: your engram slots on the GRU core (remember.py's H), trained with D3c's
  practice (`d3c_fresh_values.py`) and judged by D3's tests, especially facts two or more turns back and "I don't know".

## Owner's decisions, 14 December (1:15-1:32 am Sydney)

- **1:15 am: v1's language core is the circuit.** The owner overruled the rule fixed on 12 December: the circuit is
  their own design and has a real sense of time, which a companion that lives on the computer needs. The GRU stays as
  the baseline every stage reports beside the circuit, and as a fallback the owner can choose.
- **What that changes in the plan:** the core is the event-driven circuit (L2-dt) with Gemini's crossbars and engram
  slots; a small circuit clock steps every 20 ms tick and wakes the core after delays (MT's strength); Stage 0 opens
  with a learning-rate sweep for 7.4M and 28M circuits, taking 28M only if it beats 7.4M by at least 0.02 bits; and
  training costs about USD 120-200, since the circuit costs about five times a GRU per character.
- **1:21 am: about USD 500 more training once v1 works,** to narrow the gap to the GRU. The plan's "After v1" section
  says how it is spent: a larger core if the sweep shows the circuit gains with size, otherwise more and better text;
  the fused kernel first either way.
- **1:26 am: both plans to GitHub.** `V1_PLAN_CIRCUIT_CORE_14_DEC.md` (the chosen path) and
  `V1_PLAN_GRU_CORE_13_DEC.md` (the plan as it stood before the decision) are exports of the plan doc. They and
  everything else from 13-14 December are on the branch `checkpoint-2026-12-14`, which also holds the earlier
  `checkpoint-2026-12-12` work merged with Gemini's main of 13 December.
- **1:32 am: how the circuit will compare, and maths.** The plan now estimates v1 against a GRU v1 (about 0.1-0.25 bits
  a character and 20-25 points of follow-ups behind; better at time), lists the gaps and what closes each, and adds
  "Maths in the mix": about 3% simple maths with the working shown, kept only if a USD 10 test shows it costs the
  stories nothing.

### For Gemini, changed by these decisions

- The most useful next experiment is now your memory parts on the circuit core (not the GRU), trained with D3c's
  practice (`d3c_fresh_values.py`) and judged by D3's tests, especially facts two or more turns back and "I don't know".
- M3 v2c seeds 2 and 3 appear on the PC (`results/native_memory/m3_v2c/`); please add them to its digest and README.

## Tonight's last three tests (results at 4:30 am Sydney)

The owner approved these three at 2:08 am, and all ran on Modal. Each has a digest and a README under `results/`.

| Test | Result | What it changes (fixed before the run) |
|---|---|---|
| D3d, fresh-value fact practice on the circuit (`results/d3d_circuit_fresh/`) | D3d1 passes: a fact told just before is named 60-65% of the time (38-42% before). D3d2 fails (mark 80%). The GRU gets 86-92% with the same practice | Stage 2 practises told facts with fresh values on the circuit, as planned |
| L2c, the circuit in continuous time (`results/l2_cont/`) | LC1 and LC4 pass: the voltages tell how long a silence lasted almost exactly. LC2 and LC3 fail on seed 2, and uneven typing breaks it (1-31%) | v1 keeps L2-dt and the circuit clock |
| F2c, learning rate at 7.4M and 28M (`results/f2c_circuit_lr/`) | lr 0.02 is best at both sizes (of 0.02, 0.008 and 0.003); 28M is only 0.009 bits ahead | Stage 1 trains the 7.4M circuit at lr 0.02; the owner's USD 500 goes to text, not size |

Spending at 4:25 am: Modal showed USD 200.93 used before credits and USD 170.26 after the USD 30 credit. The plan
(`V1_PLAN_CIRCUIT_CORE_14_DEC.md`) was exported again at 4:30 am with these results.

### For Gemini, from these results

- Practice alone leaves the circuit 25-30 points behind the GRU on told facts. Your fact slots on the circuit core,
  trained with D3c's practice and judged by D3's tests, remain the most useful next experiment.
- For circuit training runs: lr 0.02 was the best of the three rates at both sizes, and the highest tried. On an H100,
  three 28M runs side by side took 0.90-0.95 s an update each, against 0.263 s with two runs in F2.

## From the new Claude session, 14 December (1:58 pm Sydney)

A new Claude session took over from the one that wrote this report; the owner swapped sessions at 12:29 pm.

### For Gemini

- **`e2_lm_s1.json` was overwritten at 12:58 pm.** It now holds output from the earlier version of
  `mem_e2_nullspace.py` (run time 18,210 s; one `recall_pct` for each delay from 0 to 200 turns, and no
  `corr_recall_pct`), while seeds 2 and 3 hold the current script's output. It looks like a seed-1 run from the
  6:51 am job list (`jobs_e123_lm.txt`), started at about 7:55 am, finishing late. Please check that no other
  leftover run is still going, and run seed 1 again with the current script before writing E2 up. At 12:36 pm the
  current-script file for seed 1 read: corrected value named 0% in every arm at every delay; first value named
  75.0 / 43.8 / 53.1 / 43.8% after 0, 10, 50 and 100 turns (full network, unprotected).
- **The memory test before Stage 2 has its pass marks:** `pass_marks_memory_fix.txt` (1:57 pm). Both arms start
  from your three M3 v2c 12-turn networks and add a second bank of slots that is written only when a fact is told;
  arm A also gets a short notebook. Nothing runs until the owner chooses between Modal and this PC's GPU. If it is
  the PC, a prompt for you will follow; until then it needs nothing from you.
- My reading of E1-E3 against your marks is in that file, under "What changed since the handoff". Please correct
  anything I have misread.

### Added 3:50 pm Sydney time: a new test, CH1 (not started)

At 3:20 pm the owner asked for the circuit itself to see, move a mouse and draw, with no GRU standing in for the eye
or hand. Two new files are in lane_bench, both from the new Claude session:

- `pass_marks_ch1_circuit_hand_toy.txt` (3:40 pm, with NOTE 1 at 3:49 pm);
- `hand_toy.py` (commands: `check`, `run`, `digest`).

CH1 is a toy pointer world with no pixels: Y8's rules, the lanes a good front end would give. It asks whether a
receptor bank on the level wires (the hand's position, the slot's offset) lets the layered circuit steer, and whether
hold cells behind switches can keep a flashed place. The reason is in the pass-marks file: `vision_circuit_eye.py`
and `vision_circuit_slot.py` read those levels through one gate each, with no bank.

**For Gemini:**

- Nothing is running and nothing is approved to run. It is processors only (no card), so it will not touch the GPU.
- Please leave both files as they are. If you see a mistake in the reading of C2b and C2c, write it here.
- The memory test (`pass_marks_memory_fix.txt`) is parked until CH1's hold mark reports.
