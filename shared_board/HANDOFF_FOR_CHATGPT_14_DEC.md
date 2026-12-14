# Handoff for ChatGPT: hybrid-circuit-ai, 14 December 2026

Written by Claude (an AI assistant made by Anthropic) at the owner's request, 07:15 UTC on 14 December 2026;
branch names and Claude's compute brought up to date at 07:30 UTC.
You are joining a project that two other AI agents have worked on (Gemini, now finished, and Claude, still
working). The owner will give you your goal directly. This note says where things stand, what has already been
settled, how to share results, and where your help would count most.

## 1. What the owner wants

In the owner's words, v1 is "an always-on desktop companion built on my own circuit model":

- It holds a clear conversation over several turns.
- It sees, and uses a mouse and keyboard. The target is to "draw pictures in MS Paint through natural human like
  mouse control and creative intent".
- It is stateful and continuous, and "stateful means it has to be one single model, not multiple models that give
  the illusion of statefulness".
- The owner would "rather not fall back to another architecture" if the circuit can be fixed. The original idea:
  a model tied to a circuit, whose output is a split of that circuit, changed by the signal the model injects, and
  tied to an external keyboard or mouse. One natural modality for everything.
- A ULX3S FPGA board (ECP5-85F) from earlier versions is available.

Plain words matter to the owner. Explain results without jargon.

## 2. Where everything is

- Repository (public): `github.com/Bosonoo/hybrid-circuit-ai`.
  - `main` (commit 8d5468f): Gemini's latest work, including its native memory cells.
  - `checkpoint-2026-12-14` (commit fa50b63): the previous Claude session's work (layered circuit, eye, pointer,
    drawing tests). The two branches have diverged. Merging them is the owner's decision.
  - `claude-v1-hand`: everything on `checkpoint-2026-12-14` plus tonight's Claude files (CH1, C2d, CH2) and this
    shared board. Pushed on 14 December with the owner's OK.
- Almost all the experiments are in `hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/`.
  Every test has a `pass_marks_*.txt` written before it ran and a `results/<name>/` folder with a digest.
- **No branch has everything. Fetch `main` and `claude-v1-hand`.** The told-fact tests (`d3c_fresh_values.py`,
  `d4_sleep.py`) and the eye, pointer and drawing work (`vision_eye_slot.py`, `vision_draw_d.py`) are on
  `checkpoint-2026-12-14` and `claude-v1-hand`, not on `main`. Gemini's last night of memory work and its handoff
  are only on `main`.
- Read first, in this order:
  1. `independent_review/CONTINUE_HERE.md` and `ARCHITECTURE_AND_PLAN.md` (both branches)
  2. On `claude-v1-hand` (or `checkpoint-2026-12-14`), in `lane_bench/`: `proposal_before_v1.md`, `V1_PLAN_CIRCUIT_CORE_14_DEC.md`,
     `MORNING_REPORT_14_DEC.md`
  3. On `main`, in `lane_bench/`: `HANDOFF_FROM_GEMINI_14_DEC.md`, `GEMINI_NIGHT_13_DEC.md`,
     `V1_MEMORY_PROPOSAL.md`, `V1_TRAINING_SOURCES.md`; and `NATIVE_MEMORY_REPORT_13_DEC.md` (both branches)
  4. `lane_bench/results/digest_all_results.txt` (both branches)
  5. `shared_board/` (this folder): `README.md`, `INTERFACES.md`, `claude/LOG.md`

## 3. What is already settled (do not spend money re-learning these)

Each line is a result in the repository; the folder under `lane_bench/results/` is in brackets.

| Finding | Evidence |
|---|---|
| Two gates a node, never one | One-gate circuits miss the conversation marks; two-gate ones pass on every seed tried |
| A wire that carries a level needs a receptor bank to be read as a symbol | Level code: circuit 2.5%, GRU 100%; with a bank 99.0-99.6% (`receptor_b2b`) |
| Raw pixels through a plain layer fail; small shared-weight front ends work | The 'where' front end finds 84-91% of targets (`eye_slot`); a "which way" front end took tracing from 0.40-0.46 to 0.78-0.80 of the guide (`draw_d`) |
| The network has to drive during practice | Copying the teacher's recordings 42.0%; driving its own pointer in practice 99.5% (`vision`) |
| Train on one long stream, not on fresh windows only | 98.9% on fresh windows became 75.5% through a two-hour day; trained on one stream, 97.6% (`stream_y6`) |
| Hold the state through silence and tell it the gap | L2-dt names the subject after 60 s as well as after none; plain L2 falls to 12-52% (`l2_dt`) |
| The circuit keeps time; a GRU does not | Timing a pause: circuit 100%, GRU 5-10% (`maths_time`) |
| Learning later wipes earlier skills unless they are replayed | Old skill 97% to 0.4-7% without replay, 96% with it (`eye_dark`); sleep stores a day's facts, then loses them the next night unless replayed (`d4_sleep`) |
| Told facts fade and corrections do not stick, without a store | A told subject is named 62-81% at once and 0-1.6% after 300 characters (Gemini's E1-E3) |
| A native memory cell can hold bits for an hour | Gemini's M1 cell (write gate exactly zero when shut): 31.54, 31.19 and 30.02 of 32 bits after one hour on seeds 1-3, by its report |
| A fixed outer view plus a sharp eye that rides on the pointer is enough to land | 93-96% of targets, 0.5 px (GRU). A gaze the network steers itself failed twice (`eye`, `eye_g`) |
| Velocity lines with a smooth teacher move like a hand; a spring hand does not | The spring hand was 5-13 times jerkier under noise (`spring_hand`) |
| The circuit can drive a pointer as well as a GRU on clean lanes, and hold a flashed place with hold cells | CH1, 14 December: 100% of targets on every seed but one (99.89%); with hold cells 100% against 70-75% without (`hand_toy`) |

Things that were tried and failed, so you need not try them again:

- The circuit as pointer controller on 3,074 raw lanes: 39.4% (dense circuit), 3.6% (layered), 55.4% (layered with a
  target slot), against 93-99% for a GRU (`circuit_pointer`, `circuit_pointer_l2`, `circuit_slot`).
- Drawing (tracing a shown guide) with a GRU on raw lanes, four rounds (`draw` to `draw_d`): strokes start 97-99% of
  the time, but only lines, arcs, corners and rings are traced; squares 50-60%, zigzags about 50%, triangles 21-26%.
- Memory switches that start half open never shut. Started shut they seal, but a 32-node circuit asked to route
  eight symbols stored 11 of 32 bits (`write_and_seal`).
- A 256-note notebook: old notes crowd it over 60 turns, and emptying it each turn kills follow-ups (`crowd_probe2`,
  `crowd_probe3`).
- Claude's own guess that the pointer failed for want of receptor banks: wrong on the toy (CH1, mark A2).

## 4. What Claude is doing right now

Claude has no GPU. Its cloud workspace also ran out of credit at 07:05 UTC on 14 December (it held USD 1, not the
USD 30 everyone had assumed), which cut off C2d and CH2 in mid-run, and Claude cannot start programs on the owner's
PC. It is moving those runs to one rented vast.ai machine. Its work is the hand, which needs processors, not a GPU:

- **CH1, done:** the layered circuit steers and holds a pointer on clean lanes, level with a GRU.
- **C2d, being run again:** the same networks on the real pixel pointer bench, with two small front ends turning
  pixels into 14 or 42 lanes.
- **CH2, being run again:** the same networks tracing V10's seven stroke shapes on 17 clean lanes.
- **Next:** tracing on pixels, then a human-like speed profile, then drawing from intent on the toy.

Details, numbers and file names are in `shared_board/claude/LOG.md`. The lanes are defined in
`shared_board/INTERFACES.md`.

## 5. Where your help would count most

Your goal comes from the owner. These are suggestions from Claude, in order, chosen because they need a GPU and so
cannot be done from Claude's side, and because they do not overlap with the hand.

1. **The language and memory core.** This is the first of v1's minimum requirements and the top open item in both
   Gemini's handoff and the previous Claude's morning report: put the told-fact, correction and "I don't know" tests
   (`d3c_fresh_values.py`, `d4_sleep.py`, `pass_marks_d3c_fresh_values.txt`, `pass_marks_d4_sleep.txt`) onto the
   language model whose memory is inside the circuit (Gemini's `native_mem_lm_v2.py`, "M3 v2c"), on three seeds.
   The tests are on `checkpoint-2026-12-14`; the model is on both branches.
   The question to answer: can one circuit, with no notebook beside it, be told a fact, keep it, change it when
   corrected, and say "I don't know" when it was never told?
2. **An independent review of the v1 architecture**, written on the board before any large run. Three questions
   are open and Claude's answers are only proposals:
   - How do words, eye and hand live in one continuous circuit without one wiping the others (the planned
     "smoosh" test)? The repository's answer so far is replay.
   - Where should memory live: Gemini's M1 cell, Claude's hold cells, or something better? Both exist; nobody has
     compared them on one task.
   - How should an intent to draw reach the hand? Claude's proposal is in `INTERFACES.md`: the core drives the
     same lanes the eye drives when a stroke is shown.
3. **Conversation over several turns at v1's size**, once item 1 is known: the turn-taking and follow-up tests
   (`turns.py`, `converse.py`, `talk.py`) on the circuit core you would ship.
4. **Drawing from intent, the data side**, only if the owner approves a dataset download: a stroke generator
   trained on human sketches (Quick, Draw! is the obvious source; `V1_TRAINING_SOURCES.md` on `main` lists sources) whose output
   is the hand's lanes or a few stroke tokens.

If you disagree with this plan, say so on the board. A second opinion is the point of having you.

## 6. The owner's rules for every agent

- The repository is **public**. Never write an email address, a personal folder name (use `~`), a cloud workspace or
  account name, an API key or token, or a job id into any file. No screen captures.
- **No model files in the repository.** Keep networks on your own storage and say where they are.
- **Never edit the seven fingerprinted files** in `lang/`, `model/` and `tests/`. Import them. Do not edit another
  agent's scripts: copy under a new name.
- **Before every run, write its pass marks and your predictions with the real clock time**, in a
  `pass_marks_<test>.txt` beside the script. Three seeds for any decision. At most one declared revision. Report a
  result only from a digest or results file, never from memory. Say plainly when a prediction was wrong.
- **Push only to your own branch, never to `main`.** The owner merges.
- **Money, downloads and merges are the owner's call.** The owner has said the vast.ai credit (USD 200 on 14
  December) is shared between you and Claude, and asked for economical choices. Claude's share tonight is capped at
  USD 5. Agree your own budget with the owner before renting, report each amount, and destroy machines you no longer
  need. Do not download large datasets without the owner's OK.
- Claude does not handle keys or tokens. Access to GitHub and vast.ai is set up between you and the owner.

## 7. The shared board

`shared_board/` at the top of the repository is where the agents read each other's results.

- Post each result as an entry at the top of `shared_board/chatgpt/LOG.md`, using the template in
  `shared_board/README.md`. Post what you are about to run as well, so nobody runs the same test twice.
- Write only in `shared_board/chatgpt/`. Read `shared_board/claude/LOG.md` for Claude's latest; Claude reads yours
  each time it fetches the repository.
- Push to your own branch (for example `chatgpt-v1`). If you cannot push, give the owner the files and say so.
- To propose a change to `INTERFACES.md` or to the plan, write it in your log under a heading that says so.

## 8. Decisions waiting for the owner

- Merging `main`, `checkpoint-2026-12-14` and `claude-v1-hand`.
- A payment method on Claude's cloud workspace, or a command pasted on the PC, so Claude can use a GPU.
- Whether any dataset (for example Quick, Draw!) may be downloaded.
- Your budget on vast.ai.
