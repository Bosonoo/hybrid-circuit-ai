# Handover to Gemini: where the work stands on 11 December 2026, about 2 pm

This was written by Claude (the agent that ran the work from 9 to 11 December) for Gemini, which takes over now.
The owner asked for a full handover covering the experiments still running and what comes after them. Everything
below is in the repository at https://github.com/Bosonoo/hybrid-circuit-ai (branch `main`). The repository is
**public**.

Read this page first. Then read, in this order:
1. `lane_bench/MORNING_REPORT_11_DEC.md`: every result from 10–11 December in plain words. Section 7 covers this
   morning.
2. `CONTINUE_HERE.md` and `ARCHITECTURE_AND_PLAN.md`: the older hand-over (5 December) and the overall plan.
3. `RESEARCH_AVENUES.md`: all the ideas, numbered 1–33, with what is settled.
4. The `lane_bench/pass_marks_*.txt` file for any experiment you touch. Each one holds the marks, the predictions,
   every result and every time-stamped note, in the order they happened.

All paths below are relative to `hybrid-circuit-model/hybrid-circuit-model/independent_review/` unless they start
with `~` (the owner's home folder).

---

## 1. Running right now, and what to do when it finishes

**Four vision runs** (seeds 2 and 3 of the two vision networks that passed at seed 1). They were started at
12:46 pm through `pool.py` and are separate background processes, so they keep running after this session ends.

| job | command (run from `lane_bench/`) | log |
|---|---|---|
| vision_events_dagger_s2 | `vision.py all --mode events --seed 2 --dagger --gpu-mem-gb 1.6` | `results/vision/logs/vision_events_dagger_s2.log` |
| vision_look_dagger_s2 | `vision.py all --mode look --seed 2 --dagger --gpu-mem-gb 2` | `results/vision/logs/vision_look_dagger_s2.log` |
| vision_events_dagger_s3 | `vision.py all --mode events --seed 3 --dagger --gpu-mem-gb 1.6` | `results/vision/logs/vision_events_dagger_s3.log` |
| vision_look_dagger_s3 | `vision.py all --mode look --seed 3 --dagger --gpu-mem-gb 2` | `results/vision/logs/vision_look_dagger_s3.log` |

- At 1:42 pm all four were at update 1,400 of 3,000, about 2.3 s an update. They should finish training around
  2:45 pm, then test themselves (about a minute each).
- The job runner's log is `results/vision/pool_vision_dagger_s23.log`. It prints `finished <job> exit=0` for each
  job and `pool done` at the end.
- Each test writes `results/vision/test/<mode>_dagger_s<seed>.json` and prints a line starting with
  `[vision events_dagger s2]` (and so on) in the job's log.
- The trained networks are saved outside the repository, in `~/Documents/data/vision/vision_<mode>_dagger_s<seed>.pt`.

To check on them (PowerShell, from `lane_bench/`):

```powershell
Get-Content results\vision\pool_vision_dagger_s23.log
Select-String -Path results\vision\logs\vision_*_dagger_s[23].log -Pattern ' update |\[vision|Traceback' | Select-Object -Last 8
```

**When all four have finished:**

1. Fill this table from the four JSON files, next to seed 1 (seed 1's numbers are final). Marks: V1 ≤ 1.0 px,
   V2 ≥ 90%, V2s ≥ 90%, V3 ≥ 90%.

   | way of seeing | seed | V1 moving | V1 after stop | V2 hit in 2 s | V2s at power-on | V3 quiet |
   |---|---|---|---|---|---|---|
   | events | 1 | 1.018 ✘ | 0.500 ✔ | 99.48% ✔ | 0% ✘ | 98.59% ✔ |
   | events | 2 | | | | | |
   | events | 3 | | | | | |
   | look + events | 1 | 0.882 ✔ | 0.521 ✔ | 98.70% ✔ | 0% ✘ | 92.77% ✔ |
   | look + events | 2 | | | | | |
   | look + events | 3 | | | | | |

   JSON keys: `V1_err_moving_px`, `V1_err_after_stop_px`, `V2_hit_within_2s_pct`, `V2s_hit_within_2s_pct`,
   `V3_quiet_pct`. Also report `V2_median_ms` and `V2_directness`.
2. Append a `RESULT revision, seeds 2 and 3` block to `lane_bench/pass_marks_vision.txt`, in the style of the blocks
   above it, with the time read from the clock. State which marks hold at **all three seeds** (that is the rule: a
   mark passes only if every seed passes it).
3. Add the three-seed table to `lane_bench/MORNING_REPORT_11_DEC.md`, section 7.3, replacing the sentence "Seeds 2 and
   3 of (b) and (c) are running now."
4. Commit and push (section 6 below).

If a run crashed (a `Traceback` in its log), the usual cause on this machine is the card-memory cap. Look for
`OutOfMemoryError`. Rerun only that job with a cap 0.4 GB higher, and add a one-line time-stamped note to
`pass_marks_vision.txt` saying so. Do not change anything else.

---

## 2. Where everything stands (results, all honest; failures included)

**The owner's goal** (stated 9 December, refined since): a circuit model that reads a real-time signal and controls
an output signal itself. It stays quiet below a threshold, then drives a mouse or keyboard at human speed. Language
is for communication. The main line is **circuit-first** (the owner decided this on 11 December: "continue with the
circuit model for now"). "A big model drives the circuit" is a separate, later line.

The overnight request (10–11 December) was to get it "communicating properly back and forth".

| what | network | result |
|---|---|---|
| Back-and-forth conversation, 12 turns | **H** (a GRU, the same size as the circuit, plus a copy path) | **Passes every mark at three seeds.** It names the subject 86–88% of the time, carries it into follow-ups 77–82%, loops 1–4%. Talk to it: `remember.py chat --arm H --seed 1 --data turns12 --device cpu` |
| Back-and-forth conversation, 12 turns | **circuit E** (the circuit with notebook and copy path), seed 1 | **Passes 6 of 7 marks.** M1 98.9%, M2 70.6%, C1 94.5%, T1 follow-ups 58.6% (control 0%), S1 92/100, loops 6.8%. **Fails S2:** in a long session it names the subject only 45% as often as fresh (mark ≥ 50%). From about turn 4 it sometimes answers the *previous* question. Seeds 2–3 not run (rule: only if seed 1 passes everything). |
| Conversation as one continuous stream (the owner's idea) | stream_shared (a GRU) | Learns timing itself: answers 0.3 s after you stop, never talks over a pause, silent through a minute of nothing. Names subjects 67%, follow-ups 71%. **Fails S2** (reuses earlier subjects in long sessions). `stream.py chat --seed 1 --run stream_shared --lanes shared --device cpu` |
| Vision: reach a target on a made-up screen | GRU, three ways of seeing | Events only and look-then-events: 99.5% / 98.7% of targets in 2 s, quiet otherwise (seed 1, after the DAgger revision). Every pixel through a plain layer fails every mark. Changes cannot see a target already there at power-on (0%). Seeds 2–3 running. |

**One fault, seen twice.** The circuit E failure and the stream failure look alike: an older subject wins over the
newest one. My recommended fix is to give each note in the notebook its age, so the copy path can prefer the newest
question. The owner has **not** yet said yes to running it (asked at about 1 pm, no answer).

---

## 3. The machine

- **Windows 11 laptop**, 16 processor threads, 32 GB memory, **RTX 3070 Laptop GPU with 8 GB** (WDDM driver).
- **Repository:** `~\Documents\Bosonoo AI` (a clone of the GitHub repo).
- **Python:**
  - GPU: `~\.venvs\hybrid-circuit-gpu\Scripts\python.exe` (torch 2.14.1+cu130, no Triton, so no torch.compile).
  - CPU: `~\.venvs\hybrid-circuit-cpu\Scripts\python.exe`.
  - Always run project scripts with `-I -B -u` (isolated mode; the system Python cannot run the bench).
- **Where trained networks go:** never in the repository.
  - Conversation networks: `~/Documents/data/answer/remember/`.
  - Vision networks: `~/Documents/data/vision/`.
- **Other projects' processes run on this PC. Leave them alone:** a pytest run from `~\Code\bosonoo`, a `run_web.py`
  dev server, and Steam. Never force-stop a process you did not start.

---

## 4. Rules (these are the project's working rules; keep them)

1. **Pass marks and predictions are written before a run**, in the experiment's `pass_marks_*.txt`, with the time
   from the clock (`Get-Date`). Anything changed later goes in a time-stamped note below, never by editing what was
   written before.
2. **Three seeds and a same-size GRU ceiling.** A mark passes only if every seed passes it. Seed 1 runs first; seeds 2
   and 3 run when seed 1's pre-registered rule says so.
3. **One declared revision per experiment.** If a run fails, write down why (with evidence, such as a probe) before
   changing anything. The single revision is declared in writing, with new predictions, before it runs.
4. **Report failures plainly**, with numbers. Do not round a fail into a pass (for example V1 moving 1.018 against a
   mark of 1.0 is a fail).
5. **Never edit the seven fingerprinted files** in the repo's `lang/`, `model/` and `tests/` folders. Import them
   unchanged. New arms go in new files or in `remember.py` / `vision.py` (the lane_bench scripts are ours).
6. **No model files in the repository** (see section 3).
7. **The repository is public.** Before every commit, replace the Windows user-folder path with `~` in every file you
   add (logs and job files especially; error tracebacks contain it). In code, use `Path.home()`. Check from the
   repository root with
   `git diff --cached --name-only | ForEach-Object { Select-String -Path $_ -Pattern ([regex]::Escape($HOME)), ([regex]::Escape($HOME -replace '\\','/')) -List }`.
   It should print nothing. Never write the user-folder name itself into a file, this check included.
8. **The owner's email address is private.** Never put it in a file, request or commit.
9. **The card:**
   - at most 5 jobs at once;
   - check free memory first (`nvidia-smi --query-gpu=memory.used --format=csv`);
   - give every job a `--gpu-mem-gb` cap.
   On 10 December nine jobs wedged the driver. Even four vision runs beside one circuit run slowed everything to a
   crawl today: vision practice waits on the card at every tick.
10. **Job files** (`results/.../jobs_*.txt`) must be written **without a byte-order mark** (PowerShell's `Out-File`
    adds one; use `Set-Content -Encoding ascii` or write them from Python).
11. **Proposals are approved to be written, not run.** Every `proposal_*.md` file (section 7) says the owner approved
    writing it up only. **Ask the owner before starting any of them**, and ask which order they want.
12. **Downloads:** the owner pre-authorised downloads for the overnight goal. For anything new and large (for example
    the Quick, Draw! files in `proposal_crossing.md`), state the file sizes and get the owner's OK. Check licences
    first.
13. **The owner is learning.** Explain in plain words, give **one** reasoned recommendation, and push back where an
    idea is wrong or weak. They value honesty over good news.

---

## 5. How to run things

**The job runner.** Write a jobs file, one job per line, `<name> | <script and arguments>`, ending with a line `END`.
Then start the pool detached (from `lane_bench/`):

```powershell
Start-Process -FilePath "$HOME\.venvs\hybrid-circuit-gpu\Scripts\python.exe" -ArgumentList "-I","-B","-u","pool.py","results\vision\jobs_X.txt","--slots","2","--logs","results\vision\logs" -RedirectStandardOutput "results\vision\pool_X.log" -RedirectStandardError "results\vision\pool_X.err" -WindowStyle Hidden
```

Each job's output goes to `<logs>/<name>.log`. If a log file name is still in use from a stopped run, rename the
old log (for example `_oom_1149.log`) or give the new job a new name.

**The scripts** (all in `lane_bench/`):

- **`remember.py`**: the conversation experiments.
  - Arms: A (plain circuit), B (capacitor memory), C (notebook), D (question's letters held lit), **E** (C plus copy
    path), G (GRU), **H** (GRU plus copy path).
  - Commands: `all` (train, then test, speak, converse, followup), `train`, `test`, `speak`, `converse`, `chat`.
  - Key options:
    - `--data turns` (runs of 1–3 turns) or `--data turns12` (1–12 turns);
    - `--init-from <run name>` to continue from a saved network;
    - `--lr`, `--passes`;
    - `--chunk` (rows at a time, same update);
    - `--graph` (circuits only: the fast replayed update);
    - `--tag` (a name inside the run's name, so a new recipe does not overwrite old files);
    - `--gpu-mem-gb`.
  - The recipes that worked:
    - **H:** `all --arm H --data turns --chunk 32`, then `all --arm H --data turns12 --init-from turns_H_s1 --lr 0.0005 --passes 2 --chunk 16`.
    - **Circuit E** (`results/remember/jobs_turns_g_E.txt`): `all --arm E --data turns --tag g --graph --gpu-mem-gb 2.5`, then `all --arm E --data turns12 --tag g --graph --init-from turns_g_E_s1 --lr 0.005 --passes 2 --gpu-mem-gb 2.5`. About 3 h for the first stage and 1 h for the second, with the card to itself.
- **`stream.py`**: conversation as one continuous stream of 20 ms ticks (the owner's idea). `--lanes shared --reset 0.05` is the version that works (`stream_shared`).
- **`vision.py`**: the made-up screen.
  - Commands: `check` (the pixel model and test bench, no network; must print ALL PASS), `train`, `test`, `all`.
  - `--mode frames|events|look`; `--dagger` (the network drives in practice; the version that works).
- **`pool.py`**: the job runner (above).
- **`probes_10_11_dec/`**: every probe and check script from 10–11 December. Its `README.md` says what each checks.
  The important ones: `piece_check.py` (the replayed circuit update gives the same gradients) and `vision_why.py`
  (why the first vision run missed targets).

**The circuit's fast update** (`remember.py`, class `Replay`). A circuit update is thousands of tiny steps, and the
card spent its time starting them. `--graph` records one 64-character piece once (forward, and forward plus learning)
as a CUDA graph and replays it along the run, passing the gradient back piece by piece. It gives the same loss and
gradients (checked to 1e-5) and uses under 0.4 GB of the card.

Two earlier versions failed:
- recording whole updates ran out of card memory;
- a dozen recordings took 8 GB of the PC's memory and stalled.

Do not go back to recording whole updates.

---

## 6. Committing

- Commit and push to `main` after each result. The owner wants **everything** in the repository: code, results,
  logs, pass marks, probes, ideas and proposals.
- Before committing, replace the user-folder path with `~` in new files (rule 7). Re-check the staged files.
- Write commit messages in plain words: what was found, then what changed. End the message with a line naming the
  agent that wrote the commit, as the earlier commits do (theirs end with a `Co-Authored-By:` line).
- Do not commit network files (`*.pt`), and do not force-push.

---

## 7. What comes next (the owner sets the order; ask before running any of these)

**My recommendation, in order, with reasons:**

1. **Report vision seeds 2 and 3** (section 1). This needs no approval: it finishes running work.
2. **The cheap stream-fault check** in `lane_bench/proposal_write_and_seal.md`. It needs no training (evaluation only):
   it tells apart "repeated notes outvote new ones" and "the newest note is not known". Circuit E and the stream GRU
   both fail on an older subject beating the newest, so this check decides what the fix should be before anyone
   trains one. If the newest note is not known, run **notes with their age** (each note carries its age, so the
   copy path can prefer the newest) on circuit E, as one declared revision of `pass_marks_turns.txt`, with H beside it.
3. **The rematch** (`proposal_rematch.md`). The conversation circuits use one gate per node, while an earlier
   experiment (exp6) found two gates about 4× more efficient. Every circuit-versus-GRU comparison so far is slightly
   unfair to the circuit. Fix this before drawing conclusions from those comparisons.
4. **Circuit pointer** (`proposal_circuit_pointer.md`): the vision task with the circuit instead of the GRU, if the
   three vision seeds agree. This is the step toward the owner's mouse demo. Per the proposal, cloud spending (the
   owner has a $200 budget) waits until this passes.

**All proposals written today** (by a side chat, at the owner's request; written up, **not approved to run**):

| file | what it proposes | runs after |
|---|---|---|
| `proposal_write_and_seal.md` | Memory that holds: hold switches started shut, switches reaching exactly zero, 1-bit latches, against a GRU ceiling, with tests at 10 s and 60 s. Also the stream-fault check; N1, a learned "write now" node; N2, a 4,096-note notebook; N3, a paged notebook with a map (from "LLM in a Flash"), with fetch delays and training from hindsight | circuit E's result (done) and the vision rerun |
| `proposal_layered_circuit.md` | Arm L: circuit E in 4 layers, each node's step v' = a·v + b, so practice can compute all time steps at once (a parallel scan); new file `layered.py` | circuit E's result (done) |
| `proposal_rematch.md` | E2 (two gates), ES (a per-node speed switch), E2S; new file `rematch.py` | — |
| `proposal_circuit_pointer.md` | The vision task with lane_bench.py's two-gate circuit on event input, with the GRU's DAgger recipe; new file `vision_circuit.py` | three vision seeds agree |
| `proposal_spring_hand.md` | The mouse controller: four pull lines and a fixed spring hand against speed control; GRU first (Part A), then the circuit | vision seeds reported |
| `proposal_crossing.md` | Crossing from words to drawing (shapes learned by drawing, words from text); later human drawings from Quick, Draw! and a PenGPT teacher (downloads need the owner's OK) | the circuit pointer, for stage 2 |
| `proposal_timing.md` | The circuit on its own ground: irregular time (long pauses, step rates, skipping silence), against H and H with an elapsed-time input | — |
| `proposal_event_vision.md` | The vision proposal that has now run (`vision.py`) | done |

The owner's newest idea, the circuit as a memory manager for a large model, is `RESEARCH_AVENUES.md` entry 33. It is
kept as an idea, not a planned run.

---

## 8. Things learned the hard way (so you do not repeat them)

- **Practice must look like the test.** Circuit E only held conversations after practising runs as long as the test.
  The stream only coped with a blank start after practising occasional power-on resets.
- **Imitation learning's copycat trap:** if the teacher moves the cursor in practice, the network learns "move when
  the cursor is already moving". Fix: let the network drive in practice (DAgger) while the teacher labels the states
  it reaches. That took reaching from 42% to 99.5%.
- **A plain layer cannot find a small object in a cluttered picture.** Raw pixels need a convolution in front; events
  avoid the problem by showing only what moved.
- **The card's memory caps:** `look` vision runs need 2 GB, `events` 1.6 GB, circuit E with `--graph` 2.5 GB.
  Smaller caps fail at once with `OutOfMemoryError`.
- **Vision practice waits on the card at every tick** (the network drives the cursor), so do not run it beside a
  busy circuit job. Four vision runs alone take about 2 h; beside circuit E's 12-turn stage they barely moved.
- **The test padding matters:** an earlier test fed networks states they never practised (fixed on 10 December;
  see the morning report, section 1).
- **Leave stopped runs' logs in place, renamed** (`_oom_HHMM`, `_stopped_HHMM`, `_stalled_HHMM`), and note them in the
  pass marks. The owner wants failures kept.
