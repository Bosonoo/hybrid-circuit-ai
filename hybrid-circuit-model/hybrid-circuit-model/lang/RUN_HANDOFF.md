# Handoff: run the language experiment

For the agent running this on Kayne's PC. Written by Claude Code on 3 Dec 2026. Every path is relative to the circuit project root (the folder that holds `lang\`, `model\` and `runs\`). Run every command from that folder.

## Your job

Run the experiment in `lang\` exactly as it was built, watch it until it finishes, and send Kayne the report it writes. You are the operator here, not the designer.

The experiment is the first test of whether Kayne's conductance circuit can learn to predict text at all. The code, the settings and the pass marks were fixed before any real run so that the result can be trusted. A clean "no" is as useful as a "yes". A result from changed code, changed settings or a re-run is worth nothing, because nobody can tell what was tested. So if anything looks wrong, the right move is always to stop and tell Kayne, never to fix it.

It takes about 4.5 hours of GPU time. The first answer arrives about 35 minutes in.

## What the experiment is

- **Question:** can one dense gate-coupled circuit (`model\gpu_circuit.py`) learn to predict the next character of simple English?
- **Score:** bits per character on held-out text (the last 5% of the file). Lower is better.
- **Three things are compared:** the floor (letter-pair counts), the circuit, and the ceiling (an ordinary recurrent network, a GRU, with the same number of trainable numbers, same text, same order, same passes).
- **Text in and out:** each character pushes a current into its own input node for 20 ms, and the output node with the highest voltage is the circuit's guess. Training mixes 2 and 4 exact steps per character, and the finished circuit is also scored at 8 steps, a step size it never trained on.

`lang\README.md` has the full design. Read it once before you start.

### Pass marks (locked)

1. **Beats the floor:** the circuit's score is below the letter-pair floor's.
2. **Closes half the gap:** (floor - circuit) / (floor - ceiling) is at least 0.5.
3. **Step check:** the score at 8 steps per character differs from the score at 4 by no more than 10% of what the circuit gained over the floor.
4. **Three seeds:** marks 1 to 3 hold for all three seeds at the main size.

If you think a mark is wrong, say so in your notes with your argument. Do not change it and do not score against a different one.

### Stages

| Stage | What runs | Expected time |
|---|---|---|
| `dryrun` | 40 updates at the pilot size, to check speed and GPU memory | 1 min |
| `pilot_circuit` | 2,048-node circuit, 3 passes, seed 42 | about 29 min |
| `pilot_ceiling`, `pilot_ceiling_b` | the GRU at two learning rates; the better is the ceiling | a few minutes each |
| `dryrun_main` | 20 updates at 4,096 nodes | 1 min |
| `main_circuit_s42`, `s43`, `s44` | 4,096-node circuit, 3 passes | about 74 min each |
| `main_ceiling_s42`, `s43`, `s44` | the GRU at the main size | about 5 to 10 min each |

That is 11 stages. The ceiling times at these sizes are estimates; they have never been run.

## What has and has not been tested

- **Tested:** every stage on a 400 KB stand-in text at small sizes; starting detached; refusing a second copy; carrying on after a stop; the status command; the report; the download step's size check; and that the real address answers with exactly 19,447,282 bytes.
- **Not tested:** any run on the real text, any size above 40 updates, and the full 4-hour chain. The first real numbers will be new to everyone, so there is nothing to compare them against.

## Before you start

Do all five. If any fails, stop and tell Kayne.

1. **Kayne has said go, including the download.** The launcher fetches one file: `TinyStories-valid.txt`, 19,447,282 bytes, from the Hugging Face dataset `roneneldan/TinyStories` (licence CDLA-Sharing-1.0). It is saved beside the git repo, not in it.
2. **The GPU is free.** Stop every job of your own first: tone-reader runs, memory runs, evaluations. Ask Kayne to close LFM3 Chat. Then run `nvidia-smi`: memory in use should be under about 3 GB, with no other Python process on the card.
3. **The code is unchanged.** Run the status command below and open `runs\lang_report.md`. Its "Code fingerprints" must match this table exactly.

   | File | Fingerprint |
   |---|---|
   | `lang/chars.py` | `2f398dfef530b5b8` |
   | `lang/circuit_lm.py` | `c3b0870d6d06fde5` |
   | `lang/train.py` | `963e81767b0410d6` |
   | `lang/baselines.py` | `659720d86f7f4c81` |
   | `lang/run_all.py` | `903ba67e098ee037` |
   | `model/gpu_circuit.py` | `716d31b9ea43c3a4` |
   | `model/circuit.py` | `3c27a1ce2dd34e26` |

4. **There is at least 5 GB of free disk space.**
5. **Nothing else heavy will run on this PC until it finishes**, including your own CPU jobs.

## Start it

Use the LFM3 environment's Python (it has PyTorch) and keep the `-I` flag.

Status, which runs nothing and is always safe:

    ..\..\lfm3\.venv\Scripts\python.exe -I lang\run_all.py --status

Start, detached, so it survives your command tool timing out (PowerShell):

    Start-Process -FilePath (Resolve-Path "..\..\lfm3\.venv\Scripts\python.exe").Path -ArgumentList '-I', 'lang\run_all.py', '--download' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden

If your shell is cmd.exe, wrap that whole line in `powershell -NoProfile -Command "..."`.

Use exactly these flags. The only flag Kayne may ask you to add is `--passes 2` (about 3 hours in place of 4.5). Do not add any other flag.

Within two minutes `runs\lang_logs\launcher.log` should show: launcher started, the text at 19,447,282 bytes, `[dryrun] finished`, a speed line, and `[pilot_circuit] started`.

## Watch it

Check about every 20 minutes with the status command, and with:

    Get-Content runs\lang_logs\launcher.log -Tail 15
    Get-Content runs\lang_logs\pilot_circuit.log -Tail 5

What healthy looks like:

| Where | Healthy |
|---|---|
| `dryrun` | at least 15,000 characters a second (33,000 was measured), at least 4.5 GB of GPU memory free |
| `dryrun_main` | at least 6,000 characters a second (12,500 was measured), about 6.7 GB used, at least 8 GB free |
| A circuit stage's log | a new line at least once a minute; the training score starts near 5 to 6 and falls |
| The launcher | holds off Windows sleep by itself; do not shut the PC down |

Tell Kayne at four points: after the dry run (speed and expected finish time), after the pilot and its two ceilings (the first answer), after each main seed, and at the end.

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| "The launcher is already running" | You started it twice. Nothing was changed. | Nothing. Use the status command. |
| `[dryrun]` or `[dryrun_main]` "slower, heavier or with less free GPU memory than planned" | Something else is using the GPU. | Free the GPU. Delete only `runs\lang_dryrun.json` (or `runs\lang_dryrun_main.json`), then start again. |
| "[stage] stopped with an error" | A stage crashed. | Read the last 30 lines of `runs\lang_logs\<stage>.log`. If it says CUDA out of memory, free the GPU and start again. Otherwise start again once. If it fails again, stop and send Kayne those lines. |
| "FAILED: the loss stopped being a number" | The circuit's training blew up. That is a result. | Stop. Report it. Do not retry. |
| "The pilot circuit did not beat the letter-pair floor" | Mark 1 failed in the pilot. That is a result. | Stop. Report it. Do not use `--keep-going`. |
| The download fails, or the size is wrong | Network trouble, or the file changed. | Use the fallback below once. If the size is still not 19,447,282, stop. |
| Status says "not running" with stages unfinished and no error in `launcher.log` | The PC restarted or the process was killed. | Start again with the same command. It carries on from its last checkpoint. |
| A circuit stage's log has no new line for 10 minutes | It may be stuck. | Check `nvidia-smi`. If the GPU is idle, stop that Python process and start again once. Tell Kayne. |

Fallback download, only if `--download` fails:

    New-Item -ItemType Directory -Force ..\..\..\data\tinystories | Out-Null
    Invoke-WebRequest -Uri "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt" -OutFile ..\..\..\data\tinystories\TinyStories-valid.txt -UserAgent "generic-client/1.0"
    (Get-Item ..\..\..\data\tinystories\TinyStories-valid.txt).Length

The last line must print `19447282`. Then start again without `--download`.

Anything not in this table: stop, leave everything as it is, and tell Kayne what you saw.

## Rules

Each of these exists because breaking it makes the result untrustworthy.

- **Do not edit anything in `lang\`, `model\` or `tests\`**, not even to fix a bug. Report the bug.
- **Do not change settings:** no other flags, sizes, seeds, learning rates or number of passes.
- **Do not delete or rename result files, logs or checkpoints.** The one exception is the two dry-run result files, and only when the launcher tells you to.
- **Do not re-run a finished stage**, and do not run the experiment twice to compare. Each stage runs once.
- **Do not run anything else heavy** while it runs. A slower run still finishes, but its timings become meaningless and it may run out of GPU memory.
- **Do not commit or push anything** as part of this task unless Kayne asks.
- **Do not start follow-up work** (tuning, bigger sizes, other texts) when it finishes. That is Kayne's decision once he has read the report.
- **Keep this separate from the tone-reader work in `grow\`.** Do not mix the two in one run or one report.

## Reporting

The launcher writes `runs\lang_report.md` after every stage, from the result files. It has the pass marks, every score, the step check, the text each model wrote, timings and the code fingerprints. It is the report.

- **After the pilot:** send Kayne the "Results against the pass marks" table and the two pilot samples from that file, copied as they are.
- **At the end:** send Kayne the whole file, unedited. Check that its fingerprints still match the table above, and say so.
- **Then add, in your own words, only these three things:** what you ran and when (the commands, start and end times); anything that went wrong and what you did about it; and anything in the logs that the report does not show.

Do not restate the results in other words or other measures, do not lead with a figure that is not a pass mark, and do not call a mark passed that the table shows as NO. Do not say what the result means for the project. That is for Kayne and the review.

## Done means

- `runs\lang_report.md` shows 11 of 11 stages done, or the launcher stopped at one of the designed stops in the table above.
- The status command says the launcher is not running.
- Kayne has the report and your three notes.
