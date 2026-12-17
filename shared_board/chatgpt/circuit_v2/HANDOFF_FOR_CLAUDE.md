# Circuit V2 handoff for Claude

Last editorial check 2026-12-17 12:41:34 UTC. The owner asked ChatGPT to continue while usage remains. **Do not duplicate a live fit.** Read the newest entry of [LEDGER.md](LEDGER.md), then use the read-only status command below. Later results supersede earlier notes. No V2 branch was published.

## Current priority

**Start here.** Open the existing checkout below and use its PowerShell setup. Run `status.py --latest 20 --verify` and `takeover.py --group wells gamut postcard safety timing --limit 10`. Check actual processes before starting more. Read local results and the newest [ledger](LEDGER.md), including uncommitted work. This is branch `codex/circuit-v2`, local only. US$0 spent. No owner input, public upload, push or external message.

**Best one-visit result.** [POSTCARD.md](POSTCARD.md) uses `v2pigment1/u000250.pt` SHA-256 `668ac0bc18e251d36093b8109a64e85b81537efc9784ef23bf9e8741d90cd896`. A single simulated circuit read a message and correction, typed both replies, clicked the now-preferred paint, drew from a printed request, then typed a delayed answer. It completed 128/119/108 of 128 drawings by seed and 128/116/128 protected cases, 256/256 final answers each. Fit 2 made 12 unsafe presses. Fit 3 missed 11 star, 5 triangle and 4 heart releases. Each fit covered 100% at 3 px, but only 67/69/87% at 1 px. Intentionally engineered attenuation of expected pigment in the motion signal rescued a baseline of zero strokes on every seed. All 6 GPU restart comparisons were exact including 462 remaining ticks for 128 histories. To reproduce on revised fit 3 use `& $py -I -B -u postcard.py --resume v2cardrbase3/interrupted.pt --name claude_revised_restart3` and run `& $py -I -B pen_examples.py`. Limits include eight trained families, withheld sizes and wordings, 64 layouts, only two colours, strokes start at the hand, scheduled app changes. No multi-stroke composition, free desktop or Paint claim.

**Current problem.** [GAMUT.md](GAMUT.md) extends selection to ten colours with four visible, 80 layouts, 320 visits each. `v2gamutbase1/2/3` completed 320/312/320, with no drawing in this test. Fit 2 changed black to white, saw the owner stripes as a target and clicked there in 3 absent cases. First inspect `v2wellsame2` then `v2wellbase2` and `v2wellparent2` in the private directory. The one revision uses neighbouring light support in both axes, no change to learned weights. Also check the opposite-link swap, old two-colour palette, duplicate and high-jitter controls. Do not promote a good seed past a safety failure or loss of an older task.

**Earlier controls.** [PALETTE.md](PALETTE.md) and [CURVES.md](CURVES.md). The same 6,144 mutable language links drove choice and recall. HUE and swapping just those links gave 128/128 valid selections per fit matching the stored or exchanged colour. Removing the contact gave 0/128 correct clicks with verbal recall intact. HUE and HUER still made 16/32/0 and 0/14/0 unsupported choices out of 64 respectively on separate banks. Straight DRAFTR 1,024/1,024, zero with feedback removed. Curves WAVE 835/969/955, WAVER 1,024/984/939 of 1,024 on fresh layouts. Frozen phase zero. Retained printed visits 364/373/370 of 384 for `v2tightfull`, all final recalls right and exact restarts. See [FOLLOWUP.md](FOLLOWUP.md).

**Motor safety and timing open.** EASE improved home visits from 1,024/1,024/966 to 1,024/1,024/1,002 of 1,024 with two held at timeout. The EASER revision failed outright with 921/895/861. Neither is the parent of the palette branch. CPU p95 31.8–36.9 ms under load on Tight and HUER. Check `v2clockgraph1/2/3` and `tensor_clock.py` for the equivalent graph, then remeasure without competing work. The four-hour run belongs to an earlier model. Read the actual JSON and [negative results](INTEGRATION.md). No isolated Windows environment or owner consent to control the owner desktop.

## Where the work lives

- This machine has an existing isolated Git worktree at `~/.codex/worktrees/circuit-v2/hybrid-circuit-ai`, branch `codex/circuit-v2` based on `claude-v1-hand` at `874ce12ea421e9ce18e30a4e34d29fb76ba64bd0`. Open that checkout directly. All new code, documentation, tests and safe aggregate tables live under `shared_board/chatgpt/circuit_v2/`. Run `git status --short` and `git log -5 --oneline` there, including any uncommitted progress. Do not reset, discard or switch another agent's checkout.
- The original work and three tips are preserved in [PROTOCOL.md](PROTOCOL.md). Local milestones include `82eeb93a` (full motor trainer), `05ee403c` (language continuity) and `eee119f9` (button baseline). Use the latest local commit plus working files. The original checkout and GitHub alone will not show this work.
- The release archive is `~/Downloads/v1_run3_nets.tar`. All private results and checkpoints are in `~/Documents/data/hybrid-circuit-v2/`. Every `.pt` has an adjacent digest. Load via `assembly.load` for evaluation. It resolves the architecture from the saved training stage. Use `release.py` first to verify support files, archive members and fixtures. No model or raw private material belongs in Git.
- **US$0 spent on V2. No V2 rental.** Local RTX 3070 laptop, Python 3.13, PyTorch CUDA, NumPy. The owner's project ceiling is USD 200, with cumulative limits 10/50/75/100/130/160 and 40 reserve. This run has an independent paid cutoff of zero. Do not touch other agents' resources. No scale-up orders. Check live rates, active rentals, authorization, storage and transfer, forecast with 25% margin, independent stop and cleanup before any paid work.
- No upload, push, merge, live screen, OS input, external sending, personal capture or existing-file overwrite. The owner asked specifically for local work. No disposable Windows VM has been verified. No real input tests have run. The owner desktop is out of bounds. Do not change the seven protected files or someone else's scripts. V2 is one evolving 5M v1.1 CFB and native sensor and actuator contacts. No separate policy, OCR, LLM, planner or answer injection. A safety guard can only veto, release and log.

## Start in PowerShell

```powershell
Set-Location (Join-Path $HOME '.codex/worktrees/circuit-v2/hybrid-circuit-ai/shared_board/chatgpt/circuit_v2')
git branch --show-current
git status --short
git log -5 --oneline
$py = Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'
$env:CFB_RELEASE = Join-Path $HOME 'Downloads/v1_run3_nets.tar'
$env:CIRCUIT_V2_HOME = Join-Path $HOME 'Documents/data/hybrid-circuit-v2'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$h = $env:CIRCUIT_V2_HOME
Get-Content LEDGER.md -TotalCount 36
& $py -I -B -u status.py --latest 20 --verify
& $py -I -B -u takeover.py --verify --group postcard gamut palette curves drawing integration safety --limit 8
Get-CimInstance -ClassName Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match '--name\s+v2[A-Za-z0-9_-]+' } | Select-Object -Property CommandLine
Get-ChildItem -LiteralPath $h -Directory | Sort-Object -Property LastWriteTime -Descending | Select-Object -First 18 -Property Name,LastWriteTime
& $py -I -B -u release.py
& $py -I -B -u test_v2.py -v
& $py -I -B -u test_contact.py -v
```

[takeover.py](takeover.py) is read-only. Use its verify option to check tracked checkpoint hashes. It reports which registered job names have no results yet and prints the corresponding commands. The current agent can have later commands queued in its live session. Wait until control actually transfers before starting jobs. Do not rerun incomplete folders over the top of existing work. Use the active Python list above and check individual JSON files to distinguish completed, stopped and active jobs. Jobs cost no rental. Keep system commit headroom. This laptop can run out of commit with five simultaneous CUDA Python processes. One or two is sufficient. A count of output files is never a score.

[COMMANDS.md](COMMANDS.md) contains the initial commands, including the exact successful fresh-process restart and all eight pilot thresholds. Use fresh output names. Do not remove a failed run. A completed phase has `summary.json` and the final checkpoint and digest. For an active phase read its `steps.jsonl` last line, last complete `panel_*.json` or `dev_*.json`, and last `u*.sha256`. An absent summary can mean a running or interrupted process. Verify whether training is actually running before starting more. If an old command exits prematurely continue only from a complete matching checkpoint and preserve earlier results.

## What is real

1. The 200-update four-stream smoke run was real Adam training. Original replay failed numeric tolerance. After rebuilding frozen physical matrices identically, a separate process resumed from `v2m0ra/u000100.pt` into `v2m0rb/u000200.pt`. Steps 101–110 matched uninterrupted weights, all state, optimizer, RNG, events and outputs exactly. Check `v2m0rb/replay.json`.
2. The first fully trained pointer is `v2m1s1c/u002000.pt`. It used 2,000 × 16 × 128 = 4,096,000 simulated ticks. The first two processes stopped after 750 and 1,500. All eight development panels were kept. At 500 only 5/128 hits after imitating demonstrations. At 750 reached all 128 after learning on its own errors. Full `v2s2k` gave 2,400/2,400 hits and 2,200/2,200 quiet per theme. Hold .24 px, bell .755/.758, leap .142/.144. Zero human reference data. Strongly engineered colour peaks and profiles, no hidden coordinates. Initial grey transfer collapsed. With the engineered brightness cue on calibrated `v2n20/u001000.pt`, `v2ayn20` scored 98.36% at startup both themes, 99.55/99.66% later, .235/.238 px median hold, 99.24/99.43% quiet on original Y8. It is a separate transfer test.
3. The next motor parent is `v2n20/u001000.pt`. Only 405 move coefficients recalibrated. Direct speech and visual motion originally interfered. `clocked.Grounded` preserves sampled voltages and a single mutable bank. `v2cr20` and `v2cr20fresh` each completed both histories in all 64 matched layouts after correction. Charge swaps reversed all answers, erasure returned unknown. `v2old1` original next-character exams had no category loss. All three original seeds passed 10,000 blank ticks. This is direct legacy character input, not reading owner pixels or pressing keys.
4. The button trials use `surface.py` and `action_eval.py`. The 8 × 8 toy owner glyph is rendered, not supplied as a label. A successful pickup reveals a new target. The toy UI clears after the requested number of releases. Do not claim planned drags or independently counted double-clicks. All motion and button levels are learned, pre-veto and applied errors counted. A fresh full panel means 500 trials each single/double/drag/interruption plus 1,000 negatives. Same layouts across variants. Gate requires 98/95/95/95%, zero early, stuck or forbidden attempts, all negatives. Never use sealed cases yet.
5. First learnable contact placement `v2b1c` disrupted steering. `v2br1b` restored the approach but pressed early. `rehearse.py` samples live fourth-layer voltages with training-only labels. `rate.py` raises Adam LR to .003. `readiness.py` weights approach, waiting, hold and edges separately. **Strongest gesture-only checkpoint so far** is `v2bw1/u001000.pt`, rectified patch, 384/384 twice then `v2jbw1/panel.json` 3,000/3,000. Still unsafe. It pressed without requests on 198/1,000 blank-corner targets and had 10/128 histories with device activity in the correction test. `v2bw0/u001000.pt`, signed, 2,997/3,000, three stuck drags. Exact GPU replay `v2evfullg/events.json` shows these are release failures despite correct optical center and ≤.737 px residual. CPU and GPU timing can differ. `v2bw2/u002000.pt`, signed continuation, passed both short panels at 1,750/2,000 then made 18 forbidden attempts and one stuck on the fresh full panel. Preserve all of these negatives. Gesture-only success does not qualify for deployment.
6. The electrode rehearsal first used an inaccurate generic simulated-time header, corrected in schema 2. Each 250 updates is 8 × 128 simulated ticks per lane, not 250 × 128. No problem in the original motor pilot. Always check the state and optimizer, not just step names. The legacy and pressure fixtures do not imply general intelligence.

## Transfer safely

All three 2,000-update pilots and the 200-update smoke are complete. No repeats needed except as controls. Current follow-ups are in [RESULTS.md](RESULTS.md) and [LEDGER.md](LEDGER.md). For a genuine interruption while training a pressure table, keep the failed folder and choose another output name. For example, from a completed 16-attempt checkpoint, use `& $py -I -B -u batch_pressure.py --checkpoint v2batch1/u000016.pt --name claude_batch_resume --until 32`. Use the correct script for the stage. Do not resume from a calibration using an earlier trainer. Confirm a matching digest and source.

The latest phase still uses simulated glyphs and gestures. The 16 × 32 recent voltages are occupied by the temporary optical associations in the integrated model. The 24 × 90 slow rows in recent variants use the first 1,024 for colour association and in V2DRAFT two more for displacement. Do not restore these as real physical inputs. The owner wants exact figures and plain language including what failed. Do not imply a private handoff was sent externally.
