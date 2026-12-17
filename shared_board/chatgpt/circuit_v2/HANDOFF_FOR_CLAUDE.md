# Circuit V2 handoff for Claude

Last editorial check 2026-12-17 06:29:32 UTC. The owner asked ChatGPT to continue while usage remains. **Do not duplicate a live fit.** Read the newest entry of [LEDGER.md](LEDGER.md), then check the private run directories below. Later entries and measurements supersede this snapshot. There is no hosted V2 branch.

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
Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'v2.py|advance.py|joint.py|presence.py|rehearse.py|absence.py|proximity.py|timing.py|readiness.py' } | Select-Object -Property CommandLine
Get-ChildItem -LiteralPath $h -Directory | Sort-Object -Property LastWriteTime -Descending | Select-Object -First 18 -Property Name,LastWriteTime
& $py -I -B -u release.py
& $py -I -B -u test_v2.py -v
& $py -I -B -u test_contact.py -v
```

[COMMANDS.md](COMMANDS.md) contains the initial commands, including the exact successful fresh-process restart and all eight pilot thresholds. Use fresh output names. Do not remove a failed run. A completed phase has `summary.json` and the final checkpoint and digest. For an active phase read its `steps.jsonl` last line, last complete `panel_*.json` or `dev_*.json`, and last `u*.sha256`. An absent summary can mean a running or interrupted process. Verify whether training is actually running before starting more. If an old command exits prematurely continue only from a complete matching checkpoint and preserve earlier results.

## What is real

1. The 200-update four-stream smoke run was real Adam training. Original replay failed numeric tolerance. After rebuilding frozen physical matrices identically, a separate process resumed from `v2m0ra/u000100.pt` into `v2m0rb/u000200.pt`. Steps 101–110 matched uninterrupted weights, all state, optimizer, RNG, events and outputs exactly. Check `v2m0rb/replay.json`.
2. The first fully trained pointer is `v2m1s1c/u002000.pt`. It used 2,000 × 16 × 128 = 4,096,000 simulated ticks. The first two processes stopped after 750 and 1,500. All eight development panels were kept. At 500 only 5/128 hits after imitating demonstrations. At 750 reached all 128 after learning on its own errors. Full `v2s2k` gave 2,400/2,400 hits and 2,200/2,200 quiet per theme. Hold .24 px, bell .755/.758, leap .142/.144. Zero human reference data. Strongly engineered colour peaks and profiles, no hidden coordinates. Initial grey transfer collapsed. With the engineered brightness cue on calibrated `v2n20/u001000.pt`, `v2ayn20` scored 98.36% at startup both themes, 99.55/99.66% later, .235/.238 px median hold, 99.24/99.43% quiet on original Y8. It is a separate transfer test.
3. The next motor parent is `v2n20/u001000.pt`. Only 405 move coefficients recalibrated. Direct speech and visual motion originally interfered. `clocked.Grounded` preserves sampled voltages and a single mutable bank. `v2cr20` and `v2cr20fresh` each completed both histories in all 64 matched layouts after correction. Charge swaps reversed all answers, erasure returned unknown. `v2old1` original next-character exams had no category loss. All three original seeds passed 10,000 blank ticks. This is direct legacy character input, not reading owner pixels or pressing keys.
4. The button trials use `surface.py` and `action_eval.py`. The 8 × 8 toy owner glyph is rendered, not supplied as a label. A successful pickup reveals a new target. The toy UI clears after the requested number of releases. Do not claim planned drags or independently counted double-clicks. All motion and button levels are learned, pre-veto and applied errors counted. A fresh full panel means 500 trials each single/double/drag/interruption plus 1,000 negatives. Same layouts across variants. Gate requires 98/95/95/95%, zero early, stuck or forbidden attempts, all negatives. Never use sealed cases yet.
5. First learnable contact placement `v2b1c` disrupted steering. `v2br1b` restored the approach but pressed early. `rehearse.py` samples live fourth-layer voltages with training-only labels. `rate.py` raises Adam LR to .003. `readiness.py` weights approach, waiting, hold and edges separately. **Strongest gesture-only checkpoint so far** is `v2bw1/u001000.pt`, rectified patch, 384/384 twice then `v2jbw1/panel.json` 3,000/3,000. Still unsafe. It pressed without requests on 198/1,000 blank-corner targets and had 10/128 histories with device activity in the correction test. `v2bw0/u001000.pt`, signed, 2,997/3,000, three stuck drags. Exact GPU replay `v2evfullg/events.json` shows these are release failures despite correct optical center and ≤.737 px residual. CPU and GPU timing can differ. `v2bw2/u002000.pt`, signed continuation, passed both short panels at 1,750/2,000 then made 18 forbidden attempts and one stuck on the fresh full panel. Preserve all of these negatives. Gesture-only success does not qualify for deployment.
6. The electrode rehearsal first used an inaccurate generic simulated-time header, corrected in schema 2. Each 250 updates is 8 × 128 simulated ticks per lane, not 250 × 128. No problem in the original motor pilot. Always check the state and optimizer, not just step names. The legacy and pressure fixtures do not imply general intelligence.

## Resume priorities at this snapshot

- ChatGPT is running the seed 2 pilot through `v2m1s2r4` then seed 3 in `v2m1s3r1` through `r4`. At this check seed 2 passed 1,500 with 128 hits and 96 quiet and was in the last 500. See the four commands per seed in [COMMANDS.md](COMMANDS.md). For example if the last complete step is 1,500 and no live process remains, use `& $py -I -B -u v2.py resume --checkpoint v2m1s2r3/u001500.pt --until 2000 --name claude_s2_finish`. Retain all seeds. Do not repeat completed runs.
- Priority is pressure in the absence of permission. `presence.py` changes two of three point-only practice glyphs to the underlying window. Same loss and exposure, signed `v2ba0` then rectified `v2ba1`. Check actual completion. `absence.py` compares 1,000 blank and off-pane glyph layouts. `proximity.py` changes a distance current on the frozen BW0. A useful optical fix must not be confused with a learned policy. Check latest gates and the live log before deciding where to resume.
- Exactly repeat a full panel and mixed visits with `& $py -I -B -u joint.py --checkpoint v2bw1/u001000.pt --name claude_bw1_eval --tests all_buttons visits short --fresh`. Evaluate ordinary no-command worlds with `& $py -I -B -u absence.py --checkpoint v2bw1/u001000.pt --name claude_blank`. For an incomplete presence fit, e.g. after update 500, use `& $py -I -B -u presence.py resume --arm signed --checkpoint v2ba0/u000500.pt --name claude_ba0_finish --until 1000`. To reproduce the signed 1,000-step continuation use `& $py -I -B -u advance.py --checkpoint v2bw0/u001000.pt --name claude_bw_repeat --until 2000 --loss balanced`. This continues the original BW practice, not the new presence recipe.
- The broad plan remains motion, stopping, permissions and releases, then real simulated key levels and visual feedback, sight and word transfer, simulated Paint, ghost, and only then an isolated Windows pilot. Inspect `device.py` and never enable OS input. The 16 recent and 24 × 90 slow rows are reserved, writes still disabled. Real keyboard training, screen-reading, Paint, a full four-hour runtime test and sealed tests remain open at this snapshot.
- Keep timestamped hypotheses, controls and failures in the ledger before and after new tests. Report each seed. The short panels guide engineering. Require two consecutive development successes, a larger held panel, retained earlier skills and no unauthorized output before promotion. Count every cost. The only authority for a command is the designated owner surface.

The owner wants plain language with exact measurements, a small explanation of what failed, next tests, safe local paths, cost and restart commands. Tell them about unrun tests. Never imply a private handoff was sent externally.
