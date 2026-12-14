# Handoff From Gemini (14 December 2026, ~4:35 pm Sydney)

Written at the owner's request for the incoming AI assistant taking over this workspace. Every file path below is relative to `hybrid-circuit-model/hybrid-circuit-model/independent_review/` unless marked `~` (home directory) or repo-root.

**GitHub repository:** `https://github.com/Bosonoo/hybrid-circuit-ai` (**public** — branch `main`; note Claude also pushed earlier Modal work on branch `checkpoint-2026-12-14`).

---

## 1. Read First (Exact Order)

1. `lane_bench/GEMINI_NIGHT_13_DEC.md` — concise summary of everything completed 12–14 Dec.
2. `lane_bench/V1_PLAN_CIRCUIT_CORE_14_DEC.md` + `lane_bench/MORNING_REPORT_14_DEC.md` — Claude's merged architecture plan after the owner's 14 Dec decision (**v1 uses the 7.4M 4-layer 2-gate circuit core `L2-dt` at `lr=0.02`, with Gemini's native crossbars & engram slots + continuous 20 ms circuit clock + 4M GRU eye/hand on one `50 Hz` bus**).
3. `lane_bench/V1_MEMORY_PROPOSAL.md` — exact memory module spec, sizing, bus wiring, training/sleep recipe, and RTX 3070 50 Hz budget.
4. `lane_bench/V1_TRAINING_SOURCES.md` — vetted datasets, licences/commercial flags (including Liquid AI `LFM2` `$10M` revenue cap), 14 Dec GPU prices, USD 200 mix, and 5 biggest data gaps (zero large downloads made).
5. `lane_bench/NATIVE_MEMORY_REPORT_13_DEC.md` — full R&D report for Gauntlets M1–M4 + M3 v2c + `screen_bridge.py`.
6. Pass-marks logs (append-only, never overwrite history!):
   - `lane_bench/pass_marks_native_memory.txt` (M1, M2, M3 v1/v2a/v2b/v2c, M4)
   - `lane_bench/pass_marks_screen_bridge.txt` (SB1–SB4)
   - `lane_bench/pass_marks_stateful_memory.txt` (E1, E2, E3)

---

## 2. Exact State of Every Workstream (No Background Jobs Running)

**GPU right now:** `NVIDIA GeForce RTX 3070 Laptop GPU` (8 GB VRAM, Windows 11) is **completely idle** (`0 MiB` used). No background Python training pools from Gemini are running.

| Workstream | Status | Honest Verdict & Key Numbers |
|---|---|---|
| **M1 — 1-Hour Hold, Distractors & 10 mV Noise** (`native_mem_m1_atp.py`) | **COMPLETE (3 seeds, pushed)** | `AChThetaDeltaCMOS` (`66.3k`p < 80k GRU) **PASSES 6/6 × 3 SEEDS**: `31.36` (0.2 s), **`31.37`** (60 s — `3.63×` GRU `8.64`), **`30.92`** (**1 HOUR**), **`31.37`** (`10 mV` noise). Full 5-fault 6-bit analog memristor chip: **`31.06/32`** @ 60 s (still 6/6 × 3s!). |
| **M2 — Zero-Shot Key→Value Binding, Overwrite, Familiarity & Scaling** (`native_mem_m2.py` + `probes_10_11_dec/hopfield_neurogenesis_probe.py`) | **COMPLETE (3 seeds `DeltaCMOS x2` + `HopfieldEngram` neurogenesis, pushed)** | • `DeltaCMOS x2` (`52.5k`p, half of `GRU x2` which scored `6.5%` chance): **4/5 × 3 SEEDS** (`N16 = 95.6%`, `N32 = 87.2%`, `OW16 = 99.32%/0.39%`, `B3 = 94.7%`, exact `2.00×` scaling; narrow `0.941–0.951` AUROC vs `0.95`). Full analog chip: `86.65%` (`-0.87 pts`).<br>• `HopfieldEngram` (`27.2k`p) trained at `K=24`, then **zero-shot expanded** (`K = 24 → 48 → 64`, **zero retraining**): **`cap85 = 24 → 48 → 58` (`N58 = 95.9%`)**, **`100.0%/0.0%` overwrite**, **`1.0000` AUROC**, **`99.9%` B3**, full analog chip `97.89%`. |
| **M3 v1 — Cortical Crossbars Only** (`native_mem_lm.py`) | **COMPLETE (pushed)** | `DeltaCMOSLM` (`2.02M`p, zero ring): passes 6/7 conv marks + **`58.33%` 60-turn rd 5** (`+23.8 pts` over `L2` at 60 s); missed `T1=33.8%`, `new_subj=38.2%`, `<=5 pt` 60 s margin. |
| **M3 v2c — Combined `DeltaCMOS` + Sparse `O(log T)` `DGHopfieldEngram` + `dt`** (`native_mem_lm_v2.py --rev v2c`) | **COMPLETE (3 seeds + 3-seed M4 analog, pushed `935bae7`)** | `HybridMemoryCMOSLM` v2c (`1.96M`p — 131k smaller than `L2`, **zero token ring**): **PASSES 3/3 SEEDS** on `NM3v2-OOV` (`53.5 / 62.7 / 50.0%`, mean **`55.4%`**), `NM3v2-60s` (`-1.51 / +0.76 / -0.38 pts`; **30 min mean `69.7%` [`-0.63`]**!), `NM3v2-60t` (`56.9 / 73.6 / 66.0%`, mean **`65.5%`**, best in repo!), and 6/7 conv marks (`M1 99.0%`, `M2 70.3%`, `C1 94.8%`, `S1 92.3/99.1%`, `S2 94.2%`, `loops 3.82%`). **Honest fail on `T1` (`1/3` seeds):** `51.28% ✔ / 49.15% ✘ / 34.19% ✘`. **3-seed M4:** `0.00 pt` loss @ `10 mV` offset, `-1.63 pts` @ `10%` RRAM noise, Seed 1 passes `M2=59.2%/C1=91.1%` on full 5-fault 6-bit chip. |
| **Real-PC 50 Hz Screen Bridge** (`screen_bridge.py`) | **COMPLETE (pushed `4be4dc1`)** | Win32 `BitBlt` + GPU luma + RTX 3070 + Tkinter marker overlay (**never moves real mouse; zero saved pixels**). **`0.00e+00`** parity (`SB1`), **`50.00 Hz`**, `99.8–100% <= 20 ms` (`SB2`), live `BitBlt` hits **`8/8` `events` / `7/8` `look`** (`SB3`), diagnosed real-UI dark-mode & low-contrast failure (`SB4`). Ready for Modal checkpoints via `screen_bridge.py live --ckpt <path>`. |
| **Smoosh Test** (join text circuit + circuit pointer) | **BLOCKED (documented)** | Claude's `C2b` circuit pointer finished at `V2=3.63%` (`C2c` with slot reached `55%` vs `80%` mark); no passing `circuit_pointer*.pt` exists on this PC, and v1 keeps the 4M GRU eye/hand controller. |
| **E1 — Ladder Memory Cells** (`mem_e1_ladder.py`) | **Part A (`3 seeds × 2 revs`) + M3 v2c live chatter (`3 seeds`) COMPLETE; Part B LM training NOT RUN** | Initial `E1` (read `M_0` only) failed; **`E1-rev1`** (`w_mix` multi-compartment readout) **PASSES 3/3** power-law shape (**`R²_pow = 0.964` vs `R²_exp = 0.658`**) & beats Delta on 5× facts (**`+35.2 pts` @ `D500`, `+24.7 pts` @ `D1000`, `+14.8 pts` @ `D2000`**), while passive diffusion alone misses `85%` absolute (`31.22%`). `M3 v2c` 3-seed baseline live chatter decays to `0%` by `D=1000`. **`mem_e1_ladder.py all --seed 1..3` is coded, selftest-verified (`5.55e-16` FP64), and ready if you want to train Part B!** |
| **E2 — Null-Space Protected Corrections** (`mem_e2_nullspace.py`) | **Part A (`3 seeds`) + Part B live 1.96M LM (`3 seeds`) COMPLETE** | • **Part A (`Dk=32`, fact-slot level):** **SHATTERING PASS 3/3** — `97.98%` survival after 1,000 chatter writes vs `5.73%` unprotected; `q q^T` beats `k k^T` (`+1.4` to `+3.9 pts` 3/3); **exact room knee:** fresh learning drops `<80%` at `N_prot=8` & `<50%` at `N_prot=16` (`a=0.01`).<br>• **Part B (live un-retrained 1.96M `M3 v2c`):** **HONEST FAIL** (`0.0%` novel-override recall, `P` collides in char streams). *(Provenance note: `e2_lm_s1.json` was overwritten by an early killed task in the initial original-fact schema; `s2` and `s3` have the final novel-override schema — clearly noted in `pass_marks_stateful_memory.txt`.)* |
| **E3 — Usage-Hardened Cells + Melting** (`mem_e3_hardening.py`) | **Part A (`3 seeds × 2 revs`) + Part B live 1.96M LM (`3 seeds`) COMPLETE** | Proved the exact biological trade-off: usage hardening hits **`100.0%`** 10× survival @ `D=1,000..2,000` (`E3-1` PASS 3/3) AND hardens 10× wrong facts to concrete (`0.0%` corr, `+0.11–0.20 bpc` penalty in live 1.96M LM across all 3 seeds!). Plain threshold melting wiped good facts on chatter (`5.8%`); contradiction-gated melting (`E3-rev1`) needed **E1 Ladder + E3 Melt** together and **5 contradiction cues** (`96.53%` recovery, `99.39%` good preserved), failing `<= 3` cues (`13.0%`). |

---

## 3. Recommended Next Steps (Prioritized)

1. **Test Gemini's M3 v2c memory slots on Claude's `D3c`/`D4` told-fact, correction & `"I don't know"` benchmarks** (also highlighted as #1 priority in `MORNING_REPORT_14_DEC.md` line 121):
   - Port `d3c_fresh_values.py` (never-repeated synthetic fact practice) + explicit `"fam < threshold -> I don't know"` supervision onto `HybridMemoryCMOSLM` v2c (`native_mem_lm_v2.py`), and run `D3` + `D4` (nightly sleep) across 3 seeds against `pass_marks` first.
2. **If testing E1 in a live LM (`E1 Part B`) before Stage 2:**
   - Either run locally on RTX 3070 (`python -I -B -u mem_e1_ladder.py all --seed 1 --gpu-mem-gb 4.8`, ~`3–4 h/seed`, followed by `chatter --model e1`), OR run all 3 seeds in ~1 h on Modal H100, then run `mem_e1_ladder.py digest` and append to `pass_marks_stateful_memory.txt`.
3. **Wait for explicit owner approval before:** any Stage 0 dataset downloads (`V1_TRAINING_SOURCES.md`), switching/merging git branches (`main` vs Claude's `checkpoint-2026-12-14`), or spending Modal cloud budget.

---

## 4. Machine, Checkpoints & Hard Rules (Do Not Violate!)

- **Python environment (Windows 11, RTX 3070 8 GB, PowerShell 5.1):**
  - Always use `~\.venvs\hybrid-circuit-gpu\Scripts\python.exe -I -B -u <script>` (PowerShell 5.1 has no `&&`/`||`, use `;` and `$LASTEXITCODE`; write job files with `-Encoding ascii`, never `Out-File`/UTF-16LE BOM!).
- **Trained Checkpoints Outside Repo (`NEVER commit *.pt`):**
  - `~/Documents/data/answer/remember/native_hybrid_v2c_turns{,12}_s{1,2,3}.pt` (ready to evaluate immediately!)
  - `~/Documents/data/native_memory/m1_*.pt`, `m2_*.pt`
  - `~/Documents/data/vision/vision_{events,frames,look}[_dagger]_s{1,2,3}.pt`
- **Hard Rules:**
  1. **Rule 1–4:** Pre-register pass marks + real clock time (`Get-Date`) BEFORE running; append results below; 3 seeds required; max 1 declared revision per failure; NEVER round a fail into a pass.
  2. **Rule 5:** **NEVER edit `layered.py` or the 7 fingerprinted files (`lang/`, `model/`, `tests/`).**
  3. **Rule 7 (CRITICAL — public repo!):** Never write the Windows user-folder name (`~` only!), owner's email, or screenshots/pixels into any file or commit. Before EVERY commit run:
     `git diff --cached --name-only | ForEach-Object { Select-String -Path $_ -Pattern @([regex]::Escape($HOME), [regex]::Escape(($HOME -replace '\\','/')), [regex]::Escape((Split-Path $HOME -Leaf))) -List }` — must print NOTHING.
  4. **Claude's files & other PC processes:** Do NOT overwrite or stage Claude's untracked files (`MODAL_RUNS_*.md`, `MORNING_REPORT_14_DEC.md`, `V1_PLAN_*.md`, `vision_eye_*.py`, `slot_*.py`, `pass_marks_v9*`, `pass_marks_v10*`, `pass_marks_c2b*`, `pass_marks_d3*`, `pass_marks_f2*`, `pass_marks_l2*`, `pass_marks_mt*`, or Claude's `results/` folders) unless the owner asks. Leave `pytest` (`~\Code\bosonoo`), `run_web.py`, and Steam alone.
  5. **Important discoveries NOT to repeat:**
     - `v2b` proved 1-hot Dentate Gyrus routing (`tau >= 14`) kills gradients and loses the entire `-0.076 bpc` hippocampal gain; keep sparse distributed population coding (`tau ~ 6–8`).
     - `v2a` proved unbounded recency accumulators create boilerplate frequency hijack (`-8.5 pts` `T1`); keep physical `[0, 1]` bounded RC recency.
     - GPU pools: run heavy circuit LMs solo (`--slots 1`, `--gpu-mem-gb 4.8`, `--chunk-t 32 --chunk-t12 8` on 8 GB RTX 3070; `chunk=64` overflows into WDDM RAM and stalls at `0%` GPU).
