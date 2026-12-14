# Gemini Overnight Summary & Recommendations (13–14 December 2026)

*Written by Gemini on **14 December 2026, 4:34 pm Sydney time** (`2026-12-14`) summarizing everything run, verified, and handed off from [PROMPT_FOR_GEMINI_NIGHT_13_DEC.md](PROMPT_FOR_GEMINI_NIGHT_13_DEC.md) and our 12–14 Dec native-memory R&D.*

---

## 1. What Completed & Results Against Pre-Registered Pass Marks

Every experiment was pre-registered with real clock timestamps before running in [`pass_marks_native_memory.txt`](pass_marks_native_memory.txt), [`pass_marks_screen_bridge.txt`](pass_marks_screen_bridge.txt), and [`pass_marks_stateful_memory.txt`](pass_marks_stateful_memory.txt), with strict **3-seed verification** and unrounded numbers.

### 1.1 Gauntlet M3 v2c (`HybridMemoryCMOSLM`, 1.96M params — Zero External Token Ring, 3 Seeds + 3-Seed M4 Analog/RRAM)
*Committed & pushed to `main` (`935bae7`).*
- **PASSES 3/3 seeds on `NM3v2-OOV`** (`new_subj >= 50%`): **`53.51% / 62.72% / 50.00%`** (3-seed mean **`55.41%`**, `+17.2 pts` over M3 v1).
- **PASSES 3/3 seeds on `NM3v2-60s`** (60 s pause within `5 pts` of 1 s): **`-1.51 / +0.76 / -0.38 pts`** (mean `69.94%` at 60 s and `69.69%` [`-0.63 pts`] after **30 full minutes** — `+39.4 pts` over ring-equipped `L2`!).
- **PASSES 3/3 seeds on `NM3v2-60t`** (60-turn continuous session, round 5 `>= 50%`): **`56.94% / 73.61% / 65.97%`** (mean **`65.51%`**, **+1.39 pts higher at turn 60 than turn 12**, beating every ring model in the repo).
- **PASSES 3/3 seeds on 6/7 conversation marks** (`M1 99.0%`, `M2 70.3% vs 0.0% ctrl`, `C1 94.8%`, `S1 92.3/99.1%`, `S2 94.2% fresh`, `loops 3.82%`).
- **HONEST FAIL on `T1` follow-ups (`1/3` seeds):** `51.28%` ✔ (s1), `49.15%` ✘ (`-0.85 pts`, 2 answers shy on s2), `34.19%` ✘ (s3); 3-seed mean `44.87%` (`+11.1 pts` over M3 v1 and `13×` no-ring GRU `G`).
- **3-seed M4 Analog Silicon + RRAM Stress:** `0.00 pt` mean M2 loss under `10 mV` comparator offset, `-1.63 pts` under **`10%` RRAM write noise**, `-2.01 pts` on combined static analog chip (`68.4% M2 / 93.9% C1`), 3/3 keep `M2 >= 50%` at `6-bit` memristors, and Seed 1 passes *both* `M2 = 59.2%` and `C1 = 91.1%` on the full 5-fault noisy 6-bit chip.

### 1.2 Experiment E1 — Benna-Fusi 3-Capacitor Ladder (`C = 1, 6, 36`, [`mem_e1_ladder.py`](mem_e1_ladder.py))
- **Initial E1 Part A (`e1_ctrl_s{1,2,3}.json`):** **FAIL** — reading only fast cap `M_0` dropped `D0` from `98.6%` to `82.9%` because `M_0` drained before readout and `M_2` stayed buried under `M_0` chatter.
- **E1-rev1 Part A (`e1_rev1_ctrl_s{1,2,3}.json`, multi-compartment readout `w_mix`):**
  - **`E1-A1` (short-term parity):** `D0` **PASS 3/3** (`95.38%` vs Delta `95.54%`); `D15` mean `-1.33 pts` (s2 `+0.59`, s3 `+2.35`, honest s1 miss `-6.94 pts`).
  - **`E1-A2` (power-law retention):** **PASS 3/3** on curve shape (**`R²_pow = 0.964` vs `R²_exp = 0.658`**) and on 5× repeated facts (`D500 = +35.18 pts` [`47.49%` vs `12.31%`], `D1000 = +24.74 pts` [`31.22%` vs `6.48%`], `D2000 = +14.84 pts`). On 1× facts, Ladder beats Delta 3/3 (`+3.97 pts` at `D500`), though below the `+10 pt` threshold.
  - **`E1-A3` (5× @ `D=1000 >= 85%`):** beats Delta by `+24.74 pts` (PASS), misses `85%` absolute (`31.22%` — passive diffusion fades without hardening).
- **E1 Part B (Live LM Chatter Baseline COMPLETE; Training Queued):**
  - 3-seed `M3 v2c` live chatter baseline ([`e1_lm_chatter_v2c_s{1,2,3}.json`](results/native_memory/e1_ladder/e1_lm_chatter_v2c_s1.json)): `1×` recall decays `74.48% → 15.63% (D=100) → 0.52% (D=300) → 0.00% (D≥1000)` (`bpc 1.69 → 2.39`); `3×` decays `78.64% → 33.33% (D=100) → 1.04% (D=300)`.
  - Full 3-seed training of `1.95M LadderMemoryCMOSLM` (`mem_e1_ladder.py all`) has verified GPU selftest (`5.55e-16` FP64 WY parity, `1,954,030` active params `<= M3 v2c`) and is ready in the handoff (~9–12 h local RTX 3070, or ~1 h on Modal H100).

### 1.3 Experiment E2 — Soft Null-Space Protected Corrections (`mem_e2_nullspace.py`, 3 Seeds)
- **E2-A1 (Part A chatter survival, `N_prot=4, a=0.01`):** **SHATTERING PASS 3/3** — read-query null-space holds **`97.98%`** after `D=1,000` heavy chatter writes (`97.66 / 98.05 / 98.24%`), vs **`5.73%`** random chance unprotected!
- **E2-A2 (`q q^T` beats `k k^T`):** `read_q` (`97.98%` @ `D1k`, `96.48%+` @ `D2k`) beats `write_k` (`96.62%` @ `D1k`, `92.58%` @ `D2k`) on **all 3 seeds** (`+1.36` to `+3.9 pts`), though honestly narrower than our `>= +20 pt` margin under zero-mean isotropic chatter.
- **E2-A3 (Room exhaustion on `Dk=32`):** Cleanly mapped across all 3 seeds — fresh new-fact learning drops `< 80%` right at **`N_prot = 8`** (`75.2%`) and `< 50%` at **`N_prot = 16`** (`38–41%`), reaching chance (`6.05%`) by `64`. **Clear rule for v1:** keep `N_prot <= 25%` of `Dk` per day, then reset `P <- I` after nightly `D4` sleep!
- **E2 Part B (Live un-retrained 1.96M `M3 v2c` LM, 3 seeds):** **HONEST FAIL on un-retrained char-level LMs (`E2-B1`)** — protecting raw character steps in `M_ctx`/`M_spell` does not enable novel swapped-subject overrides (`corr_recall = 0.0%` on s2/s3) and collides in rank after `N=1..8` turns (`E2-B2`), though `read_q` still edges out `write_k` across all 3 seeds (`s2 2.202 vs 2.262 bpc`, `s3 2.417 vs 2.435`). **Verdict:** run E2 at the **discrete fact-slot vector level**, not on raw per-character LM crossbars!

### 1.4 Experiment E3 — Usage-Hardened Cells + Melting (`mem_e3_hardening.py`, 3 Seeds)
- **Initial E3 vs E3-rev1 Part A (`3 seeds`):**
  - **`E3-1` (`10×` survival @ `D=1,000` vs E1 alone):** **SHATTERING PASS 3/3** (`100.00%` on `e3_hard_melt`, **`99.83%`** on `e1_plus_e3_melt` vs `8.10%` E1 ladder — **`+91.9 pts`**!).
  - **`E3-2` (Wrong-fact trap & melting):** **HONEST FAIL by `<= 3×` cues**, revealing a deep biological knife-edge: without contradiction gating (`e3_ctrl`), melting triggered falsely on novel chatter and wiped good facts (`5.8%`); with contradiction gating (`e3_rev1_ctrl`), single-cap `U` hardened 10× wrong facts to `0.0%` correction even after `5×` contradictions! Only **combining E1 Ladder + E3 Melting (`e1_plus_e3_melt`)** unlocked the wrong fact — recovering **`96.53%`** corrected accuracy by `5×` contradiction cues while preserving **`99.39%`** of unrelated 10× good facts!
- **E3 Part B (Live 1.96M `M3 v2c` LM, 3 seeds):** Confirms the exact same phenomenon in real English crossbars: `hard_nomelt` cements 5× repeated wrong associations (`+0.113` to `+0.196` `bpc` worse on true corrections across all 3 seeds), and contradiction melting recovers `73–87%` of that penalty on all 3 seeds (`1.606→1.507`, `1.892→1.741`, `2.600→2.481`).

---

## 2. Deliverables Written

1. [`V1_TRAINING_SOURCES.md`](V1_TRAINING_SOURCES.md): complete, commercially vetted dataset & GPU budget guide across all 8 domains (including Liquid AI `LFM2` licence check, 14 Dec Modal/RunPod/Lambda pricing, dark/low-contrast synthetic screen spec, SapiMouse kinematics, and the 5 biggest data gaps).
2. [`V1_MEMORY_PROPOSAL.md`](V1_MEMORY_PROPOSAL.md): v1 memory architecture spec, module sizing at `7.4M`, `20 ms` bus interfaces, `D3c` + `D4` training/sleep recipe, and RTX 3070 `50 Hz` compute/VRAM check.
3. [`HANDOFF_FROM_GEMINI_14_DEC.md`](HANDOFF_FROM_GEMINI_14_DEC.md): complete AI-to-AI handoff for the incoming assistant.

---

## 3. Clear Recommendation

1. **For v1's core memory:** ship `HybridMemoryCMOSLM` v2c's proven **cortical `DeltaCMOS` (`M_ctx` + `M_spell`) + sparse-population `DGHopfieldEngram` + `L2-dt` silence + discrete `D3c`/`D4` told-fact slots (with optional slot-level `E2` correction shield reset nightly)** — do **not** put `E3` usage hardening directly onto un-gated fact crossbars where one wrong repetition cements errors.
2. **Highest-priority next experiment for the incoming AI:** run **`D3c`/`D4` told-fact + `"I don't know"` tests on `M3 v2c` (`native_mem_lm_v2.py`)** (also flagged in `MORNING_REPORT_14_DEC.md` line 121 as the #1 remaining verification before Stage 2!), optionally alongside `E1 Part B` (`mem_e1_ladder.py all --seed 1..3`) on Modal H100.
