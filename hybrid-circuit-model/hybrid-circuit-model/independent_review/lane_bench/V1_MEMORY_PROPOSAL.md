# Native Memory Module Proposal for Circuit Model v1

*Written by Gemini on **14 December 2026** for integration into the unified v1 engineering plan (`V1_PLAN_CIRCUIT_CORE_14_DEC.md`). Based directly on verified 3-seed results from Gauntlets M1–M4, M3 v2c (`HybridMemoryCMOSLM`), and Experiments E1, E2, and E3.*

---

## 1. Design Summary: Four Coordinated Memory Timescales (Zero External Token Ring)

By the owner's 14 December decision, **v1's language core is the 7.4M event-driven 4-layer 2-gate circuit (`L2-dt` at `lr=0.02`, `W ≈ 496–512`, `S = 2`–`4` substeps/char)** paired with a continuous 20 ms **circuit clock** (`mt_bench.py`) and a **4M GRU eye/hand core** over a shared `50 Hz` bus.

The overnight E1–E3 + M3 v2c experiments establish **what goes in v1's memory system and what stays simple or waits**:

| Timescale | Mechanism in v1 | Exact Role & Verdict From Benchmarks |
|---|---|---|
| **1. Seconds to 30+ min Silence** | **`L2-dt` Event-Driven Physics + Elapsed-Time `dt` Input** (`l2_dt.py`) | Silent 20 ms ticks take zero language-core steps; next arriving character receives `k_dt * log(k_sil + 1) / log(51)`. Freeze is bit-for-bit (`0.00e+00`): M3 v2c holds **`-0.38 pts` at 60 s** and **`-0.63 pts` at 30 min** across all 3 seeds (`+39.4 pts` over `L2`). |
| **2. Intra-Session & 60+ Turn Context** | **Cortical `DeltaCMOS` Fast-Weight Crossbars (`M_ctx` + `M_spell`)** (`native_mem_lm_v2.py`) | Continuous Householder overwrite keeps working thread clean over 60+ turns (`65.51%` round-5 3-seed mean on M3 v2c — highest in repo, zero crowding!). Wait on E1 Benna-Fusi ladders for Stage 2's backbone until `E1 Part B` confirms live LM gains (`+35.2 pts` on 5× facts at `D=500` in Part A, but passive `1×` diffusions only reached `31.2%` at `D=1000` without hardening). |
| **3. Told Facts, Corrections, OOV Words & "I Don't Know"** | **Hippocampal Sparse-Population `DGHopfieldEngram` Bank + Discrete Fact-Slot Pool** (`K_eng = 256` at runtime via zero-shot neurogenesis!) | Covers BOTH M3 v2c's sparse-population character/episodic recall (`55.4%` 3-seed OOV spelling, **3/3 PASS**) AND discrete told-fact slots (needed to hit `D3c` 86–92% accuracy + `1.0000` familiarity AUROC for `"I don't know"`!). Optionally shield high-priority owner corrections in a **dedicated small slot-level E2 null-space crossbar** (`Dk = 64`, `<= 16` daily protected facts → **`97.98%`** chatter survival vs `5.73%` unprotected in `E2 Part A`!). |
| **4. Multi-Day Permanent Memory** | **Nightly Sleep Replay (`D4` protocol) + Regression Gate** | Sleep consolidates every active told fact & owner correction into static circuit weights (`D4`: `100%` next morning), resets episodic `P <- I` and recency capacitors cleanly, and rolls back weights automatically if any conversation/memory/eye mark drops. |

---

## 2. Module Sizes & Concrete Architecture (Scaling M3 v2c From 1.96M → 7.4M Core)

All components live inside `lane_bench/v1/core_lang.py` importing `layered.py` and `native_mem_lm_v2.py` unchanged. At `W = 512` (the verified ~7.4M `L2` backbone from `v1_cost` / `F2c`):

| Sub-Module | Toy (`M3 v2c`, `W=236`, 1.96M) | **v1 Core (`W=512`, ~8.2M total)** | What It Does & Memory Footprint |
|---|---|---|---|
| **Backbone `L1`–`L4` + `Lout`** (`layered.py`) | `1,656k`p (`L1–Lout`) | **~`7,138k`p** (`S=2` or `4`) | Event-driven 2-gate CMOS layers stepped per character (1.29 ms/char CUDA-graph in `bf16` at 27M, `< 1.0 ms` at 7.4M!) |
| **Cortical `M_ctx`** (`DeltaCMOS`) | `H=4, Dk=32, Dv=32` (`163k`p) | **`H=8, Dk=32, Dv=32`** (`~340k`p, state `32 KB`!) | Projects from `v3` → `16` recall lanes in `L4`; `Dk=32` keeps WY `(I+A)^{-1}` fast & orthogonal |
| **Cortical `M_spell`** (`DeltaCMOS`) | `H=4, Dk=32, Dv=V` (`~68k`p) | **`H=6, Dk=32, Dv=V` (`73` chars)** (`~210k`p, state `56 KB`!) | Causal bigram/trigram character spelling directly into output logits |
| **Hippocampal `DGHopfieldEngram`** (`O(log T)` `parallel_scan`) | `K_eng=96, De=32, Dv=16` (`~68k`p) | **`De=48, Dv=24` (`~220k`p)**; **train at `K_eng=128`, deploy `K_eng=256–512` zero-shot!** | Sparse population coding (`tau ∈ [3, 20]`, ~5–10% co-active — never 1-hot grandmother cells per `v2b`!) + physical bounded `[0, 1]` RC recency capacitor `E_rec` (cures boilerplate hijack per `v2a/v2c`) + `16` recall lanes in `L4` + Boltzmann character logits + **native familiarity output (`AUROC = 1.000`)** driving `"I don't know"` |
| **Optional Daily Correction Shield (`E2` on Discrete Fact Slots)** | *tested in `E2 Part A`* (`97.98%` @ `D=1000`) | **1 dedicated fact-slot crossbar** (`H=4, Dk=48, Dv=48`, state `36 KB` + `P` matrix `36 KB`) | Protected *strictly* on **explicit `[OWNER]` fact/correction utterances** (read query `q` at end-of-fact), capping daily protections at **`<= 25%` of `Dk` (`<= 12`–`16` corrections/day)** per `E2-A3`'s room cliff, then **reset `P <- I` every night after sleep replay (`D4`)**! |
| **Circuit Clock + Bus Interface** | — | Small separate ~`100k`–`300k`p 20 ms clock (`mt_bench.py`) | Steps every 20 ms; emits `[wake, practice_signal, beat_sin/cos]` and wakes `L2-dt` with exact elapsed `dt` |

> **Why NOT E2 null-space directly on character crossbars (`M_ctx`/`M_spell`) AND why NOT raw E3 usage hardening in v1:**
> - **`E2 Part B` (14 Dec)** tested `P = a (a I + C)^{-1}` directly on trained character-level `M_ctx`/`M_spell` across 3 seeds and proved it does **not** rescue novel overrides in un-retrained character streams (`corr_recall_pct = 0.0%`) because per-character queries collide rapidly across `Dk=32` (`rem_rank` drops after `N=1..4` turns). In contrast, **`E2 Part A`** proved `97.98%` survival across 1,000 chatter writes (`5.73%` baseline) when applied to **1-vector-per-fact** memory slots with `<= 25%` subspace usage. Keep E2 strictly at the **fact-slot level**, not character-by-character!
> - **`E3` & `E3-rev1` (14 Dec)** proved a harsh real trade-off on crossbars: usage hardening hits `100.0%` retention over 2,000 chatter writes, *and* cements 10× repeated wrong facts at **`0.0%` correction** (verified both in controlled `Dk=32` crossbars and `+0.11` to `+0.20 bpc` live LM penalties across all 3 seeds!). Even contradiction-gated melting required `>= 5` contradiction cues alongside a Benna-Fusi ladder (`e1_plus_e3_melt` `96.53%`) to unlock, whereas v1 requires **1-shot owner corrections**. Explicit owner-verified fact slots + E2 correction shield + nightly `D4` overwrite beats implicit E3 hardening for v1!

---

## 3. Connections Between Cores (Shared 20 ms Runtime Loop)

1. **Text → Memory → Language Core (`core_lang.py`):**
   - Triggers **only** on real keystrokes, generated output characters, or clock wake events (`pend += 1` in silent 20 ms ticks).
   - Reads `[char_one_hot (73), elapsed_dt_log (1), bus_report_lanes (8), trust_flag (1)]` (always enforcing `[UNTRUSTED]` inputs cannot trigger `[OWNER]` fact-slot writes or nightly sleep replay!).
   - **`DGHopfieldEngram` familiarity signal** routes both to a `"fam"` logit head (Stage 2 explicitly trains: if `fam < threshold` when asked about a personal/told fact, respond `"I don't know — you haven't told me that yet."`) and to `L4` via the 32 `lane` inputs (`16` cortical `M_ctx` + `16` hippocampal `DGHopfieldEngram`).
2. **Language Core ↔ Bus ↔ 4M Eye/Hand Core (`core_eye.py` + `screen_bridge.py`):**
   - Language core emits structured internal command tags on `bus` (e.g., `POINT`, `DRAW_TRACE`, `LOOK_AROUND`, `SLEEP_PRACTISE`), waking/gating the eye's **target-slot** (`V9f` / `C2c`) and pen-down signal (`V10d`).
   - Eye returns compact 20 ms bus status lanes (`[target_locked, cursor_moving, pen_down, dwell_done, error_flag]`), read by the language core only when an event/reply fires (`0` cost on quiet visual ticks).
   - Memory stays **separate from raw screen frames**: no pixels from `screen_bridge.py` are ever saved or stored in memory weights; visual calibration uses transient online replay in Stage 5 only when explicitly approved.

---

## 4. Training Recipe (Using D3c, M3 v2c & Stage Gates)

1. **Stage 1 — Bare Backbone Pretraining (No Memory Tax Yet):** Train 7.4M `L2` backbone (`lr=0.02`, `2.0B` chars from `V1_TRAINING_SOURCES.md`: TinyStories V1+V2, filtered SODA + Smol-SmolTalk, Simple Wiki, Cosmopedia/QA, optional 3% maths).
2. **Stage 2 — Memory + Multi-Turn + Time + Honesty Activation (~`500M`–`800M` chars, `lr=0.02` backbone / `0.005` memory):**
   - Initialize `L1`–`Lout` from Stage 1; attach **M_ctx, M_spell, DGHopfieldEngram (`K_eng=128`), and `dt` input**.
   - **Critical training fix for `T1` (`44.9%` mean in M3 v2c) & `D3` (`0%` abstention):** train on `SmolLM2-1.7B` multi-turn companion dialogues explicitly rich in 2–8 turn pronoun follow-ups **mixed 25%** with **Claude's `d3c_fresh_values.py` never-repeated fact streams** + multi-turn delayed fact queries + explicit negative unmentioned-fact `"I don't know"` questions + **20–200 ms uneven typing (`L2-dtU`)**.
   - **Pre-expansion before Stage 4:** keep `K_eng=128` through Stage 2 so engram recruitment & Boltzmann sharpness calibrate under pressure (`M2` neurogenesis lesson!), then zero-shot expand to `K_eng=256–512` before deployment!
3. **Stage 5 — Nightly Sleep (`D4`) + Growth:**
   - Every night, collect all saved fact slots (newest `[OWNER]` value winning; `[UNTRUSTED]` quarantined), synthesize 5+ varied phrasings per fact (`D4`), mix **50/50 with old conversation + eye/drawing rehearsal** (mandatory per V11: prevents `97% -> 0.4%` forgetting), run ~100–300 updates on the laptop RTX 3070, run the automated Stage 2/3/5 gate suite, and rollback if any mark slips.

---

## 5. Compute, Latency & Memory Budget (Modal Cloud + Home RTX 3070 @ 50 Hz)

Verified directly from Claude's `v1_cost_bench.py` (`H200` + `L4`) + `v1_step_bench.py` (`L4`, close proxy to laptop RTX 3070) + `screen_bridge.py` (`SB2` on the actual RTX 3070 Laptop GPU):

- **Cloud Training Cost (`Modal H100`, USD 4.29/hr):**
  - `7.6M HM` (`HybridMemoryCMOSLM`) trains at `67k chars/s` (`S=2`, peak VRAM `1.91 GB`) to `57k chars/s` (`S=4`, peak VRAM `3.28 GB`) without a fused kernel → **`USD 17.80`–`20.80` per 1B chars**.
  - Stage 1 (`2.0B` bare `L2`): **~USD 22–24**; Stage 2 (`600M` `HM` + Clock): **~USD 26–35**; fits comfortably inside the **USD 200 v1 budget** (`USD 128–174` projected total across Stages 0–5 before reserve).
  - **Highest-ROI optimization (`USD 500` phase):** writing one Triton/CUDA fused `gates + node_update + scan` kernel cuts the `75%` elementwise bottleneck in `L2/HM`, cutting training cost `2–3×`.
- **Home Inference Budget on Owner's RTX 3070 Laptop GPU (`8 GB VRAM`, `50 Hz = 20.0 ms/tick`):**
  - **VRAM:** `7.4M–8.2M HM` in `bf16` ≈ `17 MB` weights + `~256 KB` live crossbar/engram state; `4M` GRU eye/hand = `16 MB` (`bf16`/`fp32`); CUDA graph buffers `< 300 MB` → **total runtime VRAM < `0.6 GB` of `8.0 GB`!**
  - **Per-Tick Latency (`<= 20.0 ms` wall clock):**
    - Screen capture (`BitBlt` + GPU luma) + `4M` eye GRU (`SB2` measured on RTX 3070): **`9.1–12.1 ms` median, `13.6–15.5 ms` p95** (`99.8–100%` within 20 ms!).
    - `20 ms` Clock + `DGHopfieldEngram` / `HM` character step when typing/speaking (`v1_step_bench.py` L4 CUDA-graph `fp32/bf16`): **`0.92 ms`** at `2M`, **`< 1.5 ms`** at `7.4M` (even `27M HM` is only `1.73 ms`!).
    - **Combined active tick (when BOTH eye and language core step on the same 20 ms frame):** ~`11–14 ms` typical — safely inside the `20 ms` 50 Hz frame budget! During quiet idle typing pauses, language core takes **`0.00 ms`** (`pend += 1`).
