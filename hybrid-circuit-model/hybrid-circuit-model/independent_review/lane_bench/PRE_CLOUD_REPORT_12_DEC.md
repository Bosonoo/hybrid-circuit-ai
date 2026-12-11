# Pre-Cloud Audit, Experimental Results, and Model Recommendation (12 December 2026)

*Written 12 December 2026, 4:15 am, by Gemini (an AI assistant made by Google), synthesizing the complete repository audit (`exp1`–`exp13`, `lang/`, `independent_review/reports/`, and `lane_bench/`), every pre-cloud experiment executed locally on this PC (RTX 3070 Laptop / CPU) during 11–12 December, and every completed Modal result copied into this repository by Claude up to 4:13 am.*

---

## 1. Executive Verdict and One Reasoned Recommendation

### Verdict on Spending the USD 200 Rented Cloud Budget Right Now: **NOT YET (Hold)**

Do **not** spend the USD 200 rented cloud budget yet — and specifically do **not** spend it on scaling up a pure text-only model.

Fourteen hours of pre-registered experiments on this PC and Modal have settled almost every low-level architectural question about the circuit cell, speed, numerical precision, memory scaling, timing, analog hardware tolerance, and mouse controller. **Two major breakthroughs happened** (`Layered L2` broke through to **7/7 conversation marks** at 4.6× Circuit E's speed, and `H-dt` passed all 7 conversation marks across 3 seeds while holding **88–92% across 60 s silences with 0 compute steps**). However, spending USD 200 right now would still be premature because:

1. **Key Modal gates are still finishing right now:** `vision_circuit.py` seed 1 (`CP1`, testing whether *any* circuit can point from events), `L2` seeds 2–3 (confirming whether `L2`'s 7/7 pass holds across seeds), `Y8` (128×128 periphery + moving fovea), `Y6` / `Y6t` (hours-long unreset stream), and `Y2` (practised uneven typing).
2. **Three pet-essential abilities still score 0% even on the GRU:** seeing stationary targets present at power-on (`V2s = 0%` across all 6 vision runs → needs `C4`), recalling facts across 16–200 intervening turns (`0–1.6%` even with an oracle page fetcher → needs `Y3` + `D3` + `D4`), and closed-loop drawing / single-stream multi-skill integration (`F1`, `Y7`, `proposal_crossing.md`). Scaling a model up before those wiring/training gaps pass at toy size would burn cloud credits without giving the companion the abilities you want.

### One Reasoned Recommendation (Honest Pushback Included)

**Split v1 into a primary companion track and a dedicated circuit/hardware track, and let the fixed `proposal_before_v1.md` v1 gate decide:**

- **Recommended v1 companion core (to build the always-on desktop pet now):** **`H-dt` (event-driven GRU with a copy path and `log(dt)` elapsed-time input)** + **bounded paged notebook (256 live ring + top-2 fetched pages with learned/topic keys and note age)** + **event-camera periphery/fovea vision** + **minimum-jerk velocity mouse controller (`S-mj`)**.
- **Recommended circuit architecture (if you choose to keep v1 strictly circuit-first AND Modal's `L2` seeds 2–3 + `vision_circuit` `CP1` pass):** **`L2` (4-layer exact parallel-scan 2-gate CMOS conductance circuit)** trained in **TF32 or BF16**, with an **8-threshold receptor bank (`RB`) on level/count wires** — replacing dense 1-gate `Circuit E`, dense `E2`, speed-switched `ES`/`E2S`, and the spring hand (`H`).

**Why I am pushing back honestly on making v1 a pure circuit today:**
Even after our breakthrough with `L2`, the evidence across **every single head-to-head** shows that `H-dt` beats the circuit on the exact properties an always-on desktop pet needs most:
- **Irregular timing & idle cost (`timing.py`):** `H-dt` takes **0 steps during silence** and holds **`87.9–91.7%`** after 60 s pauses across all 3 seeds, plus **`46–74%`** on unpractised slow typing. Dense `Circuit E` needs 12,000 steps to hold `77.4%` at 60 s (and collapses to `3.0%` on slow typing); `Layered L2` holds `84.2%` to 20 s and `61.1%` on slow typing, then **collapses to `30.6%` at 60 s** because feedforward `cap_hi = 2 s` decays with no intra-layer latch.
- **Internal capacitor memory (`seal.py`):** No circuit arm passed Validity (`T0 >= 12 bits`) or 10–60 s hold (`arm2` best at `11.1 -> 2.9 -> 0.25` bits). Long-term (>2 s) memory must live in an external paged notebook regardless of whether the core is a circuit or a GRU.
- **Conversation & language quality (`rematch_modal`, `scaling`, `y1_hdt`):** `L2` closes the `M2` subject-naming gap almost completely (`85.3%` vs `H` `87.0%` / `H-dt` `88.6%`), which is huge, but all 2-gate circuits (`L2`, `E2`, `E2S`) still trail `H`/`H-dt` by **`~0.30 bpc`** on conversation held-out bits (`1.176` vs `0.86–0.92`), **`11–14 pts`** on pronoun follow-ups (`65–68%` vs `79%`), and **`~0.10 bpc`** on TinyStories (`1.741` vs `1.642`).
- **Analog hardware tolerance (`analog_tolerance_eval.py`):** Surprise finding — without mismatch-aware training, **`GRU H` is actually MORE resilient to 10–20% multiplicative weight mismatch (`98.0% / 91.3%` of clean; `Y5 = 96.4%`) than either `L2` (`80.4% / 41.5%`; `Y5 = 78.0%`) or `Circuit E` (`88.8% / 42.2%`; `Y5 = 88.1%`)!** Circuits do beat `GRU H` sharply at **4-bit linear weights** (`E 81.3%`, `L2 48.7%` vs `H 20.4%`) and `L2` holds `97.8%` at 6-bit log weights and `97.9%` at `20 mV` comparator offset, so silicon remains viable with mismatch-aware training — but zero-shot analog mismatch tolerance is *not* an automatic circuit win.
- **Mouse control (`vision.py`, `vision_hand.py`):** Event GRU already hits **`99.5–99.9%`** of targets in `440 ms` across 3 seeds, and `S-mj` achieves human bell-shaped reaches (`bell = 0.830`) while beating the 4-line spring hand by **4.8× to 12.6×** on smoothness under 2% output noise. No circuit has passed event-vision pointing yet (awaiting Modal's `vision_circuit` s1).

---

## 2. Full Repository Audit: Confirming Every Prior Experiment Was Considered

Before launching our pre-cloud test wave, we audited every folder across the repository (`exp/`, `lang/`, `grow/`, `hil/`, `pico/`, `app/`, `independent_review/reports/`, and `lane_bench/`).

### 2.1 Settled Prior Foundations (4–11 December)
- **Exact continuous-time stepping + mixed 2/4 substeps (`model/gpu_circuit.py`, `reports/01_verification`):** Step-invariant (`<0.001%` vs DOP853; `4 -> 8` substeps within `0.004–0.04 bpc`). Saving/reloading checkpoints with Adam moments is bit-exact.
- **Fixed resting start (`v_0`, e.g., flat `0.5 V`, `reports/02_lane_experiments`):** Eliminated bistable resting-state collapses (`60+ pt` drops reduced to `2–4 pt` wobble); lifted copy-typing (`E1`, 4,000 upd) to `93.0–95.3%` across 3 seeds (`step1/digest.txt`).
- **2-gate CMOS (`gates_per_node = 2`) + rising-only input gates (`exp6`, `lang/`):** Largest prior circuit win (`1.347 -> 1.263 bpc` at 8M params; `1.203 bpc` at 33.6M vs 2-layer GRU `1.101 bpc`).
- **Wide ports (`one lane per symbol`, `one output per key`):** `96.7–98.8%` on `e2.labelled`, `100%` on `e3.labelled64`, and `100%` across 23,451 typed keys through the frequency keyboard at `8.1 keys/s` (`pass_marks_freq_keyboard.txt`).
- **Copy path + notebook (`remember.py`, `MORNING_REPORT_11_DEC.md`):** Lifted single-question subject naming from `0–3%` to `75%` (`Circuit E`) and `86–92%` (`GRU H`), including `64–75%` on never-seen subjects. Twelve-turn practice gave `GRU H` a **7/7 pass across all 3 seeds**; continuous stream (`stream_shared`) learned self-timed talking (`300 ms` latency, `0%` jump-in, `16/16` 60 s quiet) and passed 6/7 marks, failing only long-session `S2` drift (`18%` of `76%`).
- **Settled negative controls (do not repeat):** Coupled L1 under Adam fails; Muon2D fails; soft-KL (`T=2`) fails; serial multi-organ chains lag; dedicated-to-general port pruning fails; naive continual learning wipes old skills (`1%` within 200 upd); `exp3` circuit vision failed (`0.241` vs `0.228` bright-spot baseline); `hold_points.py` switches stayed `0.43–0.83` open; `step2.py` pause circuits failed while GRU scored `100%` to 60 s; raw pixel frames through a plain layer fail every vision mark (`19.8%` hits).

### 2.2 Three Overlooked Historical Gaps Found in the Audit — and Now Resolved
1. **Overlooked BF16 penalty (`exp1_flat_4096_bf16`):** Earlier summaries omitted that dense BF16 GEMM cost **`+0.039 bpc`** (`1.322` vs FP32 `1.283`). We pre-registered and ran a clean precision test on `L2` (`layered.py` + `scaling_check.py` SC3 on Modal): **`L2` shows ZERO significant precision penalty** (`FP32 1.7410`, `TF32 1.7412 [+0.0002]`, `BF16 1.7420 [+0.0010]` — both safe for cloud!).
2. **Overlooked fixed-start modular growth (`Series B` / `B2`):** Prior surgery tests (`build_on.py`) only ran *before* the fixed-start fix (`--rest-every 0`), when rest recomputation caused collapses. Our `probes_10_11_dec/b2_fixed_check.py` confirmed that with a fixed start, adding 64 nodes (`off = -8.5`) retains `99.17%` identical symbols (`79.3% -> 76.2%` immediately) and with 1,000 updates of rehearsal lifts typing to **`92.19%`** (`+12.9 pts`, zero forgetting!) while learning pointer steering (`62.9%` on-target, `0.622` cells).
3. **Unfair 1-gate handicap on conversation circuits (`E` vs `H`):** `Circuit E` had `gpn = 1` and linear `C` (`1.91M` active params vs H's `2.02M`), whereas `exp6` proved `gpn = 2` ~4× more efficient. Both `layered.py` (`L` vs `L2`) and Modal's `rematch.py` (`E2`, `ES`, `E2S`) closed this gap cleanly — revealing the **6-for-6 2-gate CMOS separator** below!

---

## 3. Complete Pass/Fail Ledger of All Pre-Cloud Experiments (11–12 December)

### 3.1 Vision DAgger 3-Seed Verification (`vision.py`, PC — Completed & Committed `3c23418`)
Marks: `V1 <= 1.0 px`, `V2 >= 90%`, `V2s >= 90%`, `V3 >= 90%` (must pass on all 3 seeds). Full log: `pass_marks_vision.txt`.

| Way of seeing | Seed | `V1` moving (px) | `V1` after stop (px) | `V2` hit in 2 s | `V2` median / straight | `V2s` at power-on | `V3` quiet |
|---|---:|---:|---:|---:|---|---:|---:|
| `(b)` events only | 1 | `1.018` ✘ | `0.500` ✔ | `99.48%` ✔ | `440 ms` / `0.989` | `0%` ✘ | `98.59%` ✔ |
| `(b)` events only | 2 | `1.032` ✘ | `0.501` ✔ | `99.87%` ✔ | `440 ms` / `0.990` | `0%` ✘ | `98.48%` ✔ |
| `(b)` events only | 3 | `1.033` ✘ | `0.503` ✔ | `99.61%` ✔ | `440 ms` / `0.988` | `0%` ✘ | `98.69%` ✔ |
| `(c)` look + events | 1 | `0.882` ✔ | `0.521` ✔ | `98.70%` ✔ | `440 ms` / `0.993` | `0%` ✘ | `92.77%` ✔ |
| `(c)` look + events | 2 | `0.953` ✔ | `0.547` ✔ | `99.35%` ✔ | `440 ms` / `0.992` | `0%` ✘ | `95.51%` ✔ |
| `(c)` look + events | 3 | `0.917` ✔ | `0.506` ✔ | `99.48%` ✔ | `440 ms` / `0.993` | `0%` ✘ | `93.57%` ✔ |

- **Takeaway:** All 3 seeds agree on every single mark. Note that `(b) events`' `V1 moving` (`1.018–1.033 px`) sits at its own physical floor (centre of latest change pixels = `1.05–1.07 px`), while `V2` (`99.65%` mean) and `V3` (`98.59%` mean) are rock-solid. Both blind-spot fail `V2s = 0%` on stationary targets at power-on (`C4` needed before real desktop use).

### 3.2 Layered Parallel-Scan Circuit `L` & `L2` vs Dense Rematch `E2`, `ES`, `E2S` (PC + Modal)
All 6 circuits matched to `~2.09M` active trainable parameters on exact `turns` (1,750 upd) → `turns12` (350 upd) recipe. Logs: `pass_marks_layered.txt`, `results/rematch_modal/digest.txt`, `results/y1_hdt/digest.txt`.

| Arm (seed 1, `turns12`) | Where | Topology | Gates | Held-out bpc | `M1` | `M2` (ctrl) | `C1` | `T1` (ctrl) | `S2` in/fresh (ratio) | `loops` | `S1` words/fin | 7/7 Marks? |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `Circuit E` (ref) | PC | Dense rec. | 1 | `1.241` | `98.9%` | `70.6%` (`0.4`) | `94.5%` | `58.6%` (`0.0`) | `36.1/80.6` (`45.0%` ✘) | `6.8%` | `92.2 / 100%` | **6/7 ✘** |
| `ES` (1-gate+sw) | Modal | Dense rec. | 1+sw | `1.1756` | `99.2%` | `79.2%` (`0.0`) | `95.1%` | `60.7%` (`0.0`) | `34.0/81.9` (`41.5%` ✘) | `31.3%` ✘ | `98.1 / 76.0%` ✘ | **4/7 ✘** |
| `L` (1-gate scan) | PC | 4-layer scan | 1 | `1.2507` | `99.3%` | `71.3%` (`0.4`) | `94.5%` | `54.3%` (`0.0`) | `39.6/86.1` (`46.0%` ✘) | `8.9%` | `94.4 / 97.9%` | **6/7 ✘** |
| `E2` (2-gate) | Modal | Dense rec. | 2 | `1.2005` | `99.2%` | `72.1%` (`0.0`) | `95.7%` | `68.0%` (`0.0`) | `43.8/61.8` (`70.8%` ✔) | `8.9%` | `95.5 / 97.9%` | **7/7 ✔** |
| `E2S` (2-gate+sw) | Modal | Dense rec. | 2+sw | `1.1817` | `98.9%` | `74.7%` (`0.0`) | `95.8%` | `57.3%` (`0.0`) | `47.2/70.1` (`67.3%` ✔) | `2.6%` | `94.8 / 100%` | **7/7 ✔** |
| **`L2` (2-gate scan)** | **PC** | **4-layer scan** | **2** | **`1.1755`** | **`98.9%`** | **`85.3%` (`0.0`)** | **`96.3%`** | **`65.0%` (`0.0`)** | **`62.5/68.1` (`91.8%` ✔)** | **`3.1%`** | **`94.3 / 99.5%`** | **7/7 ✔ (BEST)** |
| `GRU H` (3-seed mean) | PC/Mod | GRU + copy | — | `0.885` | `99.6%` | `86.7%` (`0.3`) | `95.3%` | `77.9%` (`0.1`) | `71.5/82.0` (`~87%` ✔) | `0.8%` | `91.7 / 98.6%` | **7/7 ✔ (3s)** |
| `GRU H-dt` (3-seed mean) | Modal | Event GRU | — | `0.873` | `99.1%` | `88.6%` (`0.0`) | `95.4%` | `79.0%` (`0.0`) | `70.6/77.1` (`~91%` ✔) | `1.9%` | `94.3 / 98.6%` | **7/7 ✔ (3s)** |

- **Breakthroughs & verdicts:**
  - **6-for-6 2-gate CMOS separator:** Every 2-gate circuit (`E2`, `E2S`, `L2`) passes all 7 conversation marks; zero 1-gate circuits (`E`, `ES`, `L`) do.
  - **Layered `L2` beats dense `E2` and `E2S` everywhere that matters:** `+13.2 pts` M2 over `E2`, `+10.6 pts` M2 over `E2S`, `+21–25 pts` `S2` ratio, best circuit held-out bpc (`1.1755`), `new_subj = 72.81%` (matching H's `72.4%`!), and **4.6× faster** than dense `Circuit E` on `turns` (`1.37 s/upd` vs `6.29 s/upd` solo on RTX 3070; `2.0×` faster on `turns12` at `4.80` vs `9.36 s/upd`, missing the 10× speed mark `SP` on `turns12` because notebook/copy attention + chunk=8 scan scale linearly at `T=700`).
  - **Rematch marks (`rematch_modal`):** `V` passes on all 3; `G1` (`+5 pts` over E on BOTH M2 and T1) and `G2` (within 3 pts of H) FAIL on `E2`, `ES`, `E2S` (`ES` blows up loops to `31.3%`). So no rematch seeds 2–3 run; **`L2` seeds 2–3 are queued on Modal right now** from our exact unchanged `layered.py`.
  - **Y1 (`results/y1_hdt/digest.txt`):** `H-dt` passes **every single conversation mark `M1, M2, C1, T1, S1, S2` on all 3 seeds** (even edging `H` on `M2: 87.2/89.4/89.1%` and `T1: 78.6/78.2/80.3%`), and only narrowly fails Y1's final clause on the unpaged 60-turn round-5 ring test (`44.4/44.4/38.2%` vs H's `42.4/50.7/45.8%`; 6.3 and 7.6 pts behind on seeds 2–3 vs 5-pt allowance).

### 3.3 Irregular Timing (`timing.py` + `layered_timing_eval.py`, PC — Complete)
Full log: `pass_marks_timing.txt`. Marks: `V` (H-dt within 5 pts of H), `R1` (`S=8,16` within 3 pts of `S=4`), `R2` (skip within 3 pts at `1s,5s`), `R3` (`20s,60s` within 5 pts of `1s`), `R4` (circuit beats `H-dt` by `>=10 pts` at `60s`).

| Model / Mode | `0 s` (`pair`) | `1 s` (`pair`) | `5 s` (`pair`) | `20 s` (`pair`) | `60 s` (`pair`) | Slow typing (`20–200 ms`) | Silence compute (60 s) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`H-dt` (3 seeds)** | **`89.4–91.7%`** | **`87.2–91.7%`** | **`87.2–92.1%`** | **`87.2–92.1%`** | **`87.9–91.7%`** | **`46.0–74.3%`** (`93–95%` words) | **0 steps** |
| `GRU H` (3 seeds) | `86.8–92.1%` | `86.0–93.2%` | `81.5–92.5%` | `72.5–90.6%` | `37.0 / 86.0 / 87.6%` | `0.00–0.38%` ✘ | 3,000 steps |
| `Circuit E` (s1, `S=4`) | `70.57%` | `73.96%` | `77.74%` | `77.74%` | `77.36%` (`R3` ✔) | `3.02%` ✘ | 12,000 steps |
| `Circuit E` (skip `<=12`) | — | `42.26%` ✘ | `61.13%` ✘ | `66.79%` | `70.19%` | — | ≤12 steps |
| **`Layered L2` (s1, `S=4`)** | **`85.28%`** | **`85.28%`** | **`88.30%`** | **`84.15%`** | `30.57%` (`R3` ✘) | **`61.13%`** (`93.8%` words) | 12,000 steps |
| `Layered L2` (skip `<=12`) | — | `78.87%` (`-6.4` ✘) | **`88.30%` (`0.0`)** | **`87.17%` (`+3.0`)** | `45.66%` (`+15.1`) | — | ≤12 steps |
| `L2` rates `S=1 / 8 / 16` | `11.3 / 83.0 / 81.9%` | `12.8 / 84.2 / 84.5%` | — | — | — | — | — |

- **Verdict:** **`V` PASS** (all 3 seeds); **`R3` PASS on dense `E`** (fails on `L2` at 60 s and fails on plain `H` across all 3 seeds); **`R1` FAIL** narrowly at `S=16` (`E -4.53`, `L2 -3.39` at 0 s; `S=8` passes on both); **`R2` FAIL** at 1 s (`E -31.7`, `L2 -6.4`, though `L2` skip matches/beats normal stepping at `5–20 s`!); **`R4` FAIL decisively** (`H-dt` beats `E` by `+10.6` to `+14.3 pts` and `L2` by `+57` to `+61 pts` at 60 s with zero silence steps!).
- **Bonus insight on `L2`:** Log-spaced capacitances (`0.002–2.0 s`) in feedforward layers gave `L2` a **+58 pt jump** over dense `Circuit E` on unpractised slow typing (`61.1%` vs `3.0%`), matching `H-dt` (`46–74%`), without losing accuracy out to `20 s`.

### 3.4 Session-Drift Diagnostic, Notebook Scale (N2/N3), and Write-and-Seal (D1) (`pass_marks_write_and_seal.txt`, PC)
- **Part 0 — Session-drift fault check (`session_fault_check.json`):**
  - `stream_shared_H_s1`: wrong earlier subject has *fewer* notes (`5.74` vs `6.44`; strictly fewer in `44.1%`) and is immediately previous in `70.6%` → **recency fault (fix = note age)**.
  - `turns12_g_E_s1`: wrong subject has `~2×` notes (`12.15` vs `6.33`; more in `71.7%`) stealing `6.4×` copy attention (`5.086` vs `0.792`, winning in `95.0%` of errors) → **both crowding and recency** (and upgrading `E -> L2` cured 12-turn `S2` drift from `45.0%` to `91.8%`!).
- **Part 1 — Write-and-seal internal memory (`seal.py`, 6,000 upd CPU):**
  - `armG` (keep-biased GRU ceiling, 3 seeds): `T0 = 31.94–31.96`, `T1(10s) = 30.45–31.04` (`95–97%` ✔), `T3(20 dist) = 31.95–31.99` (`100%` ✔), **FAILS** `T2(60s) = 7.99–9.37` (`25–29%` ✘) and `T4(noise) = 23.27–24.33` (`73–76%` ✘).
  - `arm2` (shut-init smooth sigmoid switch): best circuit arm — **PASSES `S1` sealing** (`swGap = 0.0001 < 0.01`, `swStr = 0.997`) and rejects 20 distractors (`T3 = 10.62` = `95.7%` of `T0`), but narrowly **FAILS Validity** (`T0 = 11.10 < 12.0`) and decays at `10 s` (`2.94`) & `60 s` (`0.25`).
  - `arm1` (`T0 = 8.59`), `arm3` exact-zero (`T0 = 1.02`, zero NaNs after exact `phi(x)` fix), `arm4` 1-bit latch (`T0 = 0.14`), `arm4c` (`0.00`): all **FAIL Validity**.
- **Part 2 — Notebook scale N2 (flat 4,096) & N3 Part 1 (paged 256 + top-2 pages = 768 active; `notebook_n2_n3_eval.json`):**
  - **`B0/P0` PASS (`0.00%` at `k=16` on all 4 models).**
  - **`N2` (`flat_4096`) FAILS `B1` and `B2` catastrophically on ALL 4 models:** `75.7–85.2%` of copy attention leaks onto notes older than 256, collapsing 60-turn round-5 naming by **`-22.9` to `-36.1 pts`** (`H: 42–52% -> 11–16%`; `E: 29.9% -> 6.9%`).
  - **`N3` (`paged_map_d1`, 768 active notes) PASSES `P4` ON ALL 4 MODELS:** Cures crowding cleanly, restoring round-5 naming to within **`-2.8` to `-4.9 pts`** of `plain_256`.
  - **`N3` `P1, P2, P3` FAIL without training:** Mean-averaged 256-note page keys hit `0.0–1.2%` (`P2` fail); even with `100%` oracle page fetch, recall at `k=40` is `0.0–1.56%` (`P1` fail) because `turns12` never practised cross-turn recall (`Y3` needed).

### 3.5 Spring Hand Part A (`vision_hand.py`, PC `S` + Modal `S-mj`, `H` — Complete)
Full logs: `pass_marks_spring_hand.txt`, `results/spring_hand/modal_digest.txt`, `results/spring_hand/test/S_s1..3.json`.

| Arm (3 seeds, `3,000 upd`) | Where | Clean `V2` | `V1` stop (px) | `V3` quiet | `bell` | `leap` | `dj` med (clean) | 2% noise `V2` | 2% noise `dj` med | 2% offset `V2` / drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S` (exp vel baseline) | PC | `99.5–99.9%` | `0.50` | `98.5–98.7%` | `-0.225` | `0.922` | `1,245` | `99.4–99.7%` | `7,797` | `8–13%` / `11.4–13.7 px` |
| **`S-mj` (min-jerk vel)** | **Modal** | **`99.3–99.6%`** | **`0.49–0.53`** | **`95.2–98.4%`** | **`+0.830`** | **`0.307`** | **`66,447`** | **`98.8–99.6%`** | **`191,417`** | `10–21%` / `16.1–16.8 px` |
| `H` (spring hand `K=50`) | Modal | `99.5–99.7%` | `0.40–0.44` | `98.6–98.9%` | `+0.301` | `0.368` | `94,099` | `98.8–99.7%` | `1,725,926` ✘ | `30–54%` / `13.9–16.0 px` |

- **Verdict:** **`H0` PASS**, **`H1` PASS** (all 3 seeds), **`H2` FAIL ON ALL 3 SEEDS** (spring hand jerk under 2% noise is **4.8×, 12.6×, and 9.7× WORSE** than `S-mj`, because fast springs pass line noise straight into position jitter while velocity integration smooths it). Meanwhile, switching the velocity teacher to minimum-jerk (`S-mj`) lifted `bell` from `-0.225` to **`+0.830`** (`+1.055`, prediction `>= 0.2` right!). **Decision:** Use **`S-mj` velocity control** for v1; skip Part B (circuit spring hand) unless specifically wanted.

### 3.6 Analog Hardware Tolerance & Weight Quantization (`analog_tolerance_eval.py`, PC — Complete)
Eval-only `A3`/`Y5` probe (`results/analog_tolerance/analog_tolerance_eval.json`), tested **without retraining** (3 hardware draws per noisy condition on `M2` new-pairing naming & `C1` real words).

| Fault condition | `L2_s1` (clean `85.28%`) | `E_s1` (clean `70.57%`) | `H_s1` (clean `86.79%`) |
|---|---:|---:|---:|
| Clean | `85.28%` (`100.0%`) | `70.57%` (`100.0%`) | `86.79%` (`100.0%`) |
| 5% conductance / weight mismatch | `77.61%` (`91.0%`) | `69.06%` (`97.9%`) | **`86.16%` (`99.3%`)** |
| 10% conductance / weight mismatch | `68.55%` (`80.4%`) | `62.64%` (`88.8%`) | **`85.03%` (`98.0%`)** |
| 20% conductance / weight mismatch | `35.35%` (`41.5%`) | `29.81%` (`42.2%`) | **`79.24%` (`91.3%`)** |
| 10% / 20% capacitor spread | `76.35%` (`89.5%`) / `61.89%` (`72.6%`) | **`70.94%` (`100.5%`) / `63.02%` (`89.3%`)** | — |
| `10 mV` / `20 mV` comparator offset | **`83.65%` (`98.1%`) / `83.52%` (`97.9%`)** | `68.81%` (`97.5%`) / `60.50%` (`85.7%`) | — |
| 6-bit weights (linear / log) | `79.62%` (`93.4%`) / **`83.40%` (`97.8%`)** | `67.92%` (`96.2%`) / `66.04%` (`93.6%`) | `84.15%` (`97.0%`) / — |
| 4-bit weights (linear / log) | `41.51%` (`48.7%`) / `24.91%` (`29.2%`) | **`57.36%` (`81.3%`)** / `47.17%` (`66.8%`) | `17.74%` (`20.4%`) ✘ |
| **`Y5` corner (`10%` + `6-bit`)** | `66.54%` (`78.0%` ✘) | `62.14%` (`88.1%` ✘) | **`83.65%` (`96.4%` ✔)** |
| Full analog corner (`10%+10%C+10mV+6b`) | `71.45%` (`83.8%`, `C1=91.7%`) | `60.25%` (`85.4%`, `C1=88.5%`) | — |

- **Takeaway:** `L2` runs cleanly at **6-bit log weights (`97.8%`)**, **`20 mV` threshold offsets (`97.9%`)**, and **5% mismatch (`91.0%`)**, and circuits degrade far more gracefully than `GRU H` at **4-bit linear weights** (`81.3% / 48.7%` vs `20.4%`). However, under **10–20% multiplicative mismatch**, balanced signed matrix multiplies (`GRU H`) cancel zero-mean errors better than cascaded non-negative conductance dividers (`L2`/`E`), so any future analog chip build should include mismatch-aware noise injection during training.

### 3.7 Local Data Scaling & Precision (`scaling_check.py`, Modal — Complete)
Full log: `results/scaling/digest.txt` (`TinyStories-valid.txt`, `18.46M` train / `0.97M` val, `1,500 upd`, NVIDIA L4).
- **Precision (`SC3`):** **`L2` PASSES `SC3` AND BF16 IS CLOUD-SAFE!** `FP32 = 1.7410 bpc` (`0.566 s/upd`), `TF32 = 1.7412 bpc` (`+0.0002`, `0.517 s/upd`), `BF16 = 1.7420 bpc` (`+0.0010 < 0.010`, `0.521 s/upd`).
- **Data scaling (`SC0/SC1/SC2`):** **`SC0` FAIL (validity):** at 1,500 updates, even the GRU improved only `0.0264 bpc` from 25% → 100% (`1.6683 -> 1.6639 -> 1.6419`, just short of the `0.030` validity mark because 1,500 updates is under-trained on 18.5M chars). `L2` stayed flat (`1.7433 -> 1.7372 -> 1.7410`, gap widening from `0.075` to `0.099 bpc`). Seed 2 not due.

### 3.8 Receptor Bank & Step 1 at 4,000 Updates (`B2`, `B2b`, `B2c`, Modal — Complete)
Full logs: `results/receptor/digest.txt`, `results/receptor_b2b/digest.txt`, `results/receptor_b2c/digest.txt`.
- **`B2b` (4,000 upd, 3 seeds):** Adding an 8-threshold comparator receptor bank (`RB`) on level/pulse wires **solved the squeezed-input gap**: `e2.level` jumped from `2.5%` (1,500 upd) / `23.9%` (4,000 upd arm 0) to **`99.0 / 99.6 / 99.6%`** (`L90` PASS); `e2.pulse` jumped to **`100 / 100 / 98.8%`** (`P90` PASS); `e2.binary` passed **`100 / 100 / 98.4%`** with `RBG4` (`B90` PASS); `RB` stayed within `2 pts` of arm 0 on `e2.labelled`.
- **`B2c` (4,000 upd, 3 seeds):** `K2 (e3.dials8x8)` **PASS** (`99.1–99.5%`), `K4 (e5.port_dropout)` **PASS** (`arm 0: 98.4–100%`; `RB: 100/100/100%`), `e5.general_only` jumped from `45.3%` to **`87.8%` (`RB`)**. Still missing step-1 marks at 4,000 upd: `e3.dials4x4` (`92.5%` vs `95%`), `e4` (`88.7%`, 2/3 seeds `>90%`), `e6` (`85.7%` vs `90%`), `e7` (`57.6%` vs `85%`).
- **Rule for v1:** Give every level/count input wire (board analog lines, vision event counts) an 8-threshold receptor bank — and ONLY those wires.

---

## 4. Modal Runs Still in Progress (as of 12 December, 4:13 am)

Per `MODAL_RUNS_12_DEC.md`, Claude is running the following remaining jobs on Modal (USD 29 cap of USD 30 credit). We skipped all of these on this PC and kept `layered.py` untouched at its exact committed sha256:

| Experiment | What is running on Modal | Preliminary / Current Status |
|---|---|---|
| `vision_circuit.py` (`C2`) | Circuit pointer seed 1 on L4 | Running (gates v1 criterion #3 `CP1`) |
| `layered.py` `L2` seeds 2–3 | Exact sha256 copy of our `layered.py` (`--chunk-t 32 --chunk-t12 8`) | Queued at 3:20 am after our seed-1 7/7 pass |
| `Y8` Moving eye (`vision_eye.py`) | 128×128 screen: `P`, `PF` (pointer fovea), `PG` (own gaze), 3 seeds | Running on L4 |
| `Y6` Day in the stream (`stream_day.py`) | 2-hour unreset stream (`C`, `CS`, `G`, `GS`, 3 seeds + `6,000 upd` revisions) | Running (`pass_marks_stream_y6.txt` 4:10 am notes: `G` passes Y6 on s1 & s3 [`99.96–100%`, 0 typing in 26,877 silent min]; `GS` passes s2 [`99.98%`]; `C` at 6,000 upd passes s1 but s2 drifts `75.5%` because fresh-window training leaves slow cross-exchange state!) |
| `Y6t` Day of talk (`y6_talk.py`) | `H` and `H-dt` on 81-min conversation with 5–30 min silences (eval only) | Running on L4 |
| `Y2` Uneven typing (`y2_uneven.py`) | `H-dt` trained with 25% uneven typing (`20–200 ms`), 3 seeds | Queued at 3:30 am |

---

## 5. Evaluation Against the Fixed v1 Gate (`proposal_before_v1.md`)

`proposal_before_v1.md` fixed 6 criteria *in advance* before specifying v1 as a **circuit** (if criteria 1 or 3 fail, v1's core defaults to the GRU with copy path and the circuit carries on as the hardware line):

| Gate # | Requirement (every seed, toy size) | Status (12 Dec, 4:15 am) | Evidence |
|---:|---|---|---|
| **1** | **B1:** fast layered circuit passes speed mark (`<=0.94 s/upd` on `turns12`), all 7 conversation marks, within 3 pts of `H` (`G2`) | **PARTIAL / PENDING** | `L2` seed 1 **PASSES 7/7 marks** and is within `1.7 pts` of `H` on `M2` (`85.3%` vs `87.0%`), `4.6×` faster on `turns`, **but** misses the `10×` `turns12` speed mark (`2.0×`) and trails `H` by `13.6 pts` on `T1` (`65.0%` vs `78.6%`). Seeds 2–3 running on Modal. |
| **2** | **C1 R3/R4 or C3 TR2:** at least one timing advantage the GRU can't match | **FAIL** | `H-dt` matches/beats both `Circuit E` (`+11–14 pts`) and `L2` (`+57–61 pts`) at 60 s pauses with **0** silence steps, and matches `L2` on slow typing. |
| **3** | **C2 CP1:** circuit points from event vision (`V2 >= 90%`, `V3 >= 90%`) | **PENDING (Modal)** | Seed 1 running on Modal; `0` circuits have passed yet. |
| **4** | **F2 SC2:** circuit scales no worse than GRU | **INCONCLUSIVE (`SC0` fail)** | `1,500 upd` on 18.5M chars under-trained even GRU (`-0.026 bpc`); `L2` gap widened `0.075 -> 0.099 bpc`. |
| **5** | **Daily cycle:** `D3` (told facts/corrections), `D4` (sleep consolidation), `E1` (multi-skill growth) | **NOT RUN YET** | `b2_fixed_check` verified 1-step growth (`79% -> 92%` zero forgetting); `N3` proved bounded paging cures crowding (`P4` pass), but `Y3` + `D3` + `D4` + `E1` have not run yet. |
| **6** | **F1:** one network, one continuous stream, many skills (`MS1–MS3`) | **NOT RUN YET** | `Y6` toy stream is running on Modal right now (first step toward `F1`). |

---

## 6. Recommended v1 Cloud Model Specification (Once Remaining Gates Pass)

When the remaining cheap local/Modal gates pass and you are ready to spend the USD 200 rented cloud budget:

1. **Core Network:**
   - **Primary v1 Companion Core (Recommended):** **Event-driven `H-dt` GRU + copy path** (`log(dt)` input; steps only when an event or character arrives, plus a slow ~1 Hz visual heartbeat per `Y4`). Already passes all 7 conversation marks across 3 seeds, survives 60 s silences at `88–92%` with zero idle compute, and scales cleanly on GPU.
   - **Alternative Circuit-First / Hardware Line Core (only if Modal `L2` s2–3 & `CP1` pass):** **`L2` 4-layer exact parallel-scan 2-gate CMOS circuit** trained in **TF32 or BF16** (verified within `0.0002 / 0.0010 bpc` of FP32), with an **8-threshold receptor bank (`RB`)** on every level/count wire (board inputs, event counts) and mismatch-aware noise injection if targeting analog silicon. Do **not** use 1-gate circuits (`E`/`L`) or speed-switched `ES`.
2. **External Paged Memory (Required for Both Cores):**
   - **Live working buffer:** 256 most-recent notes + **top-2 fetched pages** (`768` active notes max — verified `P4` PASS to cure crowding; **never** flat `4,096+` attention, which collapses round-5 naming by `23–36 pts`).
   - **Addressing & recency:** Add a **note-age bias** (cures `stream_shared` recency drift) and **learned / topic-clustered page summary keys** (never raw 256-note mean keys, which hit `0–1%`), trained explicitly on multi-turn recall-at-distance (`Y3`) and sticky corrections (`D3`).
   - **Sleep consolidation (`D4`):** Periodic offline rehearsal from the day's notebook into weights, keeping rehearsal of old skills so nothing is wiped (`b2_fixed_check.py`).
3. **Vision & Mouse Controller:**
   - **Vision input:** Event-camera change stream (`V2 = 99.65%`, `V3 = 98.59%`), upgraded to **periphery + moving fovea** (`Y8`, pending Modal) plus a **microsaccade / local-filter front (`C4`)** so stationary desktop icons and buttons are visible at power-on (`V2s = 0%` today).
   - **Mouse output:** **Velocity control trained with a minimum-jerk teacher (`S-mj`)** + DAgger closed-loop rollouts (`bell = 0.830`, `V2 = 99.5%`, `4.8–12.6×` smoother under noise than the spring hand). Skip the 4-line spring hand.
4. **Continuous Stream Training (`Y6`):**
   - Train in one continuous state-carrying stream (truncated BPTT) with **1–5% power-on resets** so cold starts work cleanly, rather than fresh-window chunks (which `Y6` seed 2 already caught leaving unpractised slow cross-exchange drift!).

### Exact Cheap Gates to Finish Before Spending the USD 200 Cloud Budget
1. **Read Modal's finishing runs** (`vision_circuit` `CP1`, `L2` seeds 2–3, `Y8`, `Y6`, `Y6t`, `Y2`).
2. **Fix the 0% stationary-target blind spot (`C4`)** on the event eye (`LK` / `LKL` microsaccade look action).
3. **Train and verify paged long-range recall + sticky corrections (`Y3` → `D3` → `D4`)** on `H-dt` (or `L2` if circuit-first).
4. **Run single-stream multi-skill + alone-time initiative (`F1` + `Y7`)** at toy size, followed by **drawing (`proposal_crossing.md` Stage 1)** — noting per Rule 12 that any external **Quick, Draw! or PenGPT downloads still require your explicit approval of file sizes and licences** before downloading.
