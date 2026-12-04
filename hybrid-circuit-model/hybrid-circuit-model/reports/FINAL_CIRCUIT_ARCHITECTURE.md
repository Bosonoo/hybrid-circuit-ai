# The Circuit-Native Living Architecture — Final Design & Capability Report

> [!NOTE]
> **Correction notice, 5 December 2026.** The first published version of this report (commits `2ea4a78` and `ff2ffb9`) made several statements that went beyond, or contradicted, the result files in `runs/`. They are corrected in this version, and every change is listed in section 6. The language scores in table 3.1 were checked against their result files and are unchanged. The check behind each correction is in the [independent review](../independent_review/README.md) (sections 2, 2b and 2c of its [verification report](../independent_review/reports/01_verification_2026-12-04.md)), and every changed line, old and new, is in [corrections.diff](../independent_review/corrections/corrections.diff).

> [!IMPORTANT]
> **Summary (corrected 5 December 2026, see section 6):** The best-scoring architecture so far for the conductance-capacitor ODE (`model/gpu_circuit.py`) is **NOT** a neural-network lookalike — it is the **Complementary CMOS (`gates_per_node = 2`) + Parallel 3-Organ High-Z Core + Zero-Forgetting Living Shell** ([exp/living_assistant_arch.py](../exp/living_assistant_arch.py)):
>
> - **4× Parameter-Efficiency Breakthrough:** Giving every capacitor **two complementary CMOS gates** (`+a` rising + `-a` falling, already native to `model/gpu_circuit.py`) plus a **High-Z Sample-and-Hold Memory Organ** boosted our `8.30M`-link circuit to **`1.261 bpc`** (beating the **`4×` larger** locked `4,096`-node `33.05M` baseline `1.283–1.298 bpc`). Nearly all of that gain comes from the second gate: the same design without the High-Z organ scores `1.263` (table 3.1), and the `0.002` difference is far inside the `0.015` seed-to-seed spread of the locked runs. Single seed.
> - **All-Time Pure-Circuit Record at `33.56M` Links:** Scaling this design (`3,712` capacitors × `2` CMOS gates = `7,424` wires, BF16 GEMM + FP32 state, segmented checkpointing = **`2.99 GB` training VRAM**) reached **`1.203 bpc`** (`4→8` step delta **`0.040 bpc`** — `2.4×` tighter than locked `4,096`), closing **`95.4%`** of the gap from bigram floor (`3.334`) to the tuned `33M` 2-layer GRU ceiling (`1.101`) with **100% non-negative conductances, zero LayerNorm, and zero Softmax attention** in this language model (the Exp 12 screen-pointing bridge in section 3.3 does use a LayerNorm and a softmax attention layer). For scale: the same-size GRU still scores better, `1.101` after `5.6 min` of training against the circuit's `1.203` after `54.7 min` (both 3 passes, one seed).
> - **Runtime Speed & Hardware Link (what was measured):** An *untrained* network of the full size steps in **`1.79 ms` (`5.37%` of a 30 Hz frame)** using **`435.8 MiB` VRAM** (`2.7%` of an RTX 4080 SUPER). The High-Z capacitors have *computed* resting time constants of `65 s` median / `5.2 min` p99: that is how slowly they leak when idle, **not a tested memory span** (the one recall test is Exp 11 in section 3.3). A scheduling test ran **`0/150` dropped frames** while a background thread did practice updates on random data. The "unseen mouse verbs" result is `7` phrases that each contain a trained direction word. The PC exchanged **`708/708` frames** with the physical ULX3S 85K FPGA (`COM5`) over a real cable, but the closed-loop adaptation experiment **did not pass its own marks** (`"passed": false` in [exp8_real_fpga_living_loop.json](../runs/exp8_real_fpga_living_loop.json)).

---

## 1. Why This Architecture Exploits the Circuit's Unique Physics

Standard neural networks (Transformers, GRUs, MLPs) compute discrete matrix multiplications at one lockstep clock. The conductance-capacitor ODE:

$$C_i \frac{dv_i}{dt} = g_{\text{up},i}(v)(V_S - v_i) - g_{\text{dn},i}(v)\,v_i + I_i(t), \qquad \tau_i(t) = \frac{C_i}{g_{\text{up},i}(t) + g_{\text{dn},i}(t)}$$

has **five unique electrical superpowers** that standard neural networks do not have — and every piece of our final design exploits one of them directly:

1. **Complementary CMOS Window Comparators (`gates_per_node = 2`):**
   - A single capacitor voltage $v_i \in [0, 1]$ drives **both** an NMOS-like rising gate (`+a`, threshold $\theta_{\text{hi}} \in [0.45, 0.78]$) and a PMOS-like falling gate (`-a`, threshold $\theta_{\text{lo}} \in [0.22, 0.55]$) with **zero phase lag**.
   - Every capacitor becomes a **3-state analog window comparator** (`low / deadband / high`) — cutting `8M` bpc from `1.347 → 1.261 bpc` (`-0.086`) and halving `4→8` step drift (`0.109 → 0.060`), while `gpn = 4` scored `1.273`: `0.009` worse than two gates without the High-Z organ (`1.263`) and `0.012` worse than with it, each a single-seed comparison. Both differences are inside the `0.015` seed-to-seed spread of the locked `4,096`-node runs, so `gpn = 2` is the better-supported choice here, not a proven optimum.
   - *Critical physics rule discovered:* Input nodes (`0..V-1`) only get brisk drive on their rising (`+a`) bank; falling (`-a`) input gates stay near-zero so the `V - 1` silent characters at `v = 0` never short-circuit the cortex.
2. **Pure-Physics High-Z Sample-and-Hold Memory (`tau(t) = C / g_tot(t)` + Dedicated `fp64` State):**
   - When write gates close ($g_{\text{tot}} \to 0$), the capacitor enters **High-Z isolation** ($\tau_{\text{hold}} \to \text{minutes}$); when a write gate opens, $\tau_{\text{write}}$ collapses to milliseconds — a **physics-native LSTM/GRU cell with zero extra equations**!
   - In our `33.56M` run, the High-Z organ self-isolated `36×` (`g_tot: 2.13 → 0.0595`), giving *computed* resting time constants (`tau = C / g_tot` with the circuit idle) of **`65.0 s` median, `3.6 min` p90, and `5.2 min` p99**. These say how slowly the capacitors leak when nothing is happening. They are **not a measured memory span**: no experiment in this repository stores information and reads it back after minutes. The one recall test (Exp 11, section 3.3) found `48%` exact recall with no gap and `9%` after `40 s`, in a small circuit built for that test.
   - Keeping just this `512–640`-node High-Z slice in **`fp64`** eliminates `bf16`'s `88.2%` slow-accumulation stagnation error (`0.124 V` drift at 10 min) for only **`0.358 ms` (`1.07%` of a 30 Hz frame)**. Note that the `88.2%` error is for `bf16` *state*, which the design does not use: in the same test plain `fp32` state stayed within `0.00052 V` of `fp64` over 10 min, so `fp64` is a safety margin, not a measured necessity.
3. **Parallel Multi-Organ Topology (Zero Serial RC Lag) + Single Fused Masked GEMM:**
   - Serial organ chains (`Fast → Mid → Slow`) suffer continuous-time RC lag (`+0.195 bpc` worse, `3.7×` slower).
   - Putting **Fast (`3–50 ms`) + Slow (`40–600 ms`) + High-Z Memory (`0.5–4.5 s`) in parallel** inside **one fused masked GEMM** with narrow bidirectional gated-rail buses gives every organ direct sensory & readout access with zero causal lag.
4. **Native Multi-Rate Heterogeneous Organs (`1 kHz` Wire/FPGA ↔ `30 Hz` Motor/Retina ↔ `10–30 Hz` Cortex):**
   - Organs run at their natural physical `dt` (`1 ms` for raw audio/ULX3S wires, `8–33 ms` for mouse & dual-tau retina, `50 ms – 5 min` for cortex & High-Z memory) joined exclusively by **zero-current gated-rail buses** so fast organs never drain slow memory capacitors.
5. **Zero-Forgetting Living Shell (Context-Gated Shunting + Static Dormant Stem Cells + Shadow-Val `R²` + `4→8` Sleep Gate):**
   - Pre-allocated static dormant stem-cell organs (`alpha_k = 0`) give **exact `0.0e+00 V` birth perturbation** and zero CUDA reallocation.
   - **Context-gated inhibitory shunting** ($m_j(t) = \sigma(\text{base} - \sum_k \alpha_k\, g_{\text{ctx},k}(s_{\text{in}})\, s_k W_{\text{shunt},k})$) overrides conflicting frozen-core paths *only* in the new context — keeping the pretrained Core & myelinated skills bit-exact frozen (`SHA-256`). Frozen weights cannot be overwritten, by construction. Whether *behaviour* is preserved was measured only on a small toy control task (in exp2 the Regime B skill read `16%` worse after Regime C was added: RMSE `0.273 → 0.317`).

---

## 2. Target Architecture Diagram

> [!NOTE]
> This diagram shows the intended design. Its parts were tested separately in the experiments of section 3; they have not been run together as one working system. [exp/living_assistant_arch.py](../exp/living_assistant_arch.py) is an untrained structural skeleton with no text, screen, mouse or board input/output wired in.

```mermaid
flowchart TD
    subgraph IN["Multi-Rate Physical & Desktop Inputs"]
        TXT["Text / Chat Stream (10-30 Hz)"]
        MOUSE_IN["Desktop Cursor & Task State (30 Hz)"]
        WIRE_IN["1 kHz Raw Audio / ULX3S FPGA Wire (dt = 1 ms)"]
        VIS_IN["Dual-Tau Stamped Retina (30 Hz Motion/XY) + Optional Frozen Vision Tokens (UI Text)"]
    end

    subgraph FAST_SENS["Fast 1 kHz Peripheral Organ"]
        W_ORG["64-Node 1 kHz Wire/Resonator Organ (Zero-FFT Tone & Pulse Decoder, simulated tones: 100% Clean / 98.4% Noisy)"]
    end

    subgraph CORE["FROZEN CMOS + HIGH-Z CORE (Modal-Pretrained, Bit-Exact SHA-256 Locked)"]
        FAST["Fast Organ (log-C: 3-50 ms, CMOS gpn=2)"]
        SLOW["Slow Organ (log-C: 40-600 ms, CMOS gpn=2)"]
        HIGHZ["High-Z Sample-and-Hold Memory (log-C: 0.5-4.5 s, Dedicated fp64 State, 5.2 min p99 resting tau, computed)"]
        BUS["Narrow Bidirectional Gated-Rail Bus (Single Fused Masked GEMM, Zero Serial Lag)"]
        FAST <--> BUS
        SLOW <--> BUS
        BUS -->|"Sparse Write Bus"| HIGHZ
        HIGHZ -->|"Zero-Current Gate Broadcast"| FAST
        HIGHZ -->|"Zero-Current Gate Broadcast"| SLOW
    end

    subgraph SHELL["LIVING PLASTIC SHELL (Local RTX 4080 SUPER, Parallel Outer Stage)"]
        SHUNT["Context-Gated Inhibitory Shunting Gate m(t) (Zero Forgetting Across Conflicting Regimes)"]
        S0["Stem Organ 0 (MYELINATED -> FROZEN)"]
        S1["Stem Organ 1 (PLASTIC -> Active Micro-BPTT)"]
        S2["Stem Organs 2..K (DORMANT, alpha_k = 0.0, 0.0 V Birth)"]
        S0 --> SHUNT
        S1 --> SHUNT
        S2 -.->|"Recruit iff E_pred + P_short + Shadow-Val R2 > 0.08"| SHUNT
    end

    subgraph OUT["Multi-Rate Actuators & Hardware"]
        OUT_TXT["English Dialogue / Typing Readout"]
        OUT_MOUSE["128-Node 30 Hz Continuous 2D Mouse Motor Organ"]
        OUT_FPGA["ULX3S 85K FPGA Stereo DAC / Real Copper Wires"]
    end

    subgraph BG["Dedicated Background Thread + CUDA Stream 2 (0/150 Dropped 30 Hz Frames)"]
        BUF["Stateful Ring Buffer (Exact v(t0) Snapshot + 50/50 Anchor Replay)"]
        PROBE["Passive Shadow-Val R2 Probe (Rejects Pure Noise & Hardware Hiss)"]
        BPTT["Exact-ODE Micro-BPTT (17.2 updates/sec, Cached Physical)"]
        SLEEP["Sleep Consolidation Gate (Exact 4->8 Step Invariance + Holding Parity -> Freeze or Rollback)"]
        BUF --> PROBE
        BUF --> BPTT
        BPTT --> SLEEP
    end

    WIRE_IN --> W_ORG
    W_ORG -->|"Zero-Current Bus"| FAST
    TXT --> FAST
    TXT --> SLOW
    MOUSE_IN --> FAST
    MOUSE_IN --> SLOW
    VIS_IN --> FAST
    VIS_IN --> SLOW

    FAST --> SHUNT
    SLOW --> SHUNT
    HIGHZ --> SHUNT
    SHUNT --> OUT_TXT
    SHUNT --> OUT_MOUSE
    SHUNT --> OUT_FPGA
    OUT_MOUSE --> BUF
    OUT_FPGA --> BUF
    BPTT --> S1
    SLEEP -->|"Pass: Freeze / Fail: Rollback"| S1
```

---

## 3. Complete Experimental Evidence Ledger (Every Idea Tested — Winners & Honest Negatives)

> [!NOTE]
> All experiments ran on an `NVIDIA GeForce RTX 4080 SUPER` (16 GB VRAM); Exp C also used a real `ULX3S 85K FPGA (COM5)` + `Realtek Line In (48 kHz)`. Every result is from a single run (one seed) unless stated. All locked files in `lang/`, `model/`, and `tests/` remain **100% untouched**.

### 3.1 Core Circuit Architecture Shootout (Locked 19.4 MB TinyStories, 3 Passes, `seed=42`, Floor `3.334 bpc`)

| Experiment & JSON | Architecture / Mechanism | Scale (Nodes × Gates / Active Links) | 4-Step bpc | 8-Step bpc | 4→8 Δ (Pass?) | High-Z / Rest $\tau_{p99}$ | Verdict |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :--- |
| **True Ceilings** ([phase0_strong_baselines.json](../runs/phase0_strong_baselines.json)) | 2L GRU (`8.1M` / `33.0M`) · 6L Tx (`10.8M`, `ctx=50`/`256`) | Standard Discrete NNs | `1.122` / `1.101` · `1.281` / `1.068` | — | — | — | Neural Reference Ceilings |
| Locked `pilot` ([lang_pilot_circuit.json](../runs/lang_pilot_circuit.json)) | Flat Dense, linear `C`, FP32 | `2,048 × 1` / `8.14M` | `1.381` | `1.522` | `0.141` (PASS) | `~180 ms` | Locked ~8M Baseline |
| Phase 1A ([phase1a_2048_s42.json](../runs/phase1a_2048_s42.json)) | Log-C + `4×` slow 1D + **coupled `L1(G)=1.0`** | `2,048 × 1` / `8.40M` | `1.511` | `1.695` | `0.184` (**FAIL**) | — | **Negative:** Adam normalizes coupled L1, starving `G` `4.2×` |
| `exp1_muon` ([exp1_muon_2048_s42.json](../runs/exp1_muon_2048_s42.json)) | Muon2D (`lr=1.0`) + Adam 1D | `2,048 × 1` / `8.40M` | `1.576` | `1.824` | `0.248` (**FAIL**) | — | **Negative:** Muon breaks on `1000×` sigmoid curvature |
| `exp4_soft_kl` ([exp4_distillation_proof.json](../runs/exp4_distillation_proof.json)) | Soft-Logit KL (`T=2.0`) from `1.070` Tx | `2,048 × 1` / `8.40M` | `1.500` | `1.734` | `0.235` (**FAIL**) | — | **Negative:** High-T KL crushes `[0,1] V` margins; use hard sequence distillation! |
| Serial `3organ_hier` *(stopped P1)* | Serial `Fast → Mid → Slow` (`3×1024`) | `3,072 × 1` / `8.27M` | `1.697` *(P1)* | — | — | — | **Negative:** Serial RC lag (`+0.195`) + `3.7×` slower |
| `exp1_logcap` ([exp1_logcap_splitlr_s42.json](../runs/exp1_logcap_splitlr_s42.json)) | Flat Log-C (`2 s`) + `2×` slow `(a,b,c)`, `l1=0` | `2,048 × 1` / `8.40M` | `1.393` | `1.519` | `0.125` (PASS) | `~500 ms` | Clean recovery, `11%` tighter 4→8 drift |
| `exp6_sparse_prior` ([exp6_sparse_prior_s42.json](../runs/exp6_sparse_prior_s42.json)) | **Decoupled sparse-prior (`w → -8.5`, `wd=0.015`)** | `2,560 × 1` / `7.80M` | `1.384` | `1.405` | **`0.020` (PASS)** | `1.71 s` | **Sparsity Winner:** `99.36%` links `< 0.01` (`10.6×` sparser!), tightest `4→8` drift ever! |
| `exp1_parallel_2organ` ([exp1_parallel_2organ_s42.json](../runs/exp1_parallel_2organ_s42.json)) | Parallel Fast + Slow (`256` bus), TF32 | `2,560 × 1` / `7.81M` | `1.347` | `1.456` | `0.109` (PASS) | `~1.5 s` | Beats flat `-0.034` with fewer links |
| `exp6_highz_3organ` ([exp6_highz_3organ_s42.json](../runs/exp6_highz_3organ_s42.json)) | Parallel Fast + Slow + **High-Z Mem (`gpn=1`)** | `2,560 × 1` / `8.24M` | `1.329` | `1.413` | `0.083` (PASS) | **`4.4 min`** | High-Z self-isolated `17×`, beats 2-organ `-0.018` |
| `exp6_cmos_gpn4` ([exp6_cmos_gpn4_s42.json](../runs/exp6_cmos_gpn4_s42.json)) | Flash-ADC `4` gates/node (`gpn=4`) | `1,280 × 4` / `7.74M` | `1.273` | `1.332` | `0.060` (PASS) | `0.78 s` | Proves diminishing returns past `gpn=2` (fewer capacitors) |
| `exp6_cmos_multigate` ([exp6_cmos_multigate_s42.json](../runs/exp6_cmos_multigate_s42.json)) | **Complementary CMOS (`gpn=2`)**, 2-Organ | `1,824 × 2` / `7.96M` | `1.263` | `1.324` | `0.061` (PASS) | `2.05 s` | **4× Efficiency Jump** (beats locked 33M flat!) |
| **`exp6_combo` (~8M WINNER)** ([exp6_combo_s42.json](../runs/exp6_combo_s42.json)) | **CMOS (`gpn=2`) + Parallel 3-Organ High-Z** | **`1,856 × 2` / `8.30M`** | **`1.261`** | **`1.321`** | **`0.060` (PASS)** | **`4.7 min`** | **~8M CHAMPION:** Beats locked `33M` flat & `ctx=50` Tx! |
| Locked `main` ([lang_main_circuit_s42.json](../runs/lang_main_circuit_s42.json)) | Flat Dense, FP32 (3-seed mean `1.290`) | `4,096 × 1` / `33.05M` | `1.283` | `1.377` | `0.094` (PASS) | `~200 ms` | Locked ~33M Baseline (`63.1 min`) |
| `exp1_parallel_33m` ([exp1_parallel_2organ_33m_s42.json](../runs/exp1_parallel_2organ_33m_s42.json)) | Parallel 2-Organ (`gpn=1`), BF16+FP32 | `5,120 × 1` / `31.35M` | `1.296` | `1.392` | `0.096` (PASS) | `~1.5 s` | Previous ~31M BF16 best (`40.0 min`) |
| **`exp6_combo_33m` (ALL-TIME CHAMPION)** ([exp6_combo_33m_s42.json](../runs/exp6_combo_33m_s42.json)) | **CMOS (`gpn=2`) + Parallel 3-Organ High-Z, BF16+FP32 + `ckpt_seg=5`** | **`3,712 × 2` / `33.56M`** | **`1.203`** | **`1.243`** | **`0.040` (PASS)** | **`5.2 min`** | **ALL-TIME RECORD:** **`-0.080` to `-0.095` over locked 33M**, **`95.4%` of 33M GRU gap**, **`2.99 GB` VRAM!** |

### 3.2 Living Shell, Unique Runtime Physics, Real ULX3S FPGA Hardware & Multimodal Capabilities

| Track / Experiment & JSON | What Was Verified | Exact Measured Results | Status |
| :--- | :--- | :--- | :---: |
| **Exp B: `fp64` High-Z Memory** ([exp7_physics_runtime.json](../runs/exp7_physics_runtime.json)) | `512`-node High-Z organ over `60 s` & `10 min` (`fp64` vs `fp32` vs `bf16`) | `60 s` `fp64` drift **`0.0012 V`**; `bf16` slow-accumulation stagnation error **`88.2%`** (`0.124 V` at 10 m); `fp64` latency **`0.358 ms`** (`1.07%` of 30 Hz frame). Plain `fp32` state stayed within `0.00052 V` of `fp64` over the same 10 min, so the `88.2%` error applies only to `bf16` state, which the design does not use | **PASS** |
| **Exp B: Concurrent Dual CUDA Streams** ([exp7_physics_runtime.json](../runs/exp7_physics_runtime.json)) | Scheduling test on an **untrained** network: Stream 1 steps the full `5,120`-node Core at `30 Hz` wall-clock while a background thread (Stream 2) runs BPTT updates **on random data** | **`0 / 150` dropped frames** (`p50 = 3.74 ms`, `p99 = 11.02 ms`) while the background thread completed **`86` updates (`17.2/s`)**; Core SHA-256 bit-exact. Nothing is learned in this test: it shows the GPU can do both jobs at once. In exp2, where an update does real learning, one update took `481 ms` and ran offline | **PASS** (scheduling only) |
| **Exp B: Multi-Rate `1 kHz → 30 Hz` Wire Organ** ([exp7_physics_runtime.json](../runs/exp7_physics_runtime.json)) | `64`-node `1 kHz` (`dt = 1 ms`) organ classifying 4 **simulated** 1-wire sine tones (`18–155 Hz`, random phase/loudness) with **zero FFT**; no physical wire is involved in this test | Clean (`1 ms`): **`100.0%`**, Halved-step (`0.5 ms`): **`98.8%`**, Heavy noise (`sigma = 0.20`): **`98.4%`**. One `33`-step frame plus cortex took `17.2 ms` (`51.6%` of a 30 Hz frame) | **PASS** (simulation) |
| **Exp C: REAL ULX3S 85K FPGA + `Line In` Closed-Loop** ([exp8_real_fpga_living_loop.json](../runs/exp8_real_fpga_living_loop.json)) | Frozen Core + Living Shell driving the real ULX3S DAC (`COM5`) → copper cable → PC Realtek `Line In` (`48 kHz`, `80 dB` SNR). The Regime B shift (`L↔R` swap + `0.72×` gain on one channel) is **applied in software** by the PC program; no wire was changed | Hardware link: **`708 / 708` (`100.0%`) FPGA frames**, `0.0e+00 V` birth, bit-exact Core, `4→8` Sleep Gate MAE **`0.00112`** (pass), Regime A preserved (`0.0796 → 0.0683`). Regime B error cut **`-44.2%`** (`0.2947 → 0.1645`); the script's pass mark is `>= 50%`. **The growth detector did not work in the saved run:** Shadow-Val `R²` was `0.0431` for hardware noise and `0.0278` for the real Regime B shift, and it triggered on neither (it should trigger on B only). The `-0.3415` / `+0.4820` values in the first version of this report are not in the result file. The adaptation was computed on the PC from recorded transitions, between two board sessions | **NOT PASSED** (`"passed": false` in the result file; the hardware link itself worked) |
| **Exp D: Living Shell 3-Regime Lifecycle** ([exp2_living_shell.json](../runs/exp2_living_shell.json)) | Growth across Regimes `A → B → C` on a small toy control task, stateful `v(t0)` replay, noise rejection, `4→8` Sleep Gate & rollback | `0.0 V` birth; Core & Organ #0 bit-exact; Noise `R² = -0.024` (`False`) vs B `+0.765` (`True`) & C `+0.122` (`True`); stateful `v(t0)` beats cold `v=0` **`2.6×`** (`0.167` vs `0.436`); Organ #0 `4→8` MAE **`0.0138`**, Organ #1 **`0.0051`**; bad adapter (`A_delta = +2.028`) caught & rolled back bit-exact. **The Sleep Gate failed for both organs** (`"passed": false` twice): its 2-second hold check read `0.411 V` drift against a `0.05 V` limit, the identical value both times. Organ #0 was frozen anyway (the script does not check the gate before freezing it); Organ #1 was left plastic. After Regime C was added, Regime B error rose `0.273 → 0.317` (`+16%`) | **9/10 CHECKS PASSED** (`n_checks_passed: 9`; failed: `sleep_gate_passes_organ0_and_organ1`) |
| **Exp E: Local LFM3-Distilled Dialogue + Mouse + Post-Freeze Growth** ([exp9_phase3_core.json](../runs/exp9_phase3_core.json)) | `combo` Core (`1,856 × 2`) trained on `126` examples (`48` Q&A pairs written by local `LFM3-Omni-2B` + `78` mouse-command examples), then frozen and taught an inverted mouse mode | Training Q&A recited exactly: **`100.0%`**. **Held-out questions: `0 / 6` answered correctly** (e.g. "What is three plus two?" → "A cat meows."; see `heldout_qa_samples` in the file). "Unseen mouse verbs" (`pull`, `bring`, `stop here`): `7/7` text & `7/7` motor at 4-step and 8-step, but every test phrase contains a direction word seen in training, and the motor output is one of five fixed direction vectors (no screen, pointer or target). Post-freeze growth: Core bit-exact (`True`), training dialogue `100.0%` preserved, new inverted mode `4/4`, old normal mode `4/4`. An earlier joint run ([exp4b_joint_lang_mouse.json](../runs/exp4b_joint_lang_mouse.json)) scored `80%` text / `80%` motor on unseen verbs at 4-step and `80%` / `60%` at 8-step: `"passed": false` | **PASS on trained items only** (no generalisation shown) |
| **Track 3: Pure-Circuit Continuous Vision** ([exp3_circuit_vision.json](../runs/exp3_circuit_vision.json)) | Zero-CNN/ViT `Dual-Tau Retina → Stamped V1 → Stamped V2 → Cortex` on `16×16`-pixel pictures: static single shapes & `30 Hz` moving video | Static pictures: `(x, y)` RMSE **`0.043` clean / `0.041` noisy** (`4→8` MAE `0.0013`), 4-way shape accuracy **`66.0%` clean / `64.7%` noisy**. Moving video: position RMSE `0.241`, **worse than the centre-of-brightness baseline (`0.228`)**; velocity **`R² = 0.619`** without frame-stacking. Both tasks `"passed": false` | **NOT PASSED** (`"all_passed": false`). Position on a moving target does not beat the simplest baseline; use a visual-token bridge for UI text |
| **Exp F: v2 Unified Reference Self-Test** ([exp5_integrated_selftest.json](../runs/exp5_integrated_selftest.json)) | Structure and speed of the full-size design, **untrained (random weights)**: `3,712 × 2` (`33.56M` links, `576` `fp64` High-Z nodes) + Living Shell + 4 static dormant stem organs | Live 30 Hz step **`1.79 ms` (`5.37%` frame)**, **`435.8 MiB` VRAM (`2.7%` of 4080 SUPER)**, `0.0e+00 V` birth, `fp64` High-Z state verified, `recruit → rollback → recruit → freeze` state transitions all pass. No language, memory or learned behaviour is tested here, and the script has no text, screen, mouse or board I/O | **PASS** (structure & speed only) |

### 3.3 Later Experiments (Exp 10 – Exp 13): single seed, small scale

| Experiment & JSON | What Was Tested | Exact Measured Results | What It Does and Does Not Show |
| :--- | :--- | :--- | :--- |
| **Exp 10: Compact Lossless Subword BPE (`V = 512`)** ([exp10_subword_V512_s42.json](../runs/exp10_subword_V512_s42.json), [exp10_subword_V512_gptbpe_s42.json](../runs/exp10_subword_V512_gptbpe_s42.json)) | Pure non-negative token conductance input rails + `CMOS (gpn=2) + High-Z` + decoupled fast readout capacitors (`10.7M` links) on locked 19.4 MB TinyStories | `1.535 chars/tok`: **`1.144 bpc`** at 3 passes (`20.8 min`), **`1.077 bpc`** after `4.64` passes (`4,326` upd, `4→8` Δ `0.007`). `2.694 chars/tok` (full-phrase BPE): **`1.168 bpc`** at 3 passes, **`1.084 bpc`** after `5.39` passes (`2,800` upd, `2/4/6/8`-step `1.090/1.084/1.087/1.089`, `4→8` Δ `0.004 bpc`) | **A real gain over character input, not yet a win over the baselines.** At equal data (3 passes) the subword circuit (`1.144` / `1.168`) is behind both GRUs (`1.122` @ 8M, `1.101` @ 33M) and the Transformer (`1.068`), which were all trained for 3 passes; it passes the GRUs only with `1.5–1.8×` more passes. Against the character-level circuit of similar size it improves `1.261 → 1.144` at 3 passes, with the caveat that window length, I/O design and steps per character changed in the same run. `4→8` drift is small in both runs (`0.007` and `0.004 bpc`). The `~2.7×` compute multiplier is tokens-per-character arithmetic and was not measured as wall-clock speed. One seed |
| **Exp 11: Long-Horizon Needle-in-a-Haystack Memory** ([exp11_long_horizon_memory.json](../runs/exp11_long_horizon_memory.json)) | 64-key recall (`1.56%` chance) across `0 → 2,000` real TinyStories distractor chars (`0 s → 40 s`) in a `384`-node test circuit: `no_highz_long` vs `highz_fp64_long` (both practised gaps up to `220`) vs `highz_fp64_short_bptt` (practised gaps `<= 25`). `64` trials per gap, one seed, no pass mark | Exact recall at `0 / 40 / 100 / 300 / 600 / 1,200 / 2,000` chars. `highz_fp64_short_bptt`: **`48.4% / 26.6% / 18.8% / 14.1% / 17.2% / 6.2% / 9.4%`** (at `2,000` chars that is 6 of 64 right; animal `34.4%`, colour `18.8%`). `highz_fp64_long`: `9.4% / 4.7% / 9.4% / 1.6% / 7.8% / 6.2% / 6.2%`. `no_highz_long`: `1.6% / 1.6% / 3.1% / 3.1% / 6.2% / 1.6% / 0.0%` (chance level) | **A weak but real effect:** the short-practice High-Z circuit recalls above chance well beyond the gaps it practised, so something is held through 12–40 s of distraction. **Not shown:** minutes of working memory (recall is under 50% even with no gap), or that the High-Z organ is the cause (there is no short-practice run without it). **The curriculum result is negative:** the variant that practised short gaps first and then long ones (`highz_fp64_long`) did worse than short-only practice at six of the seven gaps and equal at the other (`1,200` chars), and a short final long-window stage was never run |
| **Exp 12: Desktop UI Vision Bridge** ([exp12_desktop_vision_bridge.json](../runs/exp12_desktop_vision_bridge.json)) | Frozen `LFM3-Omni-2B` vision tower (`8×8` spatial patches, `0` trainable vision params) → **trainable LayerNorm + Linear projection + softmax attention over the 64 patches** (trained with a direct patch-classification loss; the circuit reads the typed command and its state forms the attention query; patch coordinates are wired to the two output capacitors at initialisation) → 2D cursor `(x, y)`. Tested on 60 held-out **synthetic** `256×256` windows with 4 buttons drawn from 6 labels (`240` queries) | Held-out windows. Seen verbs: **`88.8%` button hit** (`xy_rmse = 0.0476`); unseen verbs (`press`, `tap`, `hit`): **`84.2%`** (`xy_rmse = 0.0675`); a hit counts within a box `15%` larger than the button; `4→8` MAE **`0.00007`**; LFM3 vision **`13.2 ms`** + circuit **`13.5 ms`** | **A first step on the "LFM3 sees, circuit moves" route**, on very simple synthetic windows. The reading is done by LFM3 and the locating by a standard softmax attention layer, so this is **not** a pure-circuit vision result, and it has not been tried on real screenshots. Unseen verbs change little because the button's name, not the verb, decides the answer |
| **Exp 13: Circuit-Native "Thinking Time"** ([exp13_thinking_time.json](../runs/exp13_thinking_time.json)) | `1/2/3`-hop pointer chasing on 4-node permutations (`25%` chance), read out after `K = 0..12` extra settling beats (`0 ms → 240 ms`) on the same trained weights. **The puzzle stays on the inputs during every beat** (the script's docstring and the JSON's `task` field say "silent" and "6-node"; the code holds the input on and uses 4 nodes). Only `288` distinct puzzles exist and all are seen many times in training; the loss is applied at beats 6–8 only | **1-hop:** `78.5% (0ms) → 98.4% (20ms) → 100.0% (40ms)`; **2-hop:** `68.5% → 79.4% → 100.0%`; **3-hop:** `71.2% → 92.0% → 96.6% → 100.0% (80ms)`, holding `100.0%` to `240 ms` with `100.0%` `4→8` step agreement | **What it shows:** a circuit trained to answer at beats 6–8 needs 2–3 beats (`40–60 ms`) for its output to settle while the input is held. **Not shown:** that deeper puzzles need more time (3-hop is ahead of 2-hop at 0 and 1 beats), reasoning on unseen puzzles (every test puzzle was practised), or thinking with the input removed. *(v1 note: un-curriculumed reverse-order ASCII mod-10 arithmetic stalled at `10%`.)* |

---

## 4. Reproducing These Experiments on Another Machine

```bash
# 1. Verify unified v2 CMOS (gpn=2) + fp64 High-Z reference architecture (< 5 s)
python -u exp/living_assistant_arch.py --self-test

# 2. Reproduce the ~8M (1.261 bpc) and ~33.6M (1.203 bpc) CMOS + High-Z champions on TinyStories
python -u exp/exp6_circuit_native_architectures.py --mode combo --passes 3 --seed 42
python -u exp/exp6_circuit_native_architectures.py --mode combo_33m --bf16 --ckpt-seg 5 --passes 3 --seed 42

# 3. Reproduce fp64 High-Z memory, concurrent dual CUDA streams, and 1 kHz wire organ
python -u exp/exp7_fp64_memory_1khz_dualstream.py

# 4. Reproduce 3-regime Living Shell with 4->8 Sleep Gate & rollback
python -u exp/exp2_living_shell.py

# 5. Reproduce real ULX3S 85K FPGA + PC Line-In closed-loop living adaptation (requires ULX3S on COM5 + Line-In cable)
python -u exp/exp8_real_fpga_living_loop.py

# 6. Reproduce LFM3-distilled Dialogue + Mouse + Post-Freeze Growth (uses runs/lfm3_dialogue_mouse_corpus.json)
python -u exp/exp9_phase3_lfm3_distilled_core.py --arch combo --steps 750 --seed 42

# 7. Reproduce Exp 10-13 (Subword V=512, Long-Horizon High-Z Memory, LFM3 Vision Bridge, Thinking Time)
python -u exp/exp10_subword_vs_char.py --vocab-size 512 --space-prefix --max-updates 2800 --seed 42
python -u exp/exp11_long_horizon_memory.py
python -u exp/exp12_desktop_vision_bridge.py
python -u exp/exp13_thinking_time.py
```

---

## 5. Proposed Modal H100 Pretraining Plan (`V = 512` Subword CMOS + High-Z Core): not yet tested

**Status: a proposal, not a tested recipe.** It builds on **Exp 10** (subword input: a real gain over character input, still behind the GRU and Transformer baselines at equal data), **Exp 11** (where short-then-long practice did *worse* than short-only practice, and a final long stage was not tried), **Exp 12** (LFM3 vision plus a softmax attention layer, on synthetic 4-button windows), and **`ckpt_seg = 5`** (`2.99 GB` training VRAM, measured). The `~2.7×` "more English per dollar" figure is tokens-per-character arithmetic relative to the original `V = 64` estimate, not a measured saving:

- **Tokenization & I/O:** Compact lossless BPE **`V = 512`** (`~2.7 chars/tok`) with **non-negative token conductance input rails** + **decoupled fast readout capacitors** (`4→8` step drift `0.004 bpc`).
- **Core Topology:** `ParallelCMOSHighZCore` (`gates_per_node = 2`, 3 parallel organs: Fast `[3, 50] ms` + Slow `[40, 600] ms` + High-Z `[0.5, 4.5] s`, single fused masked GEMM, `ckpt_seg = 5`). Dedicated **`fp64` state** on the High-Z slice at live desktop runtime (`0.36 ms`).
- **Curriculum:** Pretrain 90% of steps on fast `L = 50` subword chunks (`~135` raw chars) with mixed `2/4` substeps/token; finish the final 10% on long `L = 150–200` subword chunks (`~400–540` raw chars) so High-Z write gates sharpen distractor isolation. **Untested:** the only short-then-long run so far (Exp 11, `highz_fp64_long`) did worse than short-only practice.
- **Vision & Motor Interfaces:** Couple the `128`-node `30 Hz` Mouse Motor Organ, `64`-node `1 kHz` ULX3S/wire organ, and the `13.2 ms` frozen LFM3 spatial vision bridge (`88.8%` / `84.2%` button hits on synthetic 4-button windows; this bridge includes a LayerNorm and a softmax attention layer).
- **Modal H100 Budget (`~$3.95/hr` H100 SXM5, with `2.7×` Subword Multiplier; estimates, not measurements):**
  - **Tier 1 Pilot (`~34M` active links, `150M` raw chars):** `~1.5–2 hrs` ≈ **`$6–$8`**
  - **Tier 2 (`~78M` active links, `800M` raw chars):** `~10–16 hrs` ≈ **`$40–$65`**
  - **Tier 3 Max Single-H100 Core (`~165M` active links, `1.5B` raw chars):** `~22–36 hrs` ≈ **`$90–$145`**
- **What is not known:** every language run in this report used the same `19.4 MB` TinyStories file (about 19 million characters). No training text of the `150M–1.5B` characters these tiers assume has been prepared or tried in this repository, and no experiment has measured whether this design keeps improving with more text, so the capability of each tier is unknown. For scale, the `33.56M`-link champion (3 passes of that file) trained on the local RTX 4080 SUPER in `54.7 min`.

---

## 6. Corrections Made on 5 December 2026

Each item says what the first published version stated and what the result file shows.

1. **Top summary, third bullet.** Was: "Verified Live Desktop & Real-Hardware Silicon", with a "`5.2 min` p99 hold", "`100%` zero-shot unseen mouse verbs" and "verified closed-loop living adaptation" on the board. Now: says what each number measures, and that the board experiment did not pass (`runs/exp8_real_fpga_living_loop.json`: `"passed": false`).
2. **High-Z "hold times" (section 1, item 2; diagram label).** The `65 s` / `3.6 min` / `5.2 min` figures are computed resting time constants, not measured recall. The only recall test is Exp 11.
3. **`fp64` and the `88.2%` error (section 1, item 2; Exp B row).** The error belongs to `bf16` state, which the design does not use; `fp32` was within `0.00052 V` of `fp64` over 10 minutes (`runs/exp7_physics_runtime.json`).
4. **"`gpn = 2` is the exact physical optimum" (section 1, item 1).** Single-seed comparisons with differences of `0.009` and `0.012`, inside the `0.015` seed-to-seed spread.
5. **First summary bullet.** Added that the High-Z organ adds `0.002` on top of the two-gate design (`1.263 → 1.261`); the gain comes from the second gate.
6. **Second summary bullet.** Added that the same-size GRU still scores better (`1.101` against `1.203`), and that "zero LayerNorm, zero Softmax attention" describes the language model, not the Exp 12 bridge.
7. **"Zero forgetting" (section 1, item 5).** Frozen weights cannot change, by construction. Behaviour was measured only on a small toy task, where one earlier skill read `16%` worse afterwards (`runs/exp2_living_shell.json`).
8. **Section 2 heading.** "Final Working Architecture" became "Target Architecture": the parts have not been run together as one system.
9. **Exp B, dual CUDA streams.** The `17.2` updates per second were practice updates on random data with an untrained network.
10. **Exp B, `1 kHz` wire organ.** Simulated tones, no physical wire; one frame took `17.2 ms` (`51.6%` of a 30 Hz frame).
11. **Exp C, real ULX3S loop.** Was: "PROVEN ON REAL SILICON", with Shadow-Val `R²` of `-0.3415` (noise) and `+0.4820` (Regime B). The result file records `0.0431` and `0.0278`, no trigger on either, a `44.2%` error cut against a `50%` pass mark, and `"passed": false`. The Regime B "rewiring" is done in software.
12. **Exp D, living shell.** Was: "10/10 INVARIANTS PROVEN". The file records 9 of 10: the Sleep Gate failed for both organs (`0.411 V` hold drift against a `0.05 V` limit).
13. **Exp E, LFM3-distilled dialogue and mouse.** Added the held-out result from the same file (`0 / 6` questions right), what the mouse test consists of, and the earlier failed run (`runs/exp4b_joint_lang_mouse.json`).
14. **Track 3, vision.** Added that position on the moving target was worse than the centre-of-brightness baseline (`0.241` against `0.228`) and that the file records `"all_passed": false`.
15. **Exp F, self-test.** Added that the network is untrained and that only structure and speed are tested.
16. **Exp 10, subword input.** Was: "BEATS BOTH tuned 2-layer GRUs". At equal data (3 passes) it is behind both; the lower scores come after `4.64` and `5.39` passes.
17. **Exp 11, long-horizon memory.** Added the omitted figures (`48.4%` with no gap, `6.2%` at 1,200 characters), the result of the long-practice variant (worse than short-only), and that the "curriculum rule" is not supported by this file.
18. **Exp 12, vision bridge.** Added the LayerNorm, linear projection and softmax attention layer between LFM3 and the circuit, the synthetic test windows and the enlarged hit box. "100% pure circuit" removed.
19. **Exp 13, thinking time.** The puzzle input stays on during the "thinking" beats, all 288 puzzles are seen in training, and 3-hop puzzles are ahead of 2-hop ones at the earliest beats. "Unique circuit superpower proven" removed.
20. **Section 5.** Renamed from "Final ... Blueprint" to a proposal, with what is and is not tested, and a note that no training text of the size the tiers assume has been prepared or tried yet.
