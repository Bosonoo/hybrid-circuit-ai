# Circuit-Native Living Architecture — Plan, Ideas, Methods & Reproducibility Guide (`exp/`)

This folder contains the complete experimental program that evolved the locked dense character-level circuit baseline (`lang/`, `1.381 bpc` @ `2,048` nodes; `1.283–1.298 bpc` @ `4,096` nodes) into a **verified, reproducible, circuit-native Frozen Core + Living Desktop Shell architecture** ([living_assistant_arch.py](living_assistant_arch.py)), summarized in **[reports/FINAL_CIRCUIT_ARCHITECTURE.md](../reports/FINAL_CIRCUIT_ARCHITECTURE.md)**.

All locked baseline files in `lang/`, `model/`, and `tests/` remain **100% untouched**.

---

## 1. Target Vision & Core Ideas

Build a personal AI assistant purely on the smooth, exact-exponential conductance-capacitor ODE (`model/gpu_circuit.py`):

$$C_i \frac{dv_i}{dt} = g_{\text{up},i}(v)(V_S - v_i) - g_{\text{dn},i}(v)\,v_i + I_i(t), \qquad \tau_i(t) = \frac{C_i}{g_{\text{up},i}(t) + g_{\text{dn},i}(t)}$$

1. **One Offline Pretraining Pass (Modal H100) → Bit-Exact Frozen Foundational Core:** Pretrain a foundational multi-organ cortex on sequence-level distilled English dialogue, Q&A, instructions, and continuous 2D mouse/desktop control, then freeze its weights bit-exact (`SHA-256` verified).
2. **Live on a Consumer PC at Human Speed (`10–60 Hz` Cortex/Motor, `1 kHz` Fast Sensory/Wire Organs):** Spend `< 6%` of an RTX 4080 SUPER on live real-time stepping (`1.79 ms` / `436 MiB` VRAM for a `33.56M`-link core) so the remaining `> 90%` GPU compute and `> 14 GB` VRAM continuously adapt in the background.
3. **Autonomous Real-Time Growth, Myelination & Sleep Consolidation:** Pre-allocate static dormant stem-cell organs (`alpha_k = 0`, `0.0e+00 V` birth perturbation, zero CUDA reallocation), recruit a new organ only when genuinely learnable novelty appears (ignoring pure audio/hardware noise), adapt via stateful `v(t0)` micro-BPTT with context-gated inhibitory shunting (zero catastrophic forgetting), stiffen plasticity as organs mature ("myelination"), and freeze winners overnight only after passing the `4→8` substep invariance & holding-drift Sleep Gate (rolling back regressions bit-exact).

---

## 2. Physics Guardrails & Engineering Rules (Verified by Experiment)

| # | Guardrail / Idea | Experimental Verdict & Exact Rule |
| :---: | :--- | :--- |
| **1** | **No standard AdamW decay on conductance logits; test sparse-prior decay (`w → w_off`) vs `L1(G)`** | **PROVEN (`phase1a`, `exp6_sparse_prior`):** Coupled `L1(G)` inside `loss.backward()` fails under Adam (`1.511 bpc`, starving `G` `4.2×` because Adam normalizes constant gradients). **Decoupled** sparse-prior decay (`w ← w - lr * wd * (w - w_off)`, `w_off = -8.5`) works cleanly (`1.384 bpc`, prunes `99.36%` of links `< 0.01`, tightest `4→8` drift `0.020 bpc`). Use `wd = 0.0` for peak bpc, or `wd = 0.002–0.005` for ultra-sparse/FPGA compilation. |
| **2** | **Log-space capacitances (`C = cap_min * exp(sigmoid(c) * ln(cap_max/cap_min))`)** | **PROVEN (`exp1_logcap`, `exp6`):** Equal gradient resolution across ms-to-seconds timescales (`11%` tighter `4→8` drift, `C_p99` reaches `3–4 s`). |
| **3** | **Split optimizer rates (`1D` physics slower than `2D` conductances) + Muon A/B** | **PROVEN (`exp1_logcap`, `exp1_muon`):** Slow ONLY `(a, b, c)` by `2×` (`0.01` vs `0.02`), keeping `beta` and `in_gain` at full LR (`0.02`). **Muon2D FAILED (`1.576 bpc`)** because global matrix orthogonalization breaks across `1000×` sigmoid curvature spread; stick with Adam (zero weight decay). |
| **4** | **Complementary CMOS Multi-Gate Comparators (`gates_per_node = 2`)** | **MAJOR BREAKTHROUGH (`exp6`):** Using `model/gpu_circuit.py`'s native `gates_per_node = 2` (`+a` rising + `-a` falling per capacitor) turns every node into a zero-lag 3-state analog window comparator — a **`4×` parameter-efficiency jump** (`8.30M` links hit `1.261 bpc`, beating the locked `33.05M` baseline; `33.56M` hit `1.203 bpc`, `4→8` Δ `0.040`). `gpn = 4` (`1.273`) confirmed `gpn = 2` is the physical optimum. *Rule:* keep falling (`-a`) input gates near-zero so silent chars at `v = 0` never short-circuit the cortex. |
| **5** | **Parallel Multi-Organ Core + High-Z `fp64` Sample-and-Hold Memory** | **PROVEN (`exp1`, `exp6`, `exp7`, `exp11`):** Serial chains (`Fast→Mid→Slow`) fail from RC causal lag (`+0.195 bpc`, `3.7×` slower). **Parallel Fast (`3–50 ms`) + Slow (`40–600 ms`) + High-Z Memory (`0.5–4.5 s`)** in one fused masked GEMM self-isolates `36×` (`65 s` median / `5.2 min` p99 hold!). Dedicated **`fp64` state** on the High-Z slice eliminates `bf16`'s `88.2%` slow-accumulation stagnation for only `0.358 ms/frame`, and zero-shot extrapolates needle recall `24×–80×` past training (`2,000` chars / `40 s`). |
| **6** | **Compact Lossless Subword BPE (`V = 512`) + Non-Negative Input Rails + Decoupled Readout** | **MAJOR BREAKTHROUGH (`exp10`):** Eliminates raw-char step bottleneck (`2.694 chars/tok`), cuts `4→8` ODE drift `35×` down to **`0.004 bpc`**, and lets a **`10.7M`-link pure circuit hit `1.077–1.084 bpc`**, beating BOTH tuned `8.1M` (`1.122`) and `33.0M` (`1.101`) 2-layer GRUs while multiplying Modal throughput/context by `~2.7×`. |
| **7** | **Zero-Forgetting Outer Living Shell + Context-Gated Shunting + Stateful `v(t0)` Replay** | **PROVEN (`exp2`, `exp7`, `exp8`, `exp9`):** Never inject plastic conductances directly onto frozen slow memory capacitors (destroys `tau = C/g`), and never use an unconditioned global shunt (erases old skills). Use **context-gated inhibitory shunting** on a parallel outer shell, snapshot exact `v(t0)` (`2.6×` better working memory than cold `v = 0`), cache `Physical` once per frame, and run CUDA Stream 2 micro-BPTT on a **dedicated background thread** (`0/150` dropped 30 Hz frames at `17.2` async updates/sec!). |
| **8** | **Noise-Proof Autonomous Growth (`Shadow-Val R²`), Myelination & `4→8` Sleep Gate** | **PROVEN (`exp2`, `exp8`):** Raw `rho_coh` false-triggers on pure noise (`0.23` global DC bias gradient). **Shadow-Val `R² > 0.08`** cleanly rejects pure noise (`-0.024`) and real ULX3S hardware noise (`-0.3415`) while firing on novel skills (`+0.122` to `+0.765`). Exact `4→8` Sleep Gate + holding-drift parity catches corrupted adapters (`A_delta = +2.028`) and rolls back bit-exact. |
| **9** | **Sequence-Level Distillation (NEVER Soft-KL) & Short-Then-Long Curriculum** | **PROVEN (`exp4`, `exp9`, `exp11`):** High-T (`T = 2.0`) soft-KL hurts bounded `[0, 1] V` circuits (`1.500` vs `1.393`, `4→8` FAIL). Use **sequence-level synthetic text + action targets** trained with direct hard CE + MSE motor loss (`100%` seen Q&A & `100%` zero-shot unseen mouse verbs). Train 90% on short chunks (`L = 50` subwords) before a short final long-window (`L = 150–200`) pass. |
| **10** | **Multi-Rate Physical Embodiment (`1 kHz` Wires, Real ULX3S FPGA, Desktop Vision Bridge, Thinking Time)** | **PROVEN (`exp3`, `exp7`, `exp8`, `exp12`, `exp13`):** `1 kHz` wire organ decodes raw tones with zero FFT (`100%` clean / `98.4%` noisy); real ULX3S 85K FPGA + `Line In` closed-loop living shell passes `708/708` frames (`4→8` MAE `0.00112`); pure-circuit dual-tau retina gives `0.041` XY RMSE & `vel_R² = 0.619` while frozen LFM3 vision bridge achieves `88.8%` seen / `84.2%` zero-shot unseen desktop UI button clicking in `13.2 ms`; extra physical ODE settling time boosts multi-hop reasoning `+31.4%` to `100.0%`. |

---

## 3. Pitfalls Documented (So You Don't Hit Them Again)

1. **Adam + Coupled `L1(G)`:** Adding `lambda * G.mean()` to `loss` gets normalized by Adam's second moment, collapsing conductances `4.2×` (`phase1a_2048_s42.json`). Always use decoupled decay toward `w_off` if sparsity is desired.
2. **Falling (`-a`) Input Gates on Silent Characters:** With `gates_per_node = 2`, silent input nodes sit at `v = 0`, where `-a` gates are `100%` open. Initializing `in_mean = _logit(0.3)` on both banks dumps `63 × 0.3 × 2 ≈ 38` short-circuit conductance onto every node; only initialize brisk drive on rising (`+a`) input gates.
3. **Python Late-Binding Closure Inside `torch.utils.checkpoint`:** Capturing loop variables `xs, ys` by closure inside `for t0 in range(0, T, ckpt_seg)` causes all segments to recompute backward against the *final* segment's data! Always pass `_xs, _ys` explicitly as arguments to `checkpoint(run_seg, v, xs, ys, ...)`.
4. **Same-Thread CUDA Stream 2 Submission:** Launching Python autograd for Stream 2 micro-BPTT on the main 30 Hz thread blocks CPU frame pacing (~40 ms GIL/enqueue time) even when live GPU kernels take `2 ms`. Always run Stream 2 on a dedicated background Python thread.
5. **Half-Cycle Shadow-Val Splits:** Splitting a slow periodic trajectory into first-half train / second-half val extrapolates out-of-phase; split the ring buffer across multi-cycle or interleaved windows.

---

## 4. Environment & Prerequisites

All scripts run from `hybrid-circuit-model/hybrid-circuit-model/` using Python 3.11+ with PyTorch (CUDA recommended; tested on `NVIDIA GeForce RTX 4080 SUPER` 16 GB VRAM, PyTorch 2.x, `lfm3/.venv`):

```bash
cd hybrid-circuit-model/hybrid-circuit-model

# 1. Core Python dependencies (PyTorch with CUDA + numpy + pillow + pyserial + sounddevice)
pip install -r requirements.txt

# 2. Download TinyStories-valid.txt (19.4 MB) outside the repo into ../../data/tinystories/
python -I lang/run_all.py --download --only download   # or see lang/README.md

# 3. Optional (only needed to re-extract LFM3 dialogue/vision features in exp9/exp12;
#    exp9 already uses the committed runs/lfm3_dialogue_mouse_corpus.json without LFM3!):
#    Download LiquidAI/LFM3-Omni-2B into ../../models/LFM3-Omni-2B/

# 4. Optional (only needed for exp8 real physical FPGA test):
#    Plug ULX3S 85K FPGA into US1 (COM5) + 3.5 mm aux cable to PC blue Line-In jack, then:
run.bat prog
run.bat check
```

---

## 5. Complete Experiment Index & Reproduction Commands

| Script | What It Tests | Exact Command | Runtime (4080S) | Committed Result JSON |
| :--- | :--- | :--- | ---: | :--- |
| [living_assistant_arch.py](living_assistant_arch.py) | Unified v2 `3,712 × 2` (`33.56M` links, `576` `fp64` High-Z) + Living Shell self-test | `python -u exp/living_assistant_arch.py --self-test` | `< 5 s` | [exp5_integrated_selftest.json](../runs/exp5_integrated_selftest.json) |
| [phase0_strong_baselines.py](phase0_strong_baselines.py) | Tuned 2L GRU (`8.1M` / `33.0M`) & 6L Transformer (`10.8M`) ceilings on TinyStories | `python -u exp/phase0_strong_baselines.py` | `10 min` | [phase0_strong_baselines.json](../runs/phase0_strong_baselines.json) |
| [phase1a_param_ablation.py](phase1a_param_ablation.py) | Negative control: Log-C + `4×` slow 1D + coupled `L1(G)=1.0` under Adam | `python -u exp/phase1a_param_ablation.py` | `25 min` | [phase1a_2048_s42.json](../runs/phase1a_2048_s42.json) |
| [exp1_core_ablations.py](exp1_core_ablations.py) | Log-C clean, Muon2D negative, Parallel 2-Organ (`~8M` & `~31M` BF16), Flat `4096` BF16 | `python -u exp/exp1_core_ablations.py --mode parallel_2organ --passes 3 --seed 42` *(modes: `logcap_splitlr`, `muon_2048`, `parallel_2organ`, `flat_4096_bf16`, `parallel_2organ_33m`)* | `23–40 min` each | [exp1_parallel_2organ_s42.json](../runs/exp1_parallel_2organ_s42.json), [exp1_parallel_2organ_33m_s42.json](../runs/exp1_parallel_2organ_33m_s42.json), [exp1_logcap_splitlr_s42.json](../runs/exp1_logcap_splitlr_s42.json), [exp1_muon_2048_s42.json](../runs/exp1_muon_2048_s42.json), [exp1_flat_4096_bf16_s42.json](../runs/exp1_flat_4096_bf16_s42.json) |
| [exp2_living_shell.py](exp2_living_shell.py) | 30 Hz Living Shell: 3 conflicting regimes (`A→B→C`), context-gated shunting, `v(t0)` replay, `Shadow-Val R²`, myelination, `4→8` Sleep Gate & rollback | `python -u exp/exp2_living_shell.py` | `6 min` | [exp2_living_shell.json](../runs/exp2_living_shell.json) |
| [exp3_circuit_vision.py](exp3_circuit_vision.py) | Pure-circuit vision (zero CNN/ViT): Dual-tau Retina → V1 → V2 → Cortex (static shapes + 30 Hz moving video) | `python -u exp/exp3_circuit_vision.py` | `8 min` | [exp3_circuit_vision.json](../runs/exp3_circuit_vision.json) |
| [exp4_distillation_proof.py](exp4_distillation_proof.py) | Negative control: high-T (`T=2.0`) soft-KL distillation from 6L Transformer → `2,048` circuit | `python -u exp/exp4_distillation_proof.py` | `30 min` | [exp4_distillation_proof.json](../runs/exp4_distillation_proof.json) |
| [exp4b_joint_lang_mouse.py](exp4b_joint_lang_mouse.py) | Unified Language Cortex ↔ gated-rail bus ↔ Mouse Motor Organ (`512` nodes) | `python -u exp/exp4b_joint_lang_mouse.py` | `4 min` | [exp4b_joint_lang_mouse.json](../runs/exp4b_joint_lang_mouse.json) |
| [exp6_circuit_native_architectures.py](exp6_circuit_native_architectures.py) | **Core Champion Shootout:** decoupled sparse-prior, `gpn=2` CMOS, `gpn=4` Flash-ADC, High-Z 3-Organ, **`combo` (`1.261 bpc` @ 8.3M)** & **`combo_33m` (`1.203 bpc` @ 33.6M, `2.99 GB` VRAM)** | `python -u exp/exp6_circuit_native_architectures.py --mode combo_33m --bf16 --ckpt-seg 5 --passes 3 --seed 42` *(modes: `sparse_prior`, `cmos_multigate`, `highz_3organ`, `cmos_gpn4`, `combo`, `combo_33m`)* | `25–55 min` each | [exp6_combo_33m_s42.json](../runs/exp6_combo_33m_s42.json), [exp6_combo_s42.json](../runs/exp6_combo_s42.json), [exp6_cmos_multigate_s42.json](../runs/exp6_cmos_multigate_s42.json), [exp6_cmos_gpn4_s42.json](../runs/exp6_cmos_gpn4_s42.json), [exp6_highz_3organ_s42.json](../runs/exp6_highz_3organ_s42.json), [exp6_sparse_prior_s42.json](../runs/exp6_sparse_prior_s42.json) |
| [exp7_fp64_memory_1khz_dualstream.py](exp7_fp64_memory_1khz_dualstream.py) | Dedicated `fp64` High-Z memory drift/latency + true dual-thread/dual-CUDA-stream 30 Hz loop + `1 kHz → 30 Hz` zero-FFT wire organ | `python -u exp/exp7_fp64_memory_1khz_dualstream.py` | `3 min` | [exp7_physics_runtime.json](../runs/exp7_physics_runtime.json) |
| [exp8_real_fpga_living_loop.py](exp8_real_fpga_living_loop.py) | **Real Hardware:** ULX3S 85K FPGA (`COM5`) + Realtek `Line In` closed-loop living adaptation & `4→8` Sleep Gate | `python -u exp/exp8_real_fpga_living_loop.py` | `1 min` | [exp8_real_fpga_living_loop.json](../runs/exp8_real_fpga_living_loop.json) |
| [exp9_phase3_lfm3_distilled_core.py](exp9_phase3_lfm3_distilled_core.py) | Sequence-level LFM3-distilled Q&A + 2D mouse (`100%` unseen verbs) + post-freeze Living Shell growth | `python -u exp/exp9_phase3_lfm3_distilled_core.py --arch combo --steps 750 --seed 42` | `20 min` | [exp9_phase3_core.json](../runs/exp9_phase3_core.json), [lfm3_dialogue_mouse_corpus.json](../runs/lfm3_dialogue_mouse_corpus.json) |
| [exp10_subword_vs_char.py](exp10_subword_vs_char.py) | **Subword Breakthrough:** Lossless `V = 512` BPE + non-negative input rails + decoupled readout (`1.077–1.084 bpc`, `4→8` Δ `0.004`) | `python -u exp/exp10_subword_vs_char.py --vocab-size 512 --space-prefix --max-updates 2800 --seed 42` | `30–70 min` | [exp10_subword_V512_s42.json](../runs/exp10_subword_V512_s42.json), [exp10_subword_V512_gptbpe_s42.json](../runs/exp10_subword_V512_gptbpe_s42.json) |
| [exp11_long_horizon_memory.py](exp11_long_horizon_memory.py) | Needle-in-a-Haystack memory (`0 → 2,000` chars = `40 s`): `no_highz` vs `highz_fp64` long/short curriculum | `python -u exp/exp11_long_horizon_memory.py` | `25 min` | [exp11_long_horizon_memory.json](../runs/exp11_long_horizon_memory.json) |
| [exp12_desktop_vision_bridge.py](exp12_desktop_vision_bridge.py) | Frozen LFM3 vision tower → `CMOS + High-Z` circuit → 2D mouse click on 60 unseen desktop UI screenshots | `python -u exp/exp12_desktop_vision_bridge.py` | `1.5 min` | [exp12_desktop_vision_bridge.json](../runs/exp12_desktop_vision_bridge.json) |
| [exp13_thinking_time.py](exp13_thinking_time.py) | Circuit-native continuous-time "Thinking Time" (`K = 0..12` settling beats on 1/2/3-hop graph pointer chasing) | `python -u exp/exp13_thinking_time.py` | `1 min` | [exp13_thinking_time.json](../runs/exp13_thinking_time.json) |
