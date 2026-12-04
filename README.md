# Hybrid Circuit AI

An open research project by **Bosonoo** (licensed under **GNU AGPL-3.0**) exploring a **hybrid virtual–physical analog circuit neural network** coupled to real hardware (a Lattice ECP5 FPGA board) and connected as a continuous-time sense, motor, and memory organ to a frozen multimodal language model.

> **Base Model Notice (Not Included):** No pretrained LLM weights or third-party model files are included in this repository. Local multimodal integration, tool calling, vision critique, identity checks, and held-state experiments were tested using **Liquid AI's `LFM3-Omni-2B`** (downloaded separately from [Hugging Face](https://huggingface.co/LiquidAI/LFM3-Omni-2B) under the LFM Open License v1.0) running fully offline with its base weights kept 100% frozen behind zero-initialized PyTorch forward hooks.
>
> **Reproducibility & Evidence Ledger:** Every number below links directly to its committed result file and is indexed in **[EVIDENCE.md](EVIDENCE.md)**. No-hardware circuit tests run automatically on every push via [GitHub Actions CI](.github/workflows/ci.yml).
>
> **Companion Memory Repository:** Persistent cross-session memory research lives in **[Bosonoo/held-state-memory](https://github.com/Bosonoo/held-state-memory)** (standalone repo with hardened 3-seed × 200-episode benchmarks, baselines, and 95% Wilson CIs — showing `98.5%` 6-session exact recall on seen values, alongside an honest open-vocabulary failure of `7.0%` on never-seen values and `39.5%` same-type distractor confusion).

---

## Live Real-Hardware Showcase

### 1. Reference-Guided Practicing Sumi-e Painter — *"Silent Ink Still Life"* (Zero Hardcoded Templates)
Given *any* reference artwork ([ref_sumie_cat.png](lfm3/references/ref_sumie_cat.png)), [style_artist.py](lfm3/style_artist.py) practices painting it **stroke-by-stroke from a blank canvas** (`79.9 s`, 22 calligraphic Catmull-Rom strokes, **zero hardcoded cat geometry**), polishes brushwork directly against `LFM3-Omni-2B`'s internal Vision Cortex embeddings (`get_image_features`), and paints the practiced piece **live on the real ULX3S FPGA board (`COM5` → real DAC → real wires → Blue Line-In)**:

![Reference -> Practiced Brush Plan -> Live ULX3S Circuit Ink](lfm3/style_state/ref_sumie_cat/style_real_board_triptych.png)

- **Practice ([practice_state.json](lfm3/style_state/ref_sumie_cat/practice_state.json)):** `79.9 s`, 22 strokes, `97.7%` LFM3 Vision Cortex global similarity (`0.656` spatial), `97.0%` edge cosine, `100%` 10-way blind `"cat"` (`+13.75` log-odds).
- **Live ULX3S Hardware ([real_board_session.json](lfm3/style_state/ref_sumie_cat/real_board_session.json)):** `137.6 s`, `991 fps`, `205` commands, `110` online fast-weight updates (from neutral `1.0` prior), `6.54 px` mean tracking error, `93.8%` global vision similarity; free caption `"A cat"`, while forced 10-way classification chose `"scribble"` (`60.8%`) due to real-wire wobble.

### 2. Video Tutorial Follow-Along Studio (Audio ASR + Vision + Pencil / Ink / Eraser)
[tutorial_artist.py](lfm3/tutorial_artist.py) lets `LFM3-Omni-2B` **watch AND listen** (native audio ASR + vision) to a human drawing tutorial video, sketching erasable light-pencil construction guides (`PENCIL`), inking contours over them (`INK`), wiping the guides when the teacher says *"take my eraser"* (`ERASE_PENCIL` + self-correcting stroke eraser), and painting the final post-eraser cat **live on the real ULX3S board (`COM5`)**:

![Tutorial Follow-Along Progression: Pencil -> Ink -> Eraser -> Live ULX3S Ink](lfm3/tutorial_state/basic_cat_sitting/tutorial_real_board_showcase.png)

- **Follow-along ([tutorial_state.json](lfm3/tutorial_state/basic_cat_sitting/tutorial_state.json)):** 6 hand-free steps (`hand=0.000`), `9` pencil guides erased, `16` ink strokes self-corrected, `96.6%` vision similarity.
- **Live ULX3S Hardware ([real_board_session.json](lfm3/tutorial_state/basic_cat_sitting/real_board_session.json)):** `159.6 s`, `976 fps`, `256` commands, `162` online fast-weight updates, `6.83 px` mean error, blind caption `"A cat"` and `100.0%` 10-way `"cat"` (`+13.55` log-odds). *(Source tutorial frames are gitignored; only AI-drawn canvases are committed.)*

### 3. Visually-Closed 2-Stage Guided Sumi-e Cat — *"The Cat Who Smiled Through the Wire"*
Drawn live on the real **ULX3S FPGA** board using the online-adaptive stroke hand ([stroke_hand.py](hybrid-circuit-model/hybrid-circuit-model/hil/stroke_hand.py)), visually aligned in two closed-loop stages by `LFM3-Omni-2B` ([cat_artist.py](lfm3/cat_artist.py)):

| Final Gallery Render (Real ULX3S Wires) | Planned Curves vs. Real Physical Wires |
|---|---|
| ![The Cat Who Smiled Through the Wire](lfm3/artist_state/cat_real_board_final.png) | ![Diagnostic Overlay](lfm3/artist_state/cat_real_board_diagnostic.png) |

- `213.0 s` live hardware time, `268` circuit commands, `132` online fast-weight updates ([real_board_session.json](lfm3/artist_state/real_board_session.json), [hand_fast_weights_real.json](lfm3/artist_state/hand_fast_weights_real.json)).

---

## Core Idea & Design Rules

1. **Weights are conductances:** Every node obeys charge conservation $C_i \frac{dv_i}{dt} = \sum_j G_{ij}(t)(v_j - v_i) + I_{\mathrm{cmd},i}(t)$, where gated links behave like voltage-controlled transistors.
2. **Exact continuous-time state:** Steps are solved analytically via modal eigendecomposition with midpoint gate updates (step-invariant to `0.00036%` in [m2_final_tests.json](hybrid-circuit-model/hybrid-circuit-model/runs/m2_final_tests.json)).
3. **Self-generated analog waves (`W1`):** Two 3-stage ring oscillators generate continuous pulses inside the circuit itself — Line 1 modulates **pulse duty**, Line 2 modulates **pulse rate**, held by isolated capacitor memory nodes (`drift <= 0.66% / 10 s` in [w1_final_tests.json](hybrid-circuit-model/hybrid-circuit-model/runs/w1_final_tests.json)).
4. **Hardware safety in silicon:** The ULX3S Verilog bridge ([bridge_top.v](hybrid-circuit-model/hybrid-circuit-model/fpga/bridge_top.v)) enforces a hard **2.64 V DAC cap** (code 12) and a **50 ms watchdog** that drops both lines to `0 V` if host frames stop.
5. **Non-destructive LLM integration:** New senses, motor heads, and side branches attach via forward hooks ([attach.py](lfm3/attach.py)) with all gates initialized to `0`, verified bit-exact across **208/208** fixed prompts against the stock model ([lfm3_identity_check_208.json](evidence/lfm3_identity_check_208.json)).

---

## Milestones & Verified Results

Full claim-by-claim table with exact commands: **[EVIDENCE.md](EVIDENCE.md)**.

| Milestone | Status | Summary & Committed Evidence |
|---|---|---|
| **M1–M2: Exact continuous circuit & 4 commands** | **PASS** *(CI)* | Exact modal step within `0.0001%` of DOP853; `7/7` command & holding checks on `m2_final.npz` ([m2_final_tests.json](hybrid-circuit-model/hybrid-circuit-model/runs/m2_final_tests.json)). |
| **W1: Self-oscillating wave circuit** | **PASS** *(CI + HW)* | `14` nodes, `42` links (`runs/w1_final.npz`); `7/7` in sim ([w1_final_tests.json](hybrid-circuit-model/hybrid-circuit-model/runs/w1_final_tests.json)); `99.8%` / `99.9%` pulse-edge match on real ULX3S via Line-In ([ulx3s_listen.json](evidence/ulx3s_listen.json)). |
| **M4: ULX3S ECP5-85F FPGA bridge** | **PASS** | `849` FFs, `872` LUT4s (`568` logic), `115.17 MHz` post-route Fmax ([fpga_build_summary.json](evidence/fpga_build_summary.json)); `500/500` frames on `COM5` + `50/50` after watchdog ([ulx3s_check_board.json](evidence/ulx3s_check_board.json)). |
| **Real-board drawing & MCP board tools** | **PASS** | Circle `1.33%` closure gap & square `86.9–92.0°` corners ([ulx3s_draw_shapes.json](evidence/ulx3s_draw_shapes.json)); `10/10` spoken tool calls ([lfm3_board_tools_test.json](evidence/lfm3_board_tools_test.json)) & `12/12` spoken multi-turn chats with `0` false claims ([lfm3_board_chats_test.json](evidence/lfm3_board_chats_test.json)). |
| **Zero-gate identity check** | **PASS** | `208/208` exact logits, tokens, and speech codes with side branch (Layer 14), motor head, and body door attached at zero ([lfm3_identity_check_208.json](evidence/lfm3_identity_check_208.json)). |
| **Ear test & 2-token body sense** | **PASS** | Frozen audio encoder reads real lines on held-out session `s3` at `R² = 0.9858` / `0.9476` ([lfm3_ear_test.json](evidence/lfm3_ear_test.json)); 2-token body door answers live line questions at `100.0%` (`275/275`) trained phrasings and `99.64%` (`274/275`) never-trained phrasing ([lfm3_body_test_s3.json](evidence/lfm3_body_test_s3.json)). |
| **Step 5: Cross-session held-state memory (`T1` & `T5`)** | **PASS** | 2-stage schedule (`600` steps @ `lr=5e-4` → resumed `+900` steps @ `lr=3e-4`, `1,500` cumulative): `99.0%` (`99/100` episodes over `16` held-out statement + `8` question templates) vs `92.0%` ceiling, `49.0%` `notes_16`, `41.0%` `notes_32`, `0.0%` floor ([step5_held_state_summary.json](lfm3/results/step5_held_state_summary.json), [episodes](evidence/step5_held_state_question_episodes.json)). Hardened multi-seed benchmarks live in **[Bosonoo/held-state-memory](https://github.com/Bosonoo/held-state-memory)**. |
| **Step 6: Native Layer-14 liquid circuit — Parity & Identity** | **PASS** | PyTorch `DifferentiableW1Circuit.step_exact` matches NumPy `exact_step` to **`9.204e-14 V`** (pass mark `< 1e-6 V`, [step6_liquid_parity.json](lfm3/results/step6_liquid_parity.json)); `30/30` bit-exact identity at `α = 0` with `5/5` positive control at `α = 0.05` ([step6_liquid_identity.json](lfm3/results/step6_liquid_identity.json)). |
| **Step 6: Native Layer-14 liquid circuit — Train & Real ULX3S** | **PARTIAL** | Training (`280 + 200` resumed = `480` cumulative steps): `100%` (`24/24`) proprioception (`0%` floor), `10/10` exact text regression (`α = -0.1406`), `96%` train / `70%` strict held-out motor ([step6_liquid_train.json](lfm3/results/step6_liquid_train.json)). **Real ULX3S (`COM5`, 1 kHz):** **`2/4` passed** the strict magnitude pass marks (`>= 1.5%` duty / `>= 0.5 Hz` rate; `all_real_commands_passed = false`), while **`4/4` moved the intended wire in the right direction** (`+1.81%`, `+0.66 Hz`, `-1.21%`, `-0.43 Hz`) closely matching simulation (`+2.73%`, `+0.65 Hz`, `-0.68%`, `-0.31 Hz`) ([step6_liquid_hardware.json](lfm3/results/step6_liquid_hardware.json)). |
| **Template-free artists on ULX3S** | **MIXED** | Raw zero-shot `(x,y)` JSON failed cleanly ([freehand_artist.py](lfm3/freehand_artist.py), kept negative result); multi-view 10-way logit evolution drew live on ULX3S (`"Cat"`, `+12.58` log-odds, [real_board_result.json](lfm3/evo_state/cat/real_board_result.json)); reference-guided painter ([real_board_session.json](lfm3/style_state/ref_sumie_cat/real_board_session.json)) & YouTube tutorial follow-along studio ([real_board_session.json](lfm3/tutorial_state/basic_cat_sitting/real_board_session.json)) shown above. |
| **Fast exact CPU block solver (`model/block_update.py`)** | **PASS** *(CI)* | Drop-in NumPy replacement for `exact_step` exploiting rail-only nodes + tiny coupled blocks: `8/8` checks (`5.2e-15 V` worst 1-step / `8.2e-12 V` free-run parity; `7/7` `W1` tests identical to `2.26e-12`); `2.0×` faster on 40-node Trial 1 (`0.53 ms`), `45.2×` at 100 nodes (`0.66 ms`), `1,831.9×` at 400 nodes (`0.85 ms`), `2.64 ms` at 1,600 nodes (`17,844` links) ([block_update_tests.json](hybrid-circuit-model/hybrid-circuit-model/runs/block_update_tests.json)). |
| **GPU dense gate-coupled circuit (`model/gpu_circuit.py`)** | **PASS** | Matrix-form exact conductance solver (`8/8` checks): `2.0e-15 V` 1-step / `4.8e-12 V` 3 s parity on W1 wave part, `1.1e-16 V` CPU/GPU parity, `9.6e-8` grad check; RTX 4080 SUPER `4,096` nodes / `33.6M` links in `0.56 ms` (fp32), `8,192` / `134M` in `1.01 ms` (fp16), `16,384` / `537M` in `3.48 ms` (fp16), and `0.40 s` / `1,482 MiB` per 100-step B=32 training update at `4,096` nodes ([gpu_circuit_tests.json](hybrid-circuit-model/hybrid-circuit-model/runs/gpu_circuit_tests.json)). |
| **Trial 1: Grown raw-tone sensory cluster around frozen `W1` (`grow/`)** | **PARTIAL** *(stopped at Run 5, seed 42)* | **Headline (Run 5):** clean far-enough `direction = 46.2%` (`37.9–46.2%` across 7 conditions, `right_way = 99.2%`), per-command shift `dM = {00: 16.7, 01: 4.9, 10: 29.5, 11: 45.7} mV` (fails `>= 20 mV` validity gate on `00`/`01` → `10/17` valid marks passed, `12/17` raw, vs `7/17` baseline; [grow_run5_locked_resonators_s42_eval.json](hybrid-circuit-model/hybrid-circuit-model/runs/grow_run5_locked_resonators_s42_eval.json)). Verified wins: bit-exact frozen `W1`, exact `W1` old-path holding (`0.66%` / `0.57%`), `0.04 mV` off-band & `50/60 Hz` hum rejection via 3-stage gated harmonic resonators, `0.30%` `DOP853` / `0.87%` halved-step parity. Stopped after Run 5 per [TRIAL1_TIGHTEN_BRIEF.md](hybrid-circuit-model/hybrid-circuit-model/grow/TRIAL1_TIGHTEN_BRIEF.md); next round freezes step-0 resonators & one-shots to train only the decision stage. |
| **Trial 2: Mixed-signal overlap & Shift+Tone (`grow/mixed_signal_trial2.py`)** | **PARTIAL** *(prototype)* | Part 2A orthogonal `(W, D)` + raw-tone overlap: `100.0%` both right-way, `88.9%` (`64/72`) both `>= 2%`, `100%` waves present. Part 2B `35`-node Shift+Tone (`25/110 Hz`): `7.74e-13 V` birth identity, `95.0–98.3%` direction (`100%` right-way) across gap/overlap + `σ=0.15` noise, `7/7` `W1` non-regression, while cross-line independence remained below `95%` (`65.8–80.8%`) ([mixed_signal_trial2_results.json](hybrid-circuit-model/hybrid-circuit-model/grow/mixed_signal_trial2_results.json)). |
| **Character-level language experiment (`lang/`, TinyStories)** | **PASS** *(4/4 locked marks, 3/3 seeds)* | Pure dense conductance circuit (`model/gpu_circuit.py`, `20 ms`/char current-in, max-voltage node out) trained on `TinyStories-valid.txt` (`19.4 MB`, 3 passes, mixed 2/4 exact steps/char). **Held-out bits/char (lower is better; letter-pair floor `3.334`):** pilot `2,048` nodes (`8.1M` links) **`1.381`** vs matched GRU ceiling `1.579` (`111.3%` gap closed); main `4,096` nodes (`33.0M` links) **`1.283 / 1.290 / 1.298`** across seeds `42 / 43 / 44` vs GRU ceiling `2.027 / 2.047 / 2.048` (`156.9–158.8%` gap closed; note main GRU reused pilot `lr=0.002` per locked protocol). *Added 5 December 2026:* the project's later, stronger baselines ([phase0_strong_baselines.json](hybrid-circuit-model/hybrid-circuit-model/runs/phase0_strong_baselines.json), 2-layer GRUs of the same sizes) score `1.122` (`8.1M`) and `1.101` (`33.0M`) and are ahead of the circuit at both sizes; measured against them the gap closed is `88.3%` (pilot) and `91.2–91.9%` (main). The locked pass marks were set against the locked ceilings and stand as recorded. Untrained 8-step check passed on all runs (`+0.088–0.103` vs `0.204–0.205` allowed at 4,096 nodes) ([lang_report.md](hybrid-circuit-model/hybrid-circuit-model/runs/lang_report.md), [lang_summary.json](hybrid-circuit-model/hybrid-circuit-model/runs/lang_summary.json)). |
| **Circuit-Native CMOS + High-Z Core & Living Shell (`exp/`, Exp 0–13)** | **MIXED** *(language scores hold; other claims corrected 5 Dec 2026)* | *Corrected on 5 December 2026: the first version of this row marked everything **PASS**, which several of the result files do not support. The check is in **[independent_review/](hybrid-circuit-model/hybrid-circuit-model/independent_review/README.md)**.* Complementary CMOS (`gates_per_node = 2`) + Parallel 3-Organ Core (Fast + Slow + dedicated `fp64` High-Z Memory) + outer Living Shell. **Holds, core scaling (`V = 64`, one seed each):** `8.30M` links **`1.261 bpc`** (beating locked `33.05M` flat), `33.56M` links **`1.203 bpc`** (`4→8` Δ `0.040`, `2.99 GB` train VRAM with `ckpt_seg=5`; reproduced from scratch in the review). The 2-layer GRU of the same size is still ahead (`1.101`). **Subword `V = 512` BPE (`10.7M` links):** `1.144` / `1.168 bpc` at the baselines' 3 passes, behind both 2-layer GRUs (`1.122` @ 8M, `1.101` @ 33M); **`1.077–1.084 bpc`** only after `4.6–5.4` passes (`4→8` Δ `0.004–0.007`). **Holds, as a speed measurement on an untrained network:** `1.79 ms` live step (`5.4%` of 30 Hz frame), `435.8 MiB` VRAM, `0/150` dropped frames while a background thread ran `17.2` practice updates/s on random data. **Holds, hardware link:** `708/708` frames exchanged with the real ULX3S FPGA + `Line In` (`4→8` MAE `0.00112`). **Does not hold as first stated:** the `65 s` median / `5.2 min` p99 High-Z "hold" is a computed resting time constant, not a tested memory span (the one recall test, Exp 11, scored `48%` with no gap and `9%` after `40 s`); the real-board closed-loop experiment did **not pass** (`"passed": false`: error cut `44.2%` against a `50%` mark, and the growth detector fired on neither the noise nor the real change); the Living Shell passed `9/10` checks (the Sleep Gate failed for both organs) and one earlier skill read `16%` worse after a new one was added, so "zero forgetting" is shown only for the frozen weights; the `1 kHz` wire organ (`100%` clean / `98.4%` noisy) was tested on simulated tones; "`100%` unseen mouse verbs" is `7` phrases that each contain a trained direction word, and the same model answered `0/6` held-out questions correctly; the `88.8%` / `84.2%` UI button hits are on synthetic 4-button windows, read by frozen LFM3 and located by a trained softmax attention layer; the `+31.4%` "thinking time" gain is on practised puzzles with the input held on. Row-by-row values in **[EVIDENCE.md](EVIDENCE.md)**; the corrected report is **[FINAL_CIRCUIT_ARCHITECTURE.md](hybrid-circuit-model/hybrid-circuit-model/reports/FINAL_CIRCUIT_ARCHITECTURE.md)**; methods, commands and negative results are in **[exp/README.md](hybrid-circuit-model/hybrid-circuit-model/exp/README.md)**. |
| **Hardware J2 ADC tie-in & Step 7 on-board training** | Planned | Solder J2 pin 14 (`GN14`/`GP14`) to close the 1 kHz real-current feedback loop (`hil/tie.py`) and train directly through physical loads/LEDs. |

---

## Quick Start

### 1. Simulated Circuit Tests (No Hardware or GPU Needed — Same Commands as CI)
```bash
cd hybrid-circuit-model/hybrid-circuit-model
python tests/test_m1_continuity.py
python tests/test_m1_split.py
python tests/test_m2_commands.py runs/m2_final.npz
python tests/test_w1_waves.py runs/w1_final.npz
python tests/test_gradients.py
python tests/test_block_update.py
```

### 2. ULX3S FPGA Bring-Up (Windows / OSS CAD Suite)
Hardware safety: use **US1** (never US2), do not install Zadig over the FTDI COM port, connect audio output only to PC **Blue LINE IN**, never drive ring 2 with a 3-contact plug, and remember GPIO/J2 pins are **not 5 V tolerant**.

```bat
cd hybrid-circuit-model\hybrid-circuit-model
run.bat sim
run.bat build
run.bat prog
run.bat check
run.bat listen
run.bat draw
```

### 3. Reproduce the Character-Level Language Experiment (`lang/`, CUDA GPU)
Requires PyTorch with CUDA (`~7 GB` VRAM for 4,096 nodes; ~4 hours total on an RTX 4080 SUPER, or `--passes 2` for ~3 hours). Full protocol and pass marks in [lang/README.md](hybrid-circuit-model/hybrid-circuit-model/lang/README.md) and [lang/RUN_HANDOFF.md](hybrid-circuit-model/hybrid-circuit-model/lang/RUN_HANDOFF.md).

```bash
cd hybrid-circuit-model/hybrid-circuit-model
python -I lang/run_all.py --status      # inspect committed results & verify code fingerprints
python -I lang/run_all.py --download    # downloads TinyStories-valid.txt outside the repo and runs unfinished stages
```
*(Trained `.pt` checkpoints for `pilot_circuit` (`103 MB`) and `main_circuit_s42 / s43 / s44` (`408 MB` each) are published in Release **[`v0.2-lang-tinystories`](https://github.com/Bosonoo/hybrid-circuit-ai/releases/tag/v0.2-lang-tinystories)**. Download them beside the repo with `gh release download v0.2-lang-tinystories --repo Bosonoo/hybrid-circuit-ai -D ../data/lang_runs`, or delete `runs/lang_*.json` on a fresh machine to re-run all 11 stages from scratch.)*

### 4. Multimodal LLM Integration (Tested Locally with `LFM3-Omni-2B`)
Download `LiquidAI/LFM3-Omni-2B` separately into `models/LFM3-Omni-2B/` (see [lfm3/requirements.lock.txt](lfm3/requirements.lock.txt); keep `transformers < 5.40`), then run:

```bash
cd lfm3
python liquid_layer.py parity
python liquid_layer.py hardware --port COM5
python style_artist.py practice --ref references/ref_sumie_cat.png --strokes 28
python tutorial_artist.py learn --video path/to/tutorial.mp4
```

### 5. Circuit-Native CMOS + High-Z Living Architecture (`exp/`, Exp 0–13)
Full research plan, physics guardrails, pitfalls, and exact reproduction commands for every experiment (`phase0` through `exp13`) live in **[exp/README.md](hybrid-circuit-model/hybrid-circuit-model/exp/README.md)** and **[reports/FINAL_CIRCUIT_ARCHITECTURE.md](hybrid-circuit-model/hybrid-circuit-model/reports/FINAL_CIRCUIT_ARCHITECTURE.md)**.

```bash
cd hybrid-circuit-model/hybrid-circuit-model
python -u exp/living_assistant_arch.py --self-test                                           # v2 CMOS+fp64 High-Z self-test (< 5 s)
python -u exp/exp6_circuit_native_architectures.py --mode combo_33m --bf16 --ckpt-seg 5      # 1.203 bpc V=64 champion (2.99 GB VRAM)
python -u exp/exp10_subword_vs_char.py --vocab-size 512 --space-prefix --max-updates 2800    # 1.084 bpc V=512 subword (4->8 d=0.004)
python -u exp/exp7_fp64_memory_1khz_dualstream.py                                            # fp64 High-Z + dual CUDA streams + 1 kHz wire
python -u exp/exp2_living_shell.py                                                           # 3-regime Living Shell + 4->8 Sleep Gate
python -u exp/exp8_real_fpga_living_loop.py                                                  # live ULX3S 85K FPGA + Line-In closed loop
```
