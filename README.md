# Hybrid Circuit AI

An open research project by **Bosonoo** (licensed under **GNU AGPL-3.0**) exploring a **hybrid virtual–physical analog circuit neural network** coupled to real hardware (a Lattice ECP5 FPGA board) and connected as a continuous-time sense, motor, and memory organ to a frozen multimodal language model.

> **Base Model Notice (Not Included):** No pretrained LLM weights or third-party model files are included in this repository. Local multimodal integration, tool calling, vision critique, identity checks, and held-state experiments were tested using **Liquid AI's `LFM3-Omni-2B`** (downloaded separately from [Hugging Face](https://huggingface.co/LiquidAI/LFM3-Omni-2B) under the LFM Open License v1.0) running fully offline with its base weights kept 100% frozen behind zero-initialized PyTorch forward hooks.
>
> **Companion Memory Repository:** The persistent latent-memory research spun out into its own dedicated repository: **[Bosonoo/held-state-memory](https://github.com/Bosonoo/held-state-memory)** (`88.6%` recall across **10 wiped sessions**, `97.1%` overwrite recall with `0%` stale bleed, and `91.4%` honest abstention inside a fixed **128 KB** state with zero transcripts).

---

## Live Real-Hardware Showcase

### 1. Reference-Guided Practicing Sumi-e Painter — *"Silent Ink Still Life"* (Zero Hardcoded Templates)
Given *any* reference artwork (`lfm3/references/ref_sumie_cat.png`), [style_artist.py](lfm3/style_artist.py) practices painting it **stroke-by-stroke from a blank canvas** (`79.9 s`, 22 calligraphic Catmull-Rom strokes, **zero hardcoded cat geometry**), aligns brushwork directly against `LFM3-Omni-2B`'s internal Vision Cortex embeddings (`get_image_features`), and then paints the practiced piece **live on the real ULX3S FPGA board (`COM5` → real DAC → real wires → Blue Line-In)**:

![Reference -> Practiced Brush Plan -> Live ULX3S Circuit Ink](lfm3/style_state/ref_sumie_cat/style_real_board_triptych.png)

| Stroke-by-Stroke Practice Progression | Live ULX3S Final Gallery Piece |
|---|---|
| ![Practice Progression](lfm3/style_state/ref_sumie_cat/practice_progression.png) | ![Silent Ink Still Life](lfm3/style_state/ref_sumie_cat/style_real_board_final.png) |

- **Practice (`79.9 s`, 22 strokes):** `97.7%` LFM3 Vision Cortex global similarity (`0.656` spatial), `97.0%` edge cosine, **`100%` blind `"cat"` recognition** (`+13.75` log-odds over 9 distractors).
- **Live ULX3S Hardware (`COM5`):** **`137.6 s`**, **`991 fps`**, **`205` commands**, **`110` online fast-weight updates** (starting from neutral `1.0` prior), **`6.54 px` mean tracking error**, **`93.8%` LFM3 Vision Cortex similarity**, caption-free blind recognition: **`"A cat"`** ([real_board_session.json](lfm3/style_state/ref_sumie_cat/real_board_session.json)).

### 2. Video Tutorial Follow-Along Studio (Audio ASR + Vision + Pencil / Ink / Eraser)
[tutorial_artist.py](lfm3/tutorial_artist.py) lets `LFM3-Omni-2B` **watch AND listen** (native audio ASR + vision) to a human drawing tutorial video, sketching erasable light-pencil construction guides (`PENCIL`), inking contours over them (`INK`), wiping the guides when the teacher says *"take my eraser"* (`ERASE_PENCIL` + self-correcting stroke eraser), and painting the final post-eraser cat **live on the real ULX3S board (`COM5`)**:

![Tutorial Follow-Along Progression: Pencil -> Ink -> Eraser -> Live ULX3S Ink](lfm3/tutorial_state/basic_cat_sitting/tutorial_real_board_showcase.png)

- **Follow-along:** 6 hand-free steps (`hand=0.000`), **9 pencil guides erased**, **16 ink strokes self-corrected**, `96.6%` vision similarity.
- **Live ULX3S Hardware (`COM5`):** **`159.6 s`**, **`976 fps`**, **`256` commands**, **`162` online fast-weight updates**, **`6.83 px` mean error**, blind caption-free recognition on the finished hardware drawing: **`"A cat"` (`100.0%` class probability)** ([real_board_session.json](lfm3/tutorial_state/basic_cat_sitting/real_board_session.json)). *(Only AI-drawn snapshots are stored in this repo; source tutorial frames are gitignored.)*

### 3. Visually-Closed 2-Stage Guided Sumi-e Cat — *"The Cat Who Smiled Through the Wire"*
Drawn live on the real **ULX3S FPGA** board using the online-adaptive stroke hand ([stroke_hand.py](hybrid-circuit-model/hybrid-circuit-model/hil/stroke_hand.py)), directed and visually aligned in two closed-loop stages by `LFM3-Omni-2B` ([cat_artist.py](lfm3/cat_artist.py)):

| Final Gallery Render (Real ULX3S Wires) | Planned Curves vs. Real Physical Wires |
|---|---|
| ![The Cat Who Smiled Through the Wire](lfm3/artist_state/cat_real_board_final.png) | ![Diagnostic Overlay](lfm3/artist_state/cat_real_board_diagnostic.png) |

- **213.0 s** total live hardware time (977–984 frames/s), **268 circuit commands**, **132 online fast-weight updates** ([hand_fast_weights_real.json](lfm3/artist_state/hand_fast_weights_real.json)).

---

## Core Idea & Design Rules

1. **Weights are conductances:** Every node obeys charge conservation $C_i \frac{dv_i}{dt} = \sum_j G_{ij}(t)(v_j - v_i) + I_{\mathrm{cmd},i}(t)$, where gated links behave like voltage-controlled transistors.
2. **Exact continuous-time state:** Steps are solved analytically via modal eigendecomposition with midpoint gate updates (step-invariant to `< 0.0004%`).
3. **Self-generated analog waves (`W1`):** Two 3-stage ring oscillators generate continuous pulses inside the circuit itself — Line 1 modulates **pulse duty** (~22 Hz, 28–53%), Line 2 modulates **pulse rate** (5.5–20 Hz), held cleanly by isolated capacitor memory nodes (`drift <= 0.66% / 10 s`).
4. **Hardware safety in silicon:** The ULX3S Verilog bridge ([bridge_top.v](hybrid-circuit-model/hybrid-circuit-model/fpga/bridge_top.v)) enforces a hard **2.64 V DAC cap** (code 12) and a **50 ms watchdog** that drops both lines to `0 V` if host frames stop.
5. **Non-destructive LLM integration:** New senses, motor heads, and side branches attach via forward hooks ([attach.py](lfm3/attach.py)) with all gates initialized to `0`, verified bit-exact across **208/208** fixed prompts against the stock model ([identity_check.py](lfm3/identity_check.py)).

---

## Current Milestones & Status

| Milestone | Status | Summary |
|---|---|---|
| **M1–M2: Exact continuous circuit & 4 commands** | PASS | Exact modal step within 0.0004% of reference solver; 7/7 command & holding checks in simulation. |
| **W1: Self-oscillating wave circuit** | PASS | 14 nodes, 42 links (`runs/w1_final.npz`); 7/7 in sim; 99.8% / 99.9% pulse-edge match on real ULX3S via Line-In. |
| **M4: ULX3S ECP5-85F FPGA bridge** | PASS | 849 FFs, 968 LUTs, 121.8 MHz Fmax; 500/500 frames on COM5 + watchdog recovery. |
| **Drawing test & Board MCP server** | PASS | Real-board circle (1.3% closure gap) & square (87–92° corners); 10/10 spoken tool calls & 12/12 multi-turn chats with `LFM3-Omni-2B`. |
| **Zero-gate identity check** | PASS | 208/208 exact logits, tokens, and speech codes with side branch (Layer 14), motor head, and body-token door attached at zero. |
| **Ear test & Body sense** | PASS | Frozen audio encoder reads real lines at R² 0.986 / 0.948; trained 2-token body door answers live line questions at **100%** on held-out real sessions (99.6% unseen phrasings). |
| **Online-adaptive stroke hand + visual artist** | PASS | Multi-stroke curve following with online fast-weight adaptation (no `STEP_TABLE`) + 2-stage live visual closing on real ULX3S. |
| **Step 5: Cross-session held-state memory (`T1`–`T6`)** | **T1, T2, T3, T5, T6 PASS** | Spun out to **[Bosonoo/held-state-memory](https://github.com/Bosonoo/held-state-memory)**: V1 reached **99.0%** on T1/T5 (`107.6%` of full-transcript ceiling); V2 reached **82.9% / 85.7% / 88.6%** across **3 / 6 / 10 wiped sessions**, **97.1%** overwrite (`0%` stale bleed), and **91.4%** honest abstention inside a fixed **128 KB** state — wired atomically into **LFM3 Chat** ([memory_store.py](lfm3/memory_store.py), [app.py](lfm3/app.py)). |
| **Step 6: Native Layer-14 liquid circuit** | **PASS (prototype)** | Real differentiable 14-node W1 circuit + capacitor bank hooked natively into Layer 14 ([liquid_layer.py](lfm3/liquid_layer.py)): **30/30** bit-exact identity at `α = 0`; bias-free equilibrium-centered readout (`v - v_rest`) achieved **100% (24/24)** held-out proprioception (`0%` floor), **10/10** exact character-for-character text regression with `α = -0.141` open, **96% train / 70% strict held-out motor** (`10/10` exact direction, `0.0000` crosstalk), and **4/4** live 1 kHz real ULX3S wire shifts (`982 fps`, `+0.65` vs `+0.65 Hz`, `-0.30` vs `-0.31 Hz`). |
| **Template-free evolutionary & style-practicing artists** | **PASS** | Multi-view 10-way logit evolution ([evo_artist.py](lfm3/evo_artist.py)) evolved abstract gestural art live on ULX3S (`"Cat"`, `+12.58` log-odds); reference-guided practicing painter ([style_artist.py](lfm3/style_artist.py)) learns *any* artwork stroke-by-stroke from a blank canvas (`97.7%` LFM3 vision similarity) and executes live on ULX3S (`6.54 px` err, `93.8%` vision similarity, blind `"A cat"`). Raw zero-shot `(x,y)` JSON ([freehand_artist.py](lfm3/freehand_artist.py)) kept as an honest negative baseline. |
| **Hardware J2 ADC tie-in & Step 7 on-board training** | Planned | Solder J2 pin 14 (`GN14`/`GP14`) to close the 1 kHz real-current feedback loop (`hil/tie.py`) and train directly through physical loads/LEDs. |

---

## Repository Layout

```text
hybrid-circuit-model/hybrid-circuit-model/
  model/        Circuit physics (circuit.py), exact modal solver (update.py), W1 wave topology (wave.py)
  tasks/        Command pulse streams (streams.py) & wave feature scoring (waves.py)
  learn/        BPTT (backprop.py), local coupled learning (coupled.py), e-prop baselines (eprop.py)
  hil/          1 Mbaud protocol, ULX3S serial link, board simulator, Line-In tracker, MCP board server,
                and the online-adaptive continuous stroke hand (stroke_hand.py)
  fpga/         ULX3S ECP5-85F Verilog bridge (bridge_top.v, lib.v, tb_bridge.v, ulx3s_bridge.lpf)
  app/          Live browser drawing canvas (live.html, server.py, shapes.py)
  pico/         CircuitPython USB HID mouse bridge (code.py)
  tests/        Pass/fail verification scripts for M1, M2, W1, and gradients
  runs/         Compact trained circuit checkpoints (.npz) and JSON test reports

lfm3/           Multimodal LLM attachment & experiment harness (tested locally with LFM3-Omni-2B;
                base weights not included)
  lfm3_core.py       Offline local model loader & text/voice/vision wrapper
  attach.py          Zero-initialized forward hooks (Layer 14 side branch, motor head, spare-ID body door)
  identity_check.py  208-prompt bit-exact identity verification suite
  ear_test.py        Linear probes on frozen audio encoder over real board recordings
  body.py / body_train.py   Body-sense token encoder
  motor_train.py     Closed-loop motor head & DAgger experiments
  draw_probe.py      Visual drawing reasoning benchmark
  cat_artist.py      Iterative visual artist studio + 2-stage real-board closing loop
  evo_artist.py      Template-free multi-view 10-way logit evolutionary artist + ULX3S execution
  style_artist.py    Reference-guided stroke-by-stroke practicing painter + LFM3 Vision Cortex polish + ULX3S
  tutorial_artist.py Video tutorial follow-along studio (ASR + Vision + Pencil/Ink/Eraser + ULX3S)
  held_state.py      Cross-session held-state memory core (see also Bosonoo/held-state-memory)
  memory_store.py    Crash-proof versioned atomic state store wired into LFM3 Chat
  liquid_layer.py    Native Layer-14 differentiable W1 circuit branch + live ULX3S hardware streaming
  board_agent.py     MCP client loop connecting the LLM to hil/board_server.py
  app.py             Local voice + text desktop chat app with live board tools & held-state memory
  references/        Reference artwork inputs (e.g. ref_sumie_cat.png)
  artist_state/      Guided 2-stage real-board artwork & adapted fast weights
  evo_state/         Blank-slate evolved real-board artwork & metrics
  style_state/       Reference-guided practice progression, triptych, live ULX3S renders & fast weights
LICENSE              GNU Affero General Public License v3.0 (AGPL-3.0)
```

---

## Quick Start

### 1. Simulated Circuit Tests (No Hardware or GPU Needed)
Requires only Python 3 + `numpy` (and `matplotlib` for plots):

```bash
cd hybrid-circuit-model/hybrid-circuit-model
python tests/test_m1_continuity.py
python tests/test_w1_waves.py runs/w1_final.npz
python -m hil.draw --sim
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

### 3. Multimodal LLM Integration (Tested with `LFM3-Omni-2B`)
Download `LiquidAI/LFM3-Omni-2B` separately into `models/LFM3-Omni-2B/` (see [lfm3/requirements.lock.txt](lfm3/requirements.lock.txt) for tested PyTorch/Transformers versions; keep `transformers < 5.40` for checkpoint compatibility), then run:

```bash
cd lfm3
python test_lfm3.py
python identity_check.py --limit 5
python style_artist.py practice --ref references/ref_sumie_cat.png --strokes 28
python style_artist.py real --slug ref_sumie_cat --port COM5
```
