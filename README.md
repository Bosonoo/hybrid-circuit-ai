# Hybrid Circuit AI

An open research project by **Bosonoo** exploring a **hybrid virtual–physical analog circuit neural network** coupled to real hardware (a Lattice ECP5 FPGA board) and connected as a continuous-time sense, motor, and memory organ to a frozen multimodal language model.

> **Base Model Notice (Not Included):** No pretrained LLM weights or third-party model files are included in this repository. Local multimodal integration, tool calling, vision critique, identity checks, and held-state experiments were tested using **Liquid AI's `LFM3-Omni-2B`** (downloaded separately from [Hugging Face](https://huggingface.co/LiquidAI/LFM3-Omni-2B) under the LFM Open License v1.0) running fully offline with its base weights kept 100% frozen behind zero-initialized PyTorch forward hooks.

---

## Live Real-Hardware Showcase

### *"The Cat Who Smiled Through the Wire"*
Drawn live on the real **ULX3S FPGA** board (`W1` 14-node analog circuit → 1 kHz USB frames → 4-bit audio DAC → two real wires → PC Blue Line-In) using the online-adaptive stroke hand ([stroke_hand.py](hybrid-circuit-model/hybrid-circuit-model/hil/stroke_hand.py)) with zero hardcoded step lookup tables, directed and visually aligned in two closed-loop stages by `LFM3-Omni-2B` ([cat_artist.py](lfm3/cat_artist.py)):

| Final Gallery Render (Real ULX3S Wires) | Planned Curves vs. Real Physical Wires |
|---|---|
| ![The Cat Who Smiled Through the Wire](lfm3/artist_state/cat_real_board_final.png) | ![Diagnostic Overlay](lfm3/artist_state/cat_real_board_diagnostic.png) |

- **213.0 s** total live hardware time (977–984 frames/s), **268 circuit commands**, zero cursor teleportation.
- **132 online fast-weight updates** starting from a neutral `1.0` prior — automatically discovering the real board's asymmetric up/down step response live during drawing (saved atomically in [hand_fast_weights_real.json](lfm3/artist_state/hand_fast_weights_real.json)).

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
| **Step 5: Cross-session held-state memory (`T1` & `T5`)** | **T1 & T5 PASS** *(1,500 steps)* | Re-injecting 16 memory slots before the turn (`place=question`) reached **99.0%** recall on held-out unseen phrasings (`floor`: `0%`, `notes_16`: `49%`, `notes_32`: `41%`, full-transcript `ceiling`: `92%`, `held/ceiling = 107.6%`), wired with crash-proof atomic persistence into **LFM3 Chat** ([memory_store.py](lfm3/memory_store.py), [app.py](lfm3/app.py)). |
| **Step 6: Native Layer-14 liquid circuit** | **PASS (prototype)** | Real differentiable 14-node W1 circuit + capacitor bank hooked natively into Layer 14 ([liquid_layer.py](lfm3/liquid_layer.py)): **30/30** bit-exact identity at `α = 0`; bias-free equilibrium-centered readout (`v - v_rest`) achieved **100% (24/24)** held-out proprioception (`0%` floor), **10/10** exact character-for-character text regression with `α = -0.141` open, **96% train / 70% strict held-out motor** (`10/10` exact direction, `0.0000` crosstalk), and **4/4** live 1 kHz real ULX3S wire shifts (`982 fps`, `+0.65` vs `+0.65 Hz`, `-0.30` vs `-0.31 Hz`). |
| **Template-free vision-guided evolutionary artist** | **PASS (abstract gestural)** | Multi-view 10-way contrastive logit evolution ([evo_artist.py](lfm3/evo_artist.py)) evolved random blank-slate strokes over 160 gens (blocking ViT patch hacking) and drew live on the real ULX3S board (`976 fps`, `104.4 s`, `162 cmds`): blind recognition on the caption-free real-board ink image returned **`"Cat"`** (`+12.58` log-odds, `100%` class probability). Raw zero-shot `(x,y)` JSON ([freehand_artist.py](lfm3/freehand_artist.py)) failed cleanly and is kept as a negative baseline. |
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
  held_state.py      Cross-session held-state memory benchmark (T1)
  board_agent.py     MCP client loop connecting the LLM to hil/board_server.py
  app.py             Local voice + text desktop chat app with live board tools
  artist_state/      Saved real-board artwork, session metrics, and online-adapted fast weights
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
python cat_artist.py studio --rounds 2
python cat_artist.py real --port COM5 --browser
```
