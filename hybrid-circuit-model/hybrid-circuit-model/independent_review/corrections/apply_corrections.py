"""Apply the corrections of 5 December 2026 to the public report, or check the report against them.

The report is reports/FINAL_CIRCUIT_ARCHITECTURE.md in the project folder. Its first published version is in the
repository's history at commit ff2ffb9 (4 December 2026, 11:31 pm), which is where this script reads it from, so
it needs git and must be run inside the repository.

usage:
  python -I -B apply_corrections.py --check
      writes nothing: says whether the report is exactly its first published version with the corrections below
  python -I -B apply_corrections.py --write
      writes the corrected report in place, and corrections.diff (every changed line, old and new) next to this
      script
  add "--repo <folder>" to either one if the current folder is not inside the repository

Every correction names the line of the first published report it applies to and is checked against that line's
text, so the script stops instead of guessing if that version is not the one it was written for.
The three other public pages that carried the same statements are handled by apply_page_corrections.py.
"""
import difflib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "ff2ffb9"
PAGE = "hybrid-circuit-model/hybrid-circuit-model/reports/FINAL_CIRCUIT_ARCHITECTURE.md"
if hasattr(sys.stdout, "reconfigure"):   # a console that cannot show every character must not stop the check
    sys.stdout.reconfigure(errors="backslashreplace")

# ("sub", line, old fragment, new fragment)   the fragment must occur exactly once in that line
# ("line", line, start of the old line, new line)
# ("after", line, [new lines])               inserted after that line of the published file
OPS = [
    # ------------------------------------------------------------------ correction notice under the title
    ("after", 1, [
        "",
        "> [!NOTE]",
        "> **Correction notice, 5 December 2026.** The first published version of this report (commits `2ea4a78` "
        "and `ff2ffb9`) made several statements that went beyond, or contradicted, the result files in `runs/`. "
        "They are corrected in this version, and every change is listed in section 6. The language scores in "
        "table 3.1 were checked against their result files and are unchanged. The check behind each correction is "
        "in the [independent review](../independent_review/README.md) (sections 2, 2b and 2c of its "
        "[verification report](../independent_review/reports/01_verification_2026-12-04.md)), and every changed "
        "line, old and new, is in [corrections.diff](../independent_review/corrections/corrections.diff).",
    ]),

    # ------------------------------------------------------------------ the summary box
    ("sub", 4, "**The Definitive Architectural Breakthrough:** The best architecture for the conductance-capacitor ODE",
     "**Summary (corrected 5 December 2026, see section 6):** The best-scoring architecture so far for the "
     "conductance-capacitor ODE"),
    ("sub", 6, "bpc`!).",
     "bpc`). Nearly all of that gain comes from the second gate: the same design without the High-Z organ scores "
     "`1.263` (table 3.1), and the `0.002` difference is far inside the `0.015` seed-to-seed spread of the locked "
     "runs. Single seed."),
    ("sub", 7, "smashed down to", "reached"),
    ("sub", 7, "zero LayerNorm, and zero Softmax attention**!",
     "zero LayerNorm, and zero Softmax attention** in this language model (the Exp 12 screen-pointing bridge in "
     "section 3.3 does use a LayerNorm and a softmax attention layer). For scale: the same-size GRU still scores "
     "better, `1.101` after `5.6 min` of training against the circuit's `1.203` after `54.7 min` (both 3 passes, "
     "one seed)."),
    ("line", 8, "> - **Verified Live Desktop & Real-Hardware Silicon:**",
     "> - **Runtime Speed & Hardware Link (what was measured):** An *untrained* network of the full size steps in "
     "**`1.79 ms` (`5.37%` of a 30 Hz frame)** using **`435.8 MiB` VRAM** (`2.7%` of an RTX 4080 SUPER). The High-Z "
     "capacitors have *computed* resting time constants of `65 s` median / `5.2 min` p99: that is how slowly they "
     "leak when idle, **not a tested memory span** (the one recall test is Exp 11 in section 3.3). A scheduling "
     "test ran **`0/150` dropped frames** while a background thread did practice updates on random data. The "
     "\"unseen mouse verbs\" result is `7` phrases that each contain a trained direction word. The PC exchanged "
     "**`708/708` frames** with the physical ULX3S 85K FPGA (`COM5`) over a real cable, but the closed-loop "
     "adaptation experiment **did not pass its own marks** (`\"passed\": false` in "
     "[exp8_real_fpga_living_loop.json](../runs/exp8_real_fpga_living_loop.json))."),

    # ------------------------------------------------------------------ section 1
    ("sub", 22, "while `gpn = 4` (`1.273`) confirmed **`gpn = 2` is the exact physical optimum** (balancing gate "
                "expressivity against capacitor state count).",
     "while `gpn = 4` scored `1.273`: `0.009` worse than two gates without the High-Z organ (`1.263`) and `0.012` "
     "worse than with it, each a single-seed comparison. Both differences are inside the `0.015` seed-to-seed "
     "spread of the locked `4,096`-node runs, so `gpn = 2` is the better-supported choice here, not a proven "
     "optimum."),
    ("sub", 26, "achieving **`65.0 s` median, `3.6 min` p90, and `5.2 min` p99** resting hold times!",
     "giving *computed* resting time constants (`tau = C / g_tot` with the circuit idle) of **`65.0 s` median, "
     "`3.6 min` p90, and `5.2 min` p99**. These say how slowly the capacitors leak when nothing is happening. They "
     "are **not a measured memory span**: no experiment in this repository stores information and reads it back "
     "after minutes. The one recall test (Exp 11, section 3.3) found `48%` exact recall with no gap and `9%` after "
     "`40 s`, in a small circuit built for that test."),
    ("sub", 27, "for only **`0.358 ms` (`1.07%` of a 30 Hz frame)**.",
     "for only **`0.358 ms` (`1.07%` of a 30 Hz frame)**. Note that the `88.2%` error is for `bf16` *state*, which "
     "the design does not use: in the same test plain `fp32` state stayed within `0.00052 V` of `fp64` over 10 min, "
     "so `fp64` is a safety margin, not a measured necessity."),
    ("sub", 35, "eliminating catastrophic forgetting while keeping the pretrained Core & myelinated skills bit-exact "
                "frozen (`SHA-256`).",
     "keeping the pretrained Core & myelinated skills bit-exact frozen (`SHA-256`). Frozen weights cannot be "
     "overwritten, by construction. Whether *behaviour* is preserved was measured only on a small toy control task "
     "(in exp2 the Regime B skill read `16%` worse after Regime C was added: RMSE `0.273 → 0.317`)."),

    # ------------------------------------------------------------------ section 2
    ("line", 39, "## 2. Final Working Architecture Diagram", "## 2. Target Architecture Diagram"),
    ("after", 39, [
        "",
        "> [!NOTE]",
        "> This diagram shows the intended design. Its parts were tested separately in the experiments of section 3; "
        "they have not been run together as one working system. "
        "[exp/living_assistant_arch.py](../exp/living_assistant_arch.py) is an untrained structural skeleton with no "
        "text, screen, mouse or board input/output wired in.",
    ]),
    ("sub", 51, "100% Clean / 98.4% Noisy", "simulated tones: 100% Clean / 98.4% Noisy"),
    ("sub", 57, "5.2 min p99 Hold", "5.2 min p99 resting tau, computed"),

    # ------------------------------------------------------------------ section 3, note and table 3.2
    ("sub", 118, "All experiments ran on `NVIDIA GeForce RTX 4080 SUPER` (16 GB VRAM) and real `ULX3S 85K FPGA (COM5)` "
                 "+ `Realtek Line In (48 kHz)`.",
     "All experiments ran on an `NVIDIA GeForce RTX 4080 SUPER` (16 GB VRAM); Exp C also used a real `ULX3S 85K FPGA "
     "(COM5)` + `Realtek Line In (48 kHz)`. Every result is from a single run (one seed) unless stated."),
    ("sub", 145, "`fp64` latency **`0.358 ms`** (`1.07%` of 30 Hz frame) | **PASS** |",
     "`fp64` latency **`0.358 ms`** (`1.07%` of 30 Hz frame). Plain `fp32` state stayed within `0.00052 V` of `fp64` "
     "over the same 10 min, so the `88.2%` error applies only to `bf16` state, which the design does not use | "
     "**PASS** |"),
    ("line", 146, "| **Exp B: Concurrent Dual CUDA Streams**",
     "| **Exp B: Concurrent Dual CUDA Streams** ([exp7_physics_runtime.json](../runs/exp7_physics_runtime.json)) | "
     "Scheduling test on an **untrained** network: Stream 1 steps the full `5,120`-node Core at `30 Hz` wall-clock "
     "while a background thread (Stream 2) runs BPTT updates **on random data** | **`0 / 150` dropped frames** "
     "(`p50 = 3.74 ms`, `p99 = 11.02 ms`) while the background thread completed **`86` updates (`17.2/s`)**; Core "
     "SHA-256 bit-exact. Nothing is learned in this test: it shows the GPU can do both jobs at once. In exp2, where "
     "an update does real learning, one update took `481 ms` and ran offline | **PASS** (scheduling only) |"),
    ("line", 147, "| **Exp B: Multi-Rate",
     "| **Exp B: Multi-Rate `1 kHz → 30 Hz` Wire Organ** ([exp7_physics_runtime.json](../runs/exp7_physics_runtime.json)) "
     "| `64`-node `1 kHz` (`dt = 1 ms`) organ classifying 4 **simulated** 1-wire sine tones (`18–155 Hz`, random "
     "phase/loudness) with **zero FFT**; no physical wire is involved in this test | Clean (`1 ms`): **`100.0%`**, "
     "Halved-step (`0.5 ms`): **`98.8%`**, Heavy noise (`sigma = 0.20`): **`98.4%`**. One `33`-step frame plus "
     "cortex took `17.2 ms` (`51.6%` of a 30 Hz frame) | **PASS** (simulation) |"),
    ("line", 148, "| **Exp C: REAL ULX3S",
     "| **Exp C: REAL ULX3S 85K FPGA + `Line In` Closed-Loop** "
     "([exp8_real_fpga_living_loop.json](../runs/exp8_real_fpga_living_loop.json)) | Frozen Core + Living Shell "
     "driving the real ULX3S DAC (`COM5`) → copper cable → PC Realtek `Line In` (`48 kHz`, `80 dB` SNR). The "
     "Regime B shift (`L↔R` swap + `0.72×` gain on one channel) is **applied in software** by the PC program; no "
     "wire was changed | Hardware link: **`708 / 708` (`100.0%`) FPGA frames**, `0.0e+00 V` birth, bit-exact Core, "
     "`4→8` Sleep Gate MAE **`0.00112`** (pass), Regime A preserved (`0.0796 → 0.0683`). Regime B error cut "
     "**`-44.2%`** (`0.2947 → 0.1645`); the script's pass mark is `>= 50%`. **The growth detector did not work in "
     "the saved run:** Shadow-Val `R²` was `0.0431` for hardware noise and `0.0278` for the real Regime B shift, "
     "and it triggered on neither (it should trigger on B only). The `-0.3415` / `+0.4820` values in the first "
     "version of this report are not in the result file. The adaptation was computed on the PC from recorded "
     "transitions, between two board sessions | **NOT PASSED** (`\"passed\": false` in the result file; the "
     "hardware link itself worked) |"),
    ("line", 149, "| **Exp D: Living Shell",
     "| **Exp D: Living Shell 3-Regime Lifecycle** ([exp2_living_shell.json](../runs/exp2_living_shell.json)) | "
     "Growth across Regimes `A → B → C` on a small toy control task, stateful `v(t0)` replay, noise rejection, "
     "`4→8` Sleep Gate & rollback | `0.0 V` birth; Core & Organ #0 bit-exact; Noise `R² = -0.024` (`False`) vs B "
     "`+0.765` (`True`) & C `+0.122` (`True`); stateful `v(t0)` beats cold `v=0` **`2.6×`** (`0.167` vs `0.436`); "
     "Organ #0 `4→8` MAE **`0.0138`**, Organ #1 **`0.0051`**; bad adapter (`A_delta = +2.028`) caught & rolled back "
     "bit-exact. **The Sleep Gate failed for both organs** (`\"passed\": false` twice): its 2-second hold check "
     "read `0.411 V` drift against a `0.05 V` limit, the identical value both times. Organ #0 was frozen anyway "
     "(the script does not check the gate before freezing it); Organ #1 was left plastic. After Regime C was "
     "added, Regime B error rose `0.273 → 0.317` (`+16%`) | **9/10 CHECKS PASSED** (`n_checks_passed: 9`; failed: "
     "`sleep_gate_passes_organ0_and_organ1`) |"),
    ("line", 150, "| **Exp E: Local LFM3-Distilled",
     "| **Exp E: Local LFM3-Distilled Dialogue + Mouse + Post-Freeze Growth** "
     "([exp9_phase3_core.json](../runs/exp9_phase3_core.json)) | `combo` Core (`1,856 × 2`) trained on `126` "
     "examples (`48` Q&A pairs written by local `LFM3-Omni-2B` + `78` mouse-command examples), then frozen and "
     "taught an inverted mouse mode | Training Q&A recited exactly: **`100.0%`**. **Held-out questions: `0 / 6` "
     "answered correctly** (e.g. \"What is three plus two?\" → \"A cat meows.\"; see `heldout_qa_samples` in the "
     "file). \"Unseen mouse verbs\" (`pull`, `bring`, `stop here`): `7/7` text & `7/7` motor at 4-step and 8-step, "
     "but every test phrase contains a direction word seen in training, and the motor output is one of five fixed "
     "direction vectors (no screen, pointer or target). Post-freeze growth: Core bit-exact (`True`), training "
     "dialogue `100.0%` preserved, new inverted mode `4/4`, old normal mode `4/4`. An earlier joint run "
     "([exp4b_joint_lang_mouse.json](../runs/exp4b_joint_lang_mouse.json)) scored `80%` text / `80%` motor on "
     "unseen verbs at 4-step and `80%` / `60%` at 8-step: `\"passed\": false` | **PASS on trained items only** (no "
     "generalisation shown) |"),
    ("line", 151, "| **Track 3: Pure-Circuit",
     "| **Track 3: Pure-Circuit Continuous Vision** ([exp3_circuit_vision.json](../runs/exp3_circuit_vision.json)) "
     "| Zero-CNN/ViT `Dual-Tau Retina → Stamped V1 → Stamped V2 → Cortex` on `16×16`-pixel pictures: static single "
     "shapes & `30 Hz` moving video | Static pictures: `(x, y)` RMSE **`0.043` clean / `0.041` noisy** (`4→8` MAE "
     "`0.0013`), 4-way shape accuracy **`66.0%` clean / `64.7%` noisy**. Moving video: position RMSE `0.241`, "
     "**worse than the centre-of-brightness baseline (`0.228`)**; velocity **`R² = 0.619`** without "
     "frame-stacking. Both tasks `\"passed\": false` | **NOT PASSED** (`\"all_passed\": false`). Position on a "
     "moving target does not beat the simplest baseline; use a visual-token bridge for UI text |"),
    ("line", 152, "| **Exp F: v2 Unified",
     "| **Exp F: v2 Unified Reference Self-Test** "
     "([exp5_integrated_selftest.json](../runs/exp5_integrated_selftest.json)) | Structure and speed of the "
     "full-size design, **untrained (random weights)**: `3,712 × 2` (`33.56M` links, `576` `fp64` High-Z nodes) + "
     "Living Shell + 4 static dormant stem organs | Live 30 Hz step **`1.79 ms` (`5.37%` frame)**, **`435.8 MiB` "
     "VRAM (`2.7%` of 4080 SUPER)**, `0.0e+00 V` birth, `fp64` High-Z state verified, `recruit → rollback → recruit "
     "→ freeze` state transitions all pass. No language, memory or learned behaviour is tested here, and the "
     "script has no text, screen, mouse or board I/O | **PASS** (structure & speed only) |"),

    # ------------------------------------------------------------------ table 3.3
    ("line", 154, "### 3.3 High-ROI Modal",
     "### 3.3 Later Experiments (Exp 10 – Exp 13): single seed, small scale"),
    ("sub", 156, "Strategic Impact", "What It Does and Does Not Show"),
    ("line", 158, "| **Exp 10:",
     "| **Exp 10: Compact Lossless Subword BPE (`V = 512`)** "
     "([exp10_subword_V512_s42.json](../runs/exp10_subword_V512_s42.json), "
     "[exp10_subword_V512_gptbpe_s42.json](../runs/exp10_subword_V512_gptbpe_s42.json)) | Pure non-negative token "
     "conductance input rails + `CMOS (gpn=2) + High-Z` + decoupled fast readout capacitors (`10.7M` links) on "
     "locked 19.4 MB TinyStories | `1.535 chars/tok`: **`1.144 bpc`** at 3 passes (`20.8 min`), **`1.077 bpc`** "
     "after `4.64` passes (`4,326` upd, `4→8` Δ `0.007`). `2.694 chars/tok` (full-phrase BPE): **`1.168 bpc`** at "
     "3 passes, **`1.084 bpc`** after `5.39` passes (`2,800` upd, `2/4/6/8`-step `1.090/1.084/1.087/1.089`, `4→8` "
     "Δ `0.004 bpc`) | **A real gain over character input, not yet a win over the baselines.** At equal data "
     "(3 passes) the subword circuit (`1.144` / `1.168`) is behind both GRUs (`1.122` @ 8M, `1.101` @ 33M) and the "
     "Transformer (`1.068`), which were all trained for 3 passes; it passes the GRUs only with `1.5–1.8×` more "
     "passes. Against the character-level circuit of similar size it improves `1.261 → 1.144` at 3 passes, with "
     "the caveat that window length, I/O design and steps per character changed in the same run. `4→8` drift is "
     "small in both runs (`0.007` and `0.004 bpc`). The `~2.7×` compute multiplier is tokens-per-character arithmetic and "
     "was not measured as wall-clock speed. One seed |"),
    ("line", 159, "| **Exp 11:",
     "| **Exp 11: Long-Horizon Needle-in-a-Haystack Memory** "
     "([exp11_long_horizon_memory.json](../runs/exp11_long_horizon_memory.json)) | 64-key recall (`1.56%` chance) "
     "across `0 → 2,000` real TinyStories distractor chars (`0 s → 40 s`) in a `384`-node test circuit: "
     "`no_highz_long` vs `highz_fp64_long` (both practised gaps up to `220`) vs `highz_fp64_short_bptt` (practised "
     "gaps `<= 25`). `64` trials per gap, one seed, no pass mark | Exact recall at `0 / 40 / 100 / 300 / 600 / "
     "1,200 / 2,000` chars. `highz_fp64_short_bptt`: **`48.4% / 26.6% / 18.8% / 14.1% / 17.2% / 6.2% / 9.4%`** (at "
     "`2,000` chars that is 6 of 64 right; animal `34.4%`, colour `18.8%`). `highz_fp64_long`: `9.4% / 4.7% / 9.4% "
     "/ 1.6% / 7.8% / 6.2% / 6.2%`. `no_highz_long`: `1.6% / 1.6% / 3.1% / 3.1% / 6.2% / 1.6% / 0.0%` (chance "
     "level) | **A weak but real effect:** the short-practice High-Z circuit recalls above chance well beyond the "
     "gaps it practised, so something is held through 12–40 s of distraction. **Not shown:** minutes of working "
     "memory (recall is under 50% even with no gap), or that the High-Z organ is the cause (there is no "
     "short-practice run without it). **The curriculum result is negative:** the variant that practised short "
     "gaps first and then long ones (`highz_fp64_long`) did worse than short-only practice at six of the seven "
     "gaps and equal at the other (`1,200` chars), and a short final long-window stage was never run |"),
    ("line", 160, "| **Exp 12:",
     "| **Exp 12: Desktop UI Vision Bridge** "
     "([exp12_desktop_vision_bridge.json](../runs/exp12_desktop_vision_bridge.json)) | Frozen `LFM3-Omni-2B` vision "
     "tower (`8×8` spatial patches, `0` trainable vision params) → **trainable LayerNorm + Linear projection + "
     "softmax attention over the 64 patches** (trained with a direct patch-classification loss; the circuit reads "
     "the typed command and its state forms the attention query; patch coordinates are wired to the two output "
     "capacitors at initialisation) → 2D cursor `(x, y)`. Tested on 60 held-out **synthetic** `256×256` windows "
     "with 4 buttons drawn from 6 labels (`240` queries) | Held-out windows. Seen verbs: **`88.8%` button hit** "
     "(`xy_rmse = 0.0476`); unseen verbs (`press`, `tap`, `hit`): **`84.2%`** (`xy_rmse = 0.0675`); a hit counts "
     "within a box `15%` larger than the button; `4→8` MAE **`0.00007`**; LFM3 vision **`13.2 ms`** + circuit "
     "**`13.5 ms`** | **A first step on the \"LFM3 sees, circuit moves\" route**, on very simple synthetic windows. "
     "The reading is done by LFM3 and the locating by a standard softmax attention layer, so this is **not** a "
     "pure-circuit vision result, and it has not been tried on real screenshots. Unseen verbs change little "
     "because the button's name, not the verb, decides the answer |"),
    ("line", 161, "| **Exp 13:",
     "| **Exp 13: Circuit-Native \"Thinking Time\"** ([exp13_thinking_time.json](../runs/exp13_thinking_time.json)) "
     "| `1/2/3`-hop pointer chasing on 4-node permutations (`25%` chance), read out after `K = 0..12` extra "
     "settling beats (`0 ms → 240 ms`) on the same trained weights. **The puzzle stays on the inputs during every "
     "beat** (the script's docstring and the JSON's `task` field say \"silent\" and \"6-node\"; the code holds the "
     "input on and uses 4 nodes). Only `288` distinct puzzles exist and all are seen many times in training; the "
     "loss is applied at beats 6–8 only | **1-hop:** `78.5% (0ms) → 98.4% (20ms) → 100.0% (40ms)`; **2-hop:** "
     "`68.5% → 79.4% → 100.0%`; **3-hop:** `71.2% → 92.0% → 96.6% → 100.0% (80ms)`, holding `100.0%` to `240 ms` "
     "with `100.0%` `4→8` step agreement | **What it shows:** a circuit trained to answer at beats 6–8 needs 2–3 "
     "beats (`40–60 ms`) for its output to settle while the input is held. **Not shown:** that deeper puzzles need "
     "more time (3-hop is ahead of 2-hop at 0 and 1 beats), reasoning on unseen puzzles (every test puzzle was "
     "practised), or thinking with the input removed. *(v1 note: un-curriculumed reverse-order ASCII mod-10 "
     "arithmetic stalled at `10%`.)* |"),

    # ------------------------------------------------------------------ section 5
    ("line", 196, "## 5. Final Modal H100 Pretraining Blueprint",
     "## 5. Proposed Modal H100 Pretraining Plan (`V = 512` Subword CMOS + High-Z Core): not yet tested"),
    ("line", 198, "With **Exp 10",
     "**Status: a proposal, not a tested recipe.** It builds on **Exp 10** (subword input: a real gain over "
     "character input, still behind the GRU and Transformer baselines at equal data), **Exp 11** (where "
     "short-then-long practice did *worse* than short-only practice, and a final long stage was not tried), "
     "**Exp 12** (LFM3 vision plus a softmax attention layer, on synthetic 4-button windows), and "
     "**`ckpt_seg = 5`** (`2.99 GB` training VRAM, measured). The `~2.7×` \"more English per dollar\" figure is "
     "tokens-per-character arithmetic relative to the original `V = 64` estimate, not a measured saving:"),
    ("sub", 202, "so High-Z write gates sharpen distractor isolation.",
     "so High-Z write gates sharpen distractor isolation. **Untested:** the only short-then-long run so far "
     "(Exp 11, `highz_fp64_long`) did worse than short-only practice."),
    ("sub", 203, "(`88.8%` seen / `84.2%` zero-shot unseen UI button clicking).",
     "(`88.8%` / `84.2%` button hits on synthetic 4-button windows; this bridge includes a LayerNorm and a softmax "
     "attention layer)."),
    ("sub", 204, "Subword Multiplier):**", "Subword Multiplier; estimates, not measurements):**"),
    ("sub", 206, "Tier 2 Recommended Foundational Assistant (", "Tier 2 ("),
    ("after", 207, [
        "- **What is not known:** every language run in this report used the same `19.4 MB` TinyStories file (about 19 "
        "million characters). No training text of the `150M–1.5B` characters these tiers assume has been prepared or "
        "tried in this repository, and no experiment has measured "
        "whether this design keeps improving with more text, so the capability of each tier is unknown. For scale, "
        "the `33.56M`-link champion (3 passes of that file) trained on the local RTX 4080 SUPER in `54.7 min`.",
        "",
        "---",
        "",
        "## 6. Corrections Made on 5 December 2026",
        "",
        "Each item says what the first published version stated and what the result file shows.",
        "",
        "1. **Top summary, third bullet.** Was: \"Verified Live Desktop & Real-Hardware Silicon\", with a "
        "\"`5.2 min` p99 hold\", \"`100%` zero-shot unseen mouse verbs\" and \"verified closed-loop living "
        "adaptation\" on the board. Now: says what each number measures, and that the board experiment did not pass "
        "(`runs/exp8_real_fpga_living_loop.json`: `\"passed\": false`).",
        "2. **High-Z \"hold times\" (section 1, item 2; diagram label).** The `65 s` / `3.6 min` / `5.2 min` figures "
        "are computed resting time constants, not measured recall. The only recall test is Exp 11.",
        "3. **`fp64` and the `88.2%` error (section 1, item 2; Exp B row).** The error belongs to `bf16` state, which "
        "the design does not use; `fp32` was within `0.00052 V` of `fp64` over 10 minutes "
        "(`runs/exp7_physics_runtime.json`).",
        "4. **\"`gpn = 2` is the exact physical optimum\" (section 1, item 1).** Single-seed comparisons with "
        "differences of `0.009` and `0.012`, inside the `0.015` seed-to-seed spread.",
        "5. **First summary bullet.** Added that the High-Z organ adds `0.002` on top of the two-gate design "
        "(`1.263 → 1.261`); the gain comes from the second gate.",
        "6. **Second summary bullet.** Added that the same-size GRU still scores better (`1.101` against `1.203`), "
        "and that \"zero LayerNorm, zero Softmax attention\" describes the language model, not the Exp 12 bridge.",
        "7. **\"Zero forgetting\" (section 1, item 5).** Frozen weights cannot change, by construction. Behaviour was "
        "measured only on a small toy task, where one earlier skill read `16%` worse afterwards "
        "(`runs/exp2_living_shell.json`).",
        "8. **Section 2 heading.** \"Final Working Architecture\" became \"Target Architecture\": the parts have not "
        "been run together as one system.",
        "9. **Exp B, dual CUDA streams.** The `17.2` updates per second were practice updates on random data with an "
        "untrained network.",
        "10. **Exp B, `1 kHz` wire organ.** Simulated tones, no physical wire; one frame took `17.2 ms` (`51.6%` of "
        "a 30 Hz frame).",
        "11. **Exp C, real ULX3S loop.** Was: \"PROVEN ON REAL SILICON\", with Shadow-Val `R²` of `-0.3415` (noise) "
        "and `+0.4820` (Regime B). The result file records `0.0431` and `0.0278`, no trigger on either, a `44.2%` "
        "error cut against a `50%` pass mark, and `\"passed\": false`. The Regime B \"rewiring\" is done in "
        "software.",
        "12. **Exp D, living shell.** Was: \"10/10 INVARIANTS PROVEN\". The file records 9 of 10: the Sleep Gate "
        "failed for both organs (`0.411 V` hold drift against a `0.05 V` limit).",
        "13. **Exp E, LFM3-distilled dialogue and mouse.** Added the held-out result from the same file (`0 / 6` "
        "questions right), what the mouse test consists of, and the earlier failed run "
        "(`runs/exp4b_joint_lang_mouse.json`).",
        "14. **Track 3, vision.** Added that position on the moving target was worse than the centre-of-brightness "
        "baseline (`0.241` against `0.228`) and that the file records `\"all_passed\": false`.",
        "15. **Exp F, self-test.** Added that the network is untrained and that only structure and speed are tested.",
        "16. **Exp 10, subword input.** Was: \"BEATS BOTH tuned 2-layer GRUs\". At equal data (3 passes) it is behind "
        "both; the lower scores come after `4.64` and `5.39` passes.",
        "17. **Exp 11, long-horizon memory.** Added the omitted figures (`48.4%` with no gap, `6.2%` at 1,200 "
        "characters), the result of the long-practice variant (worse than short-only), and that the \"curriculum "
        "rule\" is not supported by this file.",
        "18. **Exp 12, vision bridge.** Added the LayerNorm, linear projection and softmax attention layer between "
        "LFM3 and the circuit, the synthetic test windows and the enlarged hit box. \"100% pure circuit\" removed.",
        "19. **Exp 13, thinking time.** The puzzle input stays on during the \"thinking\" beats, all 288 puzzles are "
        "seen in training, and 3-hop puzzles are ahead of 2-hop ones at the earliest beats. \"Unique circuit "
        "superpower proven\" removed.",
        "20. **Section 5.** Renamed from \"Final ... Blueprint\" to a proposal, with what is and is not tested, and a "
        "note that no training text of the size the tiers assume has been prepared or tried yet.",
    ]),
]


def git(args, cwd):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8")


def main():
    args = sys.argv[1:]
    cwd = Path.cwd()
    if "--repo" in args:
        k = args.index("--repo")
        cwd = Path(args[k + 1])
        del args[k:k + 2]
    if args not in (["--check"], ["--write"]):
        sys.exit(__doc__)
    top = Path(git(["rev-parse", "--show-toplevel"], cwd).strip())
    page = top / PAGE
    raw = git(["show", f"{BASE}:{PAGE}"], top).replace("\r\n", "\n")
    old = raw.split("\n")
    trailing = raw.endswith("\n")
    if trailing:
        old = old[:-1]
    lines = list(old)
    inserts = {}
    for op in OPS:
        kind, n = op[0], op[1]
        i = n - 1
        if kind == "sub":
            _, _, frag, new = op
            count = lines[i].count(frag)
            if count != 1:
                sys.exit(f"line {n}: expected the fragment once, found it {count} times: {frag[:70]!r}")
            lines[i] = lines[i].replace(frag, new)
        elif kind == "line":
            _, _, start, new = op
            if not old[i].startswith(start):
                sys.exit(f"line {n}: does not start with {start!r}; it starts {old[i][:70]!r}")
            lines[i] = new
        elif kind == "after":
            inserts.setdefault(n, []).extend(op[2])
        else:
            sys.exit(f"unknown operation {kind}")
    out = []
    for i, text in enumerate(lines, start=1):
        out.append(text)
        out.extend(inserts.get(i, []))
    new_text = "\n".join(out) + ("\n" if trailing else "")
    changed = sum(1 for a, b in zip(old, lines) if a != b)
    added = sum(len(v) for v in inserts.values())
    print(f"{PAGE}: first published {len(old)} lines; lines changed: {changed}; lines added: {added}; "
          f"corrected: {len(out)} lines")
    # every table row must keep its number of columns
    for i, (a, b) in enumerate(zip(old, lines), start=1):
        if a.startswith("|") and a.count("|") != b.count("|"):
            print(f"  WARNING line {i}: column separators {a.count('|')} -> {b.count('|')}")
    if args == ["--check"]:
        have = page.read_text(encoding="utf-8")
        if have == new_text:
            print("  identical: the report is its first published version with exactly these corrections")
            return 0
        other = list(difflib.unified_diff(new_text.split("\n"), have.split("\n"), "first published + corrections",
                                          PAGE, n=0, lineterm=""))
        print("  DIFFERENT: the report is not its first published version with exactly these corrections")
        print("\n".join("    " + line[:200] for line in other[:12]))
        return 1
    page.write_text(new_text, encoding="utf-8", newline="\n")
    diff = list(difflib.unified_diff(old, out, f"{PAGE}  first published (commit {BASE})",
                                     f"{PAGE}  corrected (5 December 2026)", n=0, lineterm=""))
    (HERE / "corrections.diff").write_text("\n".join(diff) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {page} and {HERE / 'corrections.diff'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
