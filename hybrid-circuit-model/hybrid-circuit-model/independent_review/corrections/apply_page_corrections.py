"""Apply the corrections of 5 December 2026 to the three other public pages, or check the pages against them.

The pages are README.md and EVIDENCE.md in the repository's top folder, and exp/README.md in the project folder.
Their first published versions are in the repository's history at commit 595ad1d (5 December 2026, 12:53 am),
which is where this script reads them from, so it needs git and must be run inside the repository.

usage:
  python -I -B apply_page_corrections.py --check
      writes nothing: says whether each page is exactly its first published version with the corrections below
  python -I -B apply_page_corrections.py --write
      writes the three corrected pages in place, and other_pages.diff (every changed line, old and new) next to
      this script
  add "--repo <folder>" to either one if the current folder is not inside the repository

Every correction names the line of the first published page it applies to and is checked against that line's
text, so the script stops instead of guessing if those versions are not the ones it was written for.
The numbers in the new text are from the result files in runs/. The check of each one is in sections 2, 2b and 2c
of reports/01_verification_2026-12-04.md in this review folder.
"""
import difflib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "595ad1d"
PROJECT = "hybrid-circuit-model/hybrid-circuit-model"
REVIEW = f"{PROJECT}/independent_review/README.md"
if hasattr(sys.stdout, "reconfigure"):   # a console that cannot show every character must not stop the check
    sys.stdout.reconfigure(errors="backslashreplace")

# ("sub", line, old fragment, new fragment)       the fragment must occur exactly once in that line
# ("line", line, start of the old line, new line)
# ("cells", line, start of the old line, {n: new text})   replaces the n-th cell of a table row (counted from 1)
# ("after", line, [new lines])                    inserted after that line of the first published page
PAGES = {}

# ====================================================================================== the front page
PAGES["README.md"] = [
    ("sub", 72, "(`156.9–158.8%` gap closed; note main GRU reused pilot `lr=0.002` per locked protocol).",
     "(`156.9–158.8%` gap closed; note main GRU reused pilot `lr=0.002` per locked protocol). *Added 5 December "
     "2026:* the project's later, stronger baselines "
     f"([phase0_strong_baselines.json]({PROJECT}/runs/phase0_strong_baselines.json), 2-layer GRUs of the same "
     "sizes) score `1.122` (`8.1M`) and `1.101` (`33.0M`) and are ahead of the circuit at both sizes; measured "
     "against them the gap closed is `88.3%` (pilot) and `91.2–91.9%` (main). The locked pass marks were set "
     "against the locked ceilings and stand as recorded."),
    ("cells", 73, "| **Circuit-Native CMOS + High-Z Core & Living Shell (`exp/`, Exp 0–13)** | **PASS**", {
        2: "**MIXED** *(language scores hold; other claims corrected 5 Dec 2026)*",
        3: "*Corrected on 5 December 2026: the first version of this row marked everything **PASS**, which several "
           f"of the result files do not support. The check is in **[independent_review/]({REVIEW})**.* "
           "Complementary CMOS (`gates_per_node = 2`) + Parallel 3-Organ Core (Fast + Slow + dedicated `fp64` "
           "High-Z Memory) + outer Living Shell. **Holds, core scaling (`V = 64`, one seed each):** `8.30M` links "
           "**`1.261 bpc`** (beating locked `33.05M` flat), `33.56M` links **`1.203 bpc`** (`4→8` Δ `0.040`, "
           "`2.99 GB` train VRAM with `ckpt_seg=5`; reproduced from scratch in the review). The 2-layer GRU of the "
           "same size is still ahead (`1.101`). **Subword `V = 512` BPE (`10.7M` links):** `1.144` / `1.168 bpc` "
           "at the baselines' 3 passes, behind both 2-layer GRUs (`1.122` @ 8M, `1.101` @ 33M); "
           "**`1.077–1.084 bpc`** only after `4.6–5.4` passes (`4→8` Δ `0.004–0.007`). **Holds, as a speed "
           "measurement on an untrained network:** `1.79 ms` live step (`5.4%` of 30 Hz frame), `435.8 MiB` VRAM, "
           "`0/150` dropped frames while a background thread ran `17.2` practice updates/s on random data. "
           "**Holds, hardware link:** `708/708` frames exchanged with the real ULX3S FPGA + `Line In` (`4→8` MAE "
           "`0.00112`). **Does not hold as first stated:** the `65 s` median / `5.2 min` p99 High-Z \"hold\" is a "
           "computed resting time constant, not a tested memory span (the one recall test, Exp 11, scored `48%` "
           "with no gap and `9%` after `40 s`); the real-board closed-loop experiment did **not pass** "
           "(`\"passed\": false`: error cut `44.2%` against a `50%` mark, and the growth detector fired on neither "
           "the noise nor the real change); the Living Shell passed `9/10` checks (the Sleep Gate failed for both "
           "organs) and one earlier skill read `16%` worse after a new one was added, so \"zero forgetting\" is "
           "shown only for the frozen weights; the `1 kHz` wire organ (`100%` clean / `98.4%` noisy) was tested on "
           "simulated tones; \"`100%` unseen mouse verbs\" is `7` phrases that each contain a trained direction "
           "word, and the same model answered `0/6` held-out questions correctly; the `88.8%` / `84.2%` UI button "
           "hits are on synthetic 4-button windows, read by frozen LFM3 and located by a trained softmax attention "
           "layer; the `+31.4%` \"thinking time\" gain is on practised puzzles with the input held on. Row-by-row "
           "values in **[EVIDENCE.md](EVIDENCE.md)**; the corrected report is "
           f"**[FINAL_CIRCUIT_ARCHITECTURE.md]({PROJECT}/reports/FINAL_CIRCUIT_ARCHITECTURE.md)**; methods, "
           f"commands and negative results are in **[exp/README.md]({PROJECT}/exp/README.md)**.",
    }),
]

# ====================================================================================== the evidence page
PAGES["EVIDENCE.md"] = [
    ("after", 3, [
        "",
        "> **Correction, 5 December 2026.** The rows for Exp 2 to Exp 13, added earlier the same day, reported "
        "several results as passes that their own result files do not support; for example, "
        "`exp8_real_fpga_living_loop.json` records `\"passed\": false`. Those rows now give what the files show, "
        "and a sentence was added to the language row. The Phase 0 and negative-control rows are unchanged: their "
        "scores match the result files (the stopped serial run has no result file). The rows above the language "
        f"row were not part of that check and are unchanged. The check is in [independent_review/]({REVIEW}) "
        "(sections 2, 2b and 2c of its verification report). The first version of this page is in the "
        "repository's history (commit `595ad1d`).",
    ]),
    ("sub", 39, "8-step Δ `+0.094 / +0.088 / +0.103` <= `0.205 / 0.204 / 0.204`).",
     "8-step Δ `+0.094 / +0.088 / +0.103` <= `0.205 / 0.204 / 0.204`). *Added 5 December 2026:* against the "
     "stronger 2-layer GRU baselines of Phase 0 (next row: `1.122` at `8.14M`, `1.101` at `33.03M`) the gap closed "
     "is `88.3%` (pilot) and `91.9% / 91.6% / 91.2%` (main), so those GRUs are ahead of the circuit at both sizes; "
     "the locked marks were set against the locked ceilings and stand as recorded."),
    ("cells", 42, "| **Exp 6:", {
        4: "`8.30M` `combo`: **`1.261 bpc`** (4→8 Δ `0.060`); `33.56M` `combo_33m`: **`1.203 bpc`** (4→8 Δ "
           "`0.040`, `2.99 GB` train VRAM); `gpn=4`: `1.273`; decoupled sparse-prior (`w→-8.5`): `1.384 bpc`, "
           "`99.36%` links `< 0.01`, `4→8` Δ **`0.020`**. One seed each. The High-Z resting time constants "
           "(`4.7 min` p99 for `combo`; `65 s` med / `5.2 min` p99 for `combo_33m`) are **computed** (`C / g_tot` "
           "with the circuit idle): they say how slowly idle capacitors leak and are not a tested memory span. For "
           "scale, the 2-layer GRU of the same size scores `1.101` (Phase 0 row)",
        5: "**PASS (`4→8` step check; best circuit score at `V=64`, behind the same-size GRU)**",
    }),
    ("cells", 43, "| **Exp 10:", {
        4: "`10.7M` links, one seed. At the baselines' 3 passes: `1.535 c/tok` **`1.144 bpc`**, `2.694 c/tok` "
           "**`1.168 bpc`**, behind both 2-layer GRUs (`1.122` at `8.1M`, `1.101` at `33.0M`) and the Transformer "
           "(`1.068`). With more training: **`1.077 bpc`** after `4.64` passes (`4,326` updates, `4→8` Δ `0.007`) "
           "and **`1.084 bpc`** after `5.39` passes (`2,800` updates; `2/4/6/8`-step `1.090/1.084/1.087/1.089`, "
           "**`4→8` Δ `0.004`**)",
        5: "**PASS (`4→8` step check); not a like-for-like win over the GRUs (behind both at equal passes)**",
    }),
    ("cells", 44, "| **Exp 2 & Exp 5:", {
        4: "Exp 2 (a small toy control task), **`9/10` checks** (`n_checks_passed: 9`): `0.0e+00 V` birth; "
           "bit-exact frozen Core & Organ #0; Noise `R²=-0.024` (`False`) vs B `+0.765` / C `+0.122` (`True`); "
           "stateful `v(t0)` beats cold `v=0` `2.6×` (`0.167` vs `0.436`); `4→8` MAE `0.0138` / `0.0051`; bad "
           "adapter (`A_delta=+2.028`) caught & rolled back. **Failed check: "
           "`sleep_gate_passes_organ0_and_organ1`** (2-second hold drift `0.411 V` against a `0.05 V` limit, for "
           "both organs; Organ #0 was frozen anyway). After Regime C was added, Regime B error rose "
           "`0.273 → 0.317` (`+16%`). Exp 5 (v2 self-test on an **untrained** network): `33.56M` live step "
           "**`1.79 ms` (`5.37%` frame)**, **`435.8 MiB` VRAM**; structure and speed only",
        5: "**Exp 2: 9/10 (Sleep Gate FAIL) / Exp 5: PASS (structure & speed only)**",
    }),
    ("cells", 45, "| **Exp 7:", {
        4: "`512`-node `fp64` High-Z: `0.358 ms/frame`, `0.0012 V` 60 s drift; `bf16` state shows an `88.2%` "
           "stagnation error, but plain `fp32` state stayed within `0.00052 V` of `fp64` over 10 min, so that "
           "error applies only to `bf16` state, which the design does not use. Dual CUDA Streams on an "
           "**untrained** `5,120`-node core: **`0/150` dropped frames** (`p50=3.74 ms`, `p99=11.02 ms`) while a "
           "background thread ran `86` BPTT updates in 5 s (`17.2/s`) **on random data**: a scheduling test, "
           "nothing is learned. `1 kHz→30 Hz` zero-FFT wire organ on **simulated** sine tones (no physical wire): "
           "**`100.0%` clean / `98.8%` half-step / `98.4%` noisy**; one frame took `17.2 ms` (`51.6%` of a 30 Hz "
           "frame)",
        5: "**PASS (`3/3` of its own marks; scheduling and simulation only)**",
    }),
    ("cells", 46, "| **Exp 8:", {
        4: "Hardware link: **`708/708` (`100.0%`) FPGA frames**, `0.0e+00 V` birth, bit-exact Core, `4→8` Sleep "
           "Gate MAE `0.00112` PASS; Regime A preserved (`0.0796→0.0683`). Regime B (an `L↔R` swap + `0.72×` gain "
           "**applied in software** by the PC program; no wire was changed): error cut `-44.2%` "
           "(`0.2947→0.1645`) against the script's `>= 50%` pass mark. Growth detector: `Shadow-Val R²` `0.0431` "
           "for hardware noise and `0.0278` for Regime B, **triggered on neither** (rule `> 0.08`; it should "
           "trigger on B only). The `-0.3415` / `+0.4820` values first given here are not in the result file",
        5: "**FAIL (`\"passed\": false` in the result file; the hardware link itself worked)**",
    }),
    ("cells", 47, "| **Exp 9 & Exp 4B:", {
        4: "Exp 9 (`126` training examples: `48` LFM3-written Q&A pairs + `78` mouse-command examples): training "
           "Q&A recited exactly `100.0%` (`12` of the training pairs re-asked); **held-out questions `0/6` "
           "correct** (`heldout_qa_samples` in the file); \"unseen\" mouse verbs (`pull`, `bring`, `stop here`): "
           "`7/7` text & `7/7` 2D motor at both 4-step & 8-step, but every test phrase contains a direction word "
           "seen in training and the motor target is one of five fixed direction vectors; post-freeze inverted "
           "mouse mode `4/4` new, `4/4` old, training dialogue `100.0%` preserved, Core bit-exact. Exp 4B (the "
           "earlier joint run): unseen verbs `80%` text / `80%` motor at 4-step, `80%` / `60%` at 8-step, "
           "`\"passed\": false`",
        5: "**Exp 9: PASS on trained items only (no generalisation shown) / Exp 4B: FAIL**",
    }),
    ("cells", 48, "| **Exp 3 & Exp 12:", {
        4: "Exp 3 (pure-circuit dual-tau Retina→V1→V2, `16×16`-pixel pictures): static shapes `0.043`/`0.041` XY "
           "RMSE (`4→8` `0.0013`), 4-way shape `66.0%` / `64.7%`; moving target: position RMSE `0.241`, worse than "
           "the centre-of-brightness baseline (`0.228`), `vel_R²=0.619`; both tasks `\"passed\": false`. Exp 12: "
           "frozen LFM3 vision tower → trainable LayerNorm + Linear projection + softmax attention over 64 patches "
           "→ CMOS circuit, on 60 held-out **synthetic** `256×256` windows with 4 buttons each (`240` queries per "
           "verb set): **`88.8%` seen-verb / `84.2%` unseen-verb button hits** (a hit counts within a box `15%` "
           "larger than the button), `4→8` MAE `0.00007`, `13.2 ms` vision + `13.5 ms` circuit; `\"passed\": true`",
        5: "**Exp 3: FAIL (`\"all_passed\": false`) / Exp 12: PASS (LFM3 + attention layer on synthetic windows; "
           "not pure-circuit vision)**",
    }),
    ("cells", 49, "| **Exp 11 & Exp 13:", {
        1: "**Exp 11 & Exp 13: Long-Horizon Recall Test (up to `40 s`) & Circuit-Native Thinking Time**",
        4: "Exp 11 (64-key recall, chance `1.56%`; `64` trials per gap, one seed, **no pass mark in the script**). "
           "Exact recall at `0 / 40 / 100 / 300 / 600 / 1,200 / 2,000` distractor chars (`0 → 40 s`): "
           "`highz_fp64_short_bptt` (practised gaps `<= 25`) `48.4 / 26.6 / 18.8 / 14.1 / 17.2 / 6.2 / 9.4%` (at "
           "`2,000` chars the animal alone was right `34.4%` of the time, the colour `18.8%`); `highz_fp64_long` "
           "(practised gaps up to `220`) `9.4 / 4.7 / 9.4 / 1.6 / 7.8 / 6.2 / 6.2%`; `no_highz_long` "
           "`1.6 / 1.6 / 3.1 / 3.1 / 6.2 / 1.6 / 0.0%`. Above chance well past the practised gaps, but under `50%` "
           "even with no gap; the long-practice variant did worse than short-only practice; there is no "
           "short-practice run without the High-Z organ. Exp 13 (`\"passed\": true`): 1/2/3-hop pointer chasing on "
           "4-node graphs goes from `78.5% / 68.5% / 71.2%` with no settling beats to `100.0%` within 2–3 beats "
           "(`+21.5% / +31.4% / +28.8%`; `100.0%` `4→8` agreement), **with the puzzle held on the inputs during "
           "the beats and all `288` puzzles seen in training**; un-curriculumed ASCII mod-10 stalled at `10%`",
        5: "**Exp 11: no pass mark (weak effect) / Exp 13: PASS (input held on, practised puzzles)**",
    }),
]

# ====================================================================================== the experiments page
PAGES[f"{PROJECT}/exp/README.md"] = [
    ("sub", 3, "into a **verified, reproducible, circuit-native Frozen Core + Living Desktop Shell architecture**",
     "into a **reproducible, circuit-native Frozen Core + Living Desktop Shell design**"),
    ("after", 3, [
        "",
        "> **Correction, 5 December 2026.** The first version of this page called the architecture \"verified\" "
        "and marked every guardrail in section 2 as proven. Several of those verdicts went beyond, or "
        "contradicted, the result files in `runs/`. Guardrails 4 to 10 and four descriptions in section 5 now say "
        "what the files show. Guardrails 1 to 3 are unchanged: their scores match the result files. The check is "
        "in [independent_review/](../independent_review/README.md). The first version of this page is in the "
        "repository's history (commit `595ad1d`).",
    ]),
    ("line", 21, "## 2. Physics Guardrails & Engineering Rules (Verified by Experiment)",
     "## 2. Physics Guardrails & Engineering Rules (What Each Experiment Showed)"),
    ("sub", 28, "`gpn = 4` (`1.273`) confirmed `gpn = 2` is the physical optimum.",
     "`gpn = 4` scored `1.273`: `0.009` worse than two gates without the High-Z organ (`1.263`) and `0.012` worse "
     "than with it, each a single-seed comparison inside the `0.015` seed-to-seed spread of the locked runs, so "
     "`gpn = 2` is the better-supported choice, not a proven optimum. For scale, the 2-layer GRU of the same size "
     "as the `33.56M` circuit still scores better (`1.101`)."),
    ("cells", 29, "| **5** |", {
        3: "**PARTLY SUPPORTED (`exp1`, `exp6`, `exp7`, `exp11`):** Serial chains (`Fast→Mid→Slow`) fail from RC "
           "causal lag (`+0.195 bpc`, `3.7×` slower; that run was stopped after one pass and has no result file "
           "in `runs/`). **Parallel Fast (`3–50 ms`) + Slow (`40–600 ms`) + High-Z Memory (`0.5–4.5 s`)** in one "
           "fused masked GEMM self-isolates `36×`, giving *computed* resting time constants of `65 s` median / "
           "`5.2 min` p99: how slowly idle capacitors leak, **not a tested memory span**. On the language score "
           "the High-Z organ adds `0.002 bpc` to the two-gate design (`1.263 → 1.261`), far inside the `0.015` "
           "seed-to-seed spread. Dedicated **`fp64` state** on the High-Z slice costs only `0.358 ms/frame`; the "
           "`88.2%` slow-accumulation error it avoids belongs to `bf16` state, and plain `fp32` stayed within "
           "`0.00052 V` of `fp64` over 10 min, so `fp64` is a safety margin. **Recall (`exp11`; one seed, `64` "
           "trials per gap, chance `1.56%`):** practised on gaps up to `25` chars, the circuit recalled `48%` "
           "with no gap, `17%` at `600` chars (`12 s`) and `9%` at `2,000` chars (`40 s`): above chance far past "
           "the practised gaps, but weak, and there is no matching run without the High-Z organ.",
    }),
    ("cells", 30, "| **6** |", {
        3: "**A REAL GAIN, NOT YET A WIN OVER THE BASELINES (`exp10`):** Eliminates raw-char step bottleneck "
           "(`2.694 chars/tok`), cuts `4→8` ODE drift `35×` down to **`0.004 bpc`**, and lets a **`10.7M`-link "
           "pure circuit reach `1.144` / `1.168 bpc` at 3 passes and `1.077–1.084 bpc` after `4.6–5.4` passes**. "
           "At equal data (3 passes) it is behind both tuned 2-layer GRUs (`8.1M`: `1.122`; `33.0M`: `1.101`) and "
           "the Transformer (`1.068`), which all trained for 3 passes; it gets ahead of the GRUs only with "
           "`1.5–1.8×` more passes. The `~2.7×` Modal throughput/context multiplier is tokens-per-character "
           "arithmetic, not a measured speed-up. One seed.",
    }),
    ("cells", 31, "| **7** |", {
        3: "**PARTLY SUPPORTED (`exp2`, `exp7`, `exp8`, `exp9`):** Never inject plastic conductances directly onto "
           "frozen slow memory capacitors (destroys `tau = C/g`), and never use an unconditioned global shunt "
           "(erases old skills). Use **context-gated inhibitory shunting** on a parallel outer shell, snapshot "
           "exact `v(t0)` (`2.6×` better working memory than cold `v = 0`), cache `Physical` once per frame, and "
           "run CUDA Stream 2 micro-BPTT on a **dedicated background thread** (`0/150` dropped 30 Hz frames while "
           "it ran `17.2` updates/sec: a scheduling test on an untrained network with random data; in `exp2`, "
           "where an update does real learning, one update took `481 ms` and ran offline). **\"Zero forgetting\" "
           "holds for the frozen weights, by construction.** Behaviour was measured only on a small toy control "
           "task, where the Regime B skill read `16%` worse after Regime C was added (`0.273 → 0.317`); `exp2` "
           "passed `9/10` checks (the Sleep Gate failed for both organs), and the real-board run (`exp8`) did not "
           "pass.",
    }),
    ("cells", 32, "| **8** |", {
        3: "**WORKS ON THE TOY TASK (`exp2`), NOT ON THE REAL BOARD (`exp8`):** Raw `rho_coh` false-triggers on "
           "pure noise (`0.23` global DC bias gradient). In `exp2`, **Shadow-Val `R² > 0.08`** rejects pure noise "
           "(`-0.024`) and fires on novel skills (`+0.122` to `+0.765`). In the saved real-board run (`exp8`) it "
           "read `0.0431` for hardware noise and `0.0278` for the real Regime B shift, and triggered on neither; "
           "the `-0.3415` first given here is not in the result file. The Sleep Gate catches a corrupted adapter "
           "(`A_delta = +2.028`) and rolls it back bit-exact, but its holding-drift check also failed both genuine "
           "organs in `exp2` (`0.411 V` against a `0.05 V` limit), and Organ #0 was frozen anyway.",
    }),
    ("cells", 33, "| **9** |", {
        3: "**SOFT-KL RESULT HOLDS (`exp4`); THE REST IS NOT SHOWN (`exp9`, `exp11`):** High-T (`T = 2.0`) soft-KL "
           "hurts bounded `[0, 1] V` circuits (`1.500` vs `1.393`, `4→8` FAIL). **Sequence-level synthetic text + "
           "action targets** trained with direct hard CE + MSE motor loss let the circuit recite training Q&A "
           "pairs exactly (`100%` of the `12` re-asked), but it answered `0/6` held-out questions correctly, and "
           "the `7` \"unseen mouse verb\" phrases each contain a direction word seen in training (`exp9`). The "
           "short-then-long curriculum is **untested as written**: in `exp11` the variant that practised short "
           "gaps first and then long ones did worse than short-only practice, and a short final long-window pass "
           "was never run.",
    }),
    ("cells", 34, "| **10** |", {
        3: "**MIXED (`exp3`, `exp7`, `exp8`, `exp12`, `exp13`):** `1 kHz` wire organ decodes **simulated** tones "
           "with zero FFT (`100%` clean / `98.4%` noisy; no physical wire, and one frame took `51.6%` of a 30 Hz "
           "frame). The PC exchanged `708/708` frames with the real ULX3S 85K FPGA + `Line In` (`4→8` MAE "
           "`0.00112`), but the closed-loop adaptation experiment **did not pass** (`\"passed\": false` in its "
           "result file). Pure-circuit dual-tau retina gives `0.041` XY RMSE on static `16×16` pictures & "
           "`vel_R² = 0.619`, but its position error on a moving target (`0.241`) is worse than the "
           "centre-of-brightness baseline (`0.228`), and `exp3` records `\"all_passed\": false`. Frozen LFM3 "
           "vision bridge reaches `88.8%` seen / `84.2%` unseen-verb button hits in `13.2 ms` on **synthetic** "
           "4-button windows, with a trained softmax attention layer doing the locating. Extra settling time lifts "
           "pointer-chasing accuracy `+31.4%` to `100.0%` (`exp13`) with the puzzle held on the inputs and every "
           "puzzle seen in training: an output settling, not multi-hop reasoning on new problems.",
    }),
    ("sub", 87, "closed-loop living adaptation & `4→8` Sleep Gate",
     "closed-loop living adaptation & `4→8` Sleep Gate (the hardware link worked, `708/708` frames; the result "
     "file records `\"passed\": false`)"),
    ("sub", 88, "2D mouse (`100%` unseen verbs)",
     "2D mouse (`7/7` \"unseen verb\" phrases, each containing a trained direction word; `0/6` held-out questions "
     "answered correctly)"),
    ("sub", 89, "(`1.077–1.084 bpc`, `4→8` Δ `0.004`)",
     "(`1.144` / `1.168 bpc` at the baselines' 3 passes; `1.077–1.084 bpc` after `4.6–5.4` passes, `4→8` Δ "
     "`0.004–0.007`)"),
    ("sub", 91, "Frozen LFM3 vision tower → `CMOS + High-Z` circuit → 2D mouse click on 60 unseen desktop UI "
                "screenshots",
     "Frozen LFM3 vision tower → trained projection + softmax attention → `CMOS + High-Z` circuit → 2D mouse click "
     "on 60 held-out synthetic UI windows (4 buttons each)"),
]


def git(args, cwd):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8")


def apply(name, raw, ops):
    """return (old lines, new lines, text of the corrected page)"""
    raw = raw.replace("\r\n", "\n")
    old = raw.split("\n")
    trailing = raw.endswith("\n")
    if trailing:
        old = old[:-1]
    lines = list(old)
    inserts = {}
    for op in ops:
        kind, n = op[0], op[1]
        i = n - 1
        where = f"{name} line {n}"
        if kind == "sub":
            _, _, frag, new = op
            count = lines[i].count(frag)
            if count != 1:
                sys.exit(f"{where}: expected the fragment once, found it {count} times: {frag[:70]!r}")
            lines[i] = lines[i].replace(frag, new)
        elif kind == "line":
            _, _, start, new = op
            if not old[i].startswith(start):
                sys.exit(f"{where}: does not start with {start!r}; it starts {old[i][:70]!r}")
            lines[i] = new
        elif kind == "cells":
            _, _, start, cells = op
            if not old[i].startswith(start):
                sys.exit(f"{where}: does not start with {start!r}; it starts {old[i][:70]!r}")
            parts = lines[i].split("|")
            if parts[0] != "" or parts[-1].strip() != "":
                sys.exit(f"{where}: not a table row")
            for c, text in cells.items():
                if "|" in text or not 1 <= c <= len(parts) - 2:
                    sys.exit(f"{where}: bad cell {c}")
                parts[c] = f" {text} "
            lines[i] = "|".join(parts)
        elif kind == "after":
            inserts.setdefault(n, []).extend(op[2])
        else:
            sys.exit(f"unknown operation {kind}")
    out = []
    for i, text in enumerate(lines, start=1):
        out.append(text)
        out.extend(inserts.get(i, []))
    for i, (a, b) in enumerate(zip(old, lines), start=1):   # every table row must keep its number of columns
        if a.startswith("|") and a.count("|") != b.count("|"):
            sys.exit(f"{name} line {i}: column separators {a.count('|')} -> {b.count('|')}")
    changed = sum(1 for a, b in zip(old, lines) if a != b)
    added = sum(len(v) for v in inserts.values())
    print(f"{name}: first published {len(old)} lines; lines changed: {changed}; lines added: {added}; "
          f"corrected: {len(out)} lines")
    return old, out, "\n".join(out) + ("\n" if trailing else "")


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
    diff, worst = [], 0
    for name, ops in PAGES.items():
        old, out, text = apply(name, git(["show", f"{BASE}:{name}"], top), ops)
        page = top / name
        if args == ["--check"]:
            have = page.read_text(encoding="utf-8")
            if have == text:
                print(f"  identical: {name} is its first published version with exactly these corrections")
            else:
                worst = 1
                other = list(difflib.unified_diff(text.split("\n"), have.split("\n"), "first published + corrections",
                                                  name, n=0, lineterm=""))
                print(f"  DIFFERENT: {name} is not its first published version with exactly these corrections")
                print("\n".join("    " + line[:200] for line in other[:12]))
        else:
            page.write_text(text, encoding="utf-8", newline="\n")
            diff += list(difflib.unified_diff(old, out, f"{name}  first published (commit {BASE})",
                                              f"{name}  corrected (5 December 2026)", n=0, lineterm=""))
    if args == ["--write"]:
        (HERE / "other_pages.diff").write_text("\n".join(diff) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote the three pages under {top} and {HERE / 'other_pages.diff'}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
