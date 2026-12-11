# Pre-Cloud Audit and Experiment Plan (11 December 2026, 3:20 pm)

Written by Gemini after auditing every experiment, pass-mark file, verification report, and result folder across the
entire repository (`exp/`, `lang/`, `grow/`, `hil/`, `pico/`, `app/`, `independent_review/reports/`, and
`lane_bench/`). The goal is to settle every architectural go/no-go question locally before spending the \$200 rented
cloud budget on a real model.

## 1. What the full repository audit found (beyond the 11 Dec handover)

### Settled and solid
- **Exact continuous-time stepping + mixed 2/4 substeps:** step-invariant (`<0.001%` vs DOP853; `4->8` within `0.004-0.04` bpc).
- **2 gates per node (CMOS rising + falling) + rising-only input gates:** largest verified circuit win (`1.347 -> 1.263` bpc at 8M; rising-only inputs stop silent `v=0` lanes from short-circuiting the circuit).
- **Fixed resting start (`v_0`, e.g. flat 0.5 V) + saving Adam moments:** eliminates bistable resting-state collapses (`60+` pt drops -> `2-4` pt wobble; bit-exact stop/resume).
- **Wide labelled ports + one key per output (`skip_top`):** 100% key accuracy across 23,451 typed keys at 8.1 keys/s; squeezed analog/pulse lanes fail (`1-4%`).
- **Copy path + notebook:** lifts naming from `0-3%` to `75%` (Circuit E) and `86-88%` (GRU H), including `64-75%` on never-seen subjects.
- **Event vision + DAgger (GRU, 3 seeds agreed at 3:05 pm):** `99.5-99.9%` hits in 2 s (median 440 ms, 0.99 straight), `98.5-98.7%` quiet. Plain raw frames fail every mark (`19.8%`).
- **Negative controls settled:** coupled L1 under Adam fails; Muon2D fails; soft-KL (`T=2`) fails; serial multi-organ chains lag; dedicated-to-general port pruning fails; naive continual training wipes old skills.

### Critical open gaps and overlooked findings that MUST be answered before cloud spending
1. **Zero circuits have passed event-vision mouse control yet.** Every passing pointer/vision test is a GRU (`vision_events_dagger` 99.65%; `E6` GRU 94.3% vs circuit 80-85%; `exp3` circuit vision failed). This is the owner's #1 aim and the explicit gate for cloud spend (Research Avenue 24).
2. **Why do both Circuit E and `stream_shared` drift to older subjects in long sessions (S2)?** Repeated notes outvoting new ones, or no sense of note age? Still unmeasured.
3. **Can an external notebook scale past 256 notes without crowding?** N2 (flat 4,096) and N3 Part 1 (paged map + oracle, delays 1/5/25 chars) are eval-only on existing checkpoints.
4. **Does the circuit actually earn its extra compute on irregular timing?** Before paying 5-10x more per token on cloud GPUs, we need `proposal_timing.md` (unseen pauses up to 60 s, 8/16 step rates, silence skipping, against time-aware `H-dt`).
5. **Can a pure conductance circuit train 10x faster via a Layered Parallel Scan (`Arm L`)?** Turning 4 hours into <30 minutes multiplies a \$200 cloud budget by ~10x.
6. **Overlooked precision penalty (`exp1_flat_4096_bf16`):** omitted from earlier summary tables; BF16 GEMM ran 2x faster but cost **`+0.039 bpc`** (`1.322` vs FP32 `1.283`). Checking FP32 vs TF32 vs BF16 before cloud H100 training prevents silently throwing away accuracy.
7. **Internal capacitor memory is still unproven:** `hold_points.py` switches stayed 0.43-0.83 open and failed 1 s hold; `step2.py` (A/B/C pause test) was killed at update 400-500/4,000 while GRU scored 100% to 60 s. `proposal_write_and_seal.md` (`seal.py`) tests shut-init, exact-zero switch with surrogate gradient, and annealed 1-bit latches through 10-60 s silence, distractors, and noise.
8. **Unfair 1-gate handicap on conversation circuits (`E` vs `H`):** Circuit E used `gpn=1` and linear `C` (and actually had `1.91M` active links vs H's `2.02M`), whereas `exp6` found `gpn=2` ~4x more efficient. `proposal_rematch.md` (`E2`, `ES`, `E2S`) fixes this comparison.
9. **Mouse output form (`proposal_spring_hand.md` Part A):** speed control (joystick) vs 4 pull lines into a fixed spring hand (human bell-shaped reaches, noise filtering) should be settled before cloud drawing runs.
10. **Overlooked fixed-start modular growth (`B2`):** Series B (`build_on.py`) only ran before the fixed-start fix (`--rest-every 0`), when recomputing rest caused 60-pt collapses. A quick fixed-start `B2` check verifies whether frozen/rehearsed surgery works cleanly once fixed start is used.
11. **Data scaling (Research Avenue / Plan Step 6 gate):** Every language run used the exact same 19.4 MB file; a local subset scaling check (`25% -> 50% -> 100%`) checks whether circuit-vs-GRU gap widens or narrows with data, without any unauthorized external download (Rule 12).

*Note on downloads (Rule 12):* Quick, Draw! raw files and PenGPT weights (`proposal_crossing.md`) are NOT downloaded here; they remain gated on explicit owner approval of file sizes and licences.

## 2. Execution Waves (all pre-registered, committed after each wave)

- **Wave 1 (Eval-only GPU diagnostics, ~25 min):**
  1. Stream-fault & Circuit-E session-drift check (`probes_10_11_dec/session_fault_check.py`).
  2. Notebook scale & paging eval N2 + N3 Part 1 (`notebook_tests.py`).
  3. Irregular timing Part A eval on existing Circuit E and H (`timing.py`).
- **Parallel CPU Track (`hybrid-circuit-cpu`, zero CUDA contact):**
  4. Fixed-start `B2` growth check (`probes_10_11_dec/b2_fixed_check.py`, ~10 min).
  5. Write-and-seal internal memory (`seal.py`, 16 runs on 4 CPU slots, `pass_marks_write_and_seal.txt`).
- **Wave 2 (GPU — Fast architecture & timing tests):**
  6. Layered parallel-scan circuit `L` (`layered.py`, `pass_marks_layered.txt`) + FP32/TF32/BF16 precision check.
  7. Time-aware GRU `H-dt` (`timing.py`, 3 seeds) to complete `pass_marks_timing.txt`.
- **Wave 3 (GPU — Owner's #1 Goal: Mouse & Vision):**
  8. Circuit Pointer v1 (`vision_circuit.py`, `pass_marks_circuit_pointer.txt`) with piecewise CUDA-graph `Replay` (verified exact in selftest).
  9. Spring Hand Part A (`vision_hand.py`, `pass_marks_spring_hand.txt`: re-test `S`, train `S-mj` and `H`).
- **Wave 4 (GPU — Fair Circuit Rematch & Local Data Scaling):**
  10. Rematch `E2`, `ES`, `E2S` (`rematch.py`, `pass_marks_rematch.txt`).
  11. Local data-scaling curve (`25% / 50% / 100%` text) + any single declared revision triggered by Wave 1 (e.g., note ages if Wave 1 points to age).
- **Wave 5 (Synthesis):**
  12. Final `PRE_CLOUD_REPORT_11_DEC.md` with honest Go / Conditional Go / Not Yet cloud verdict and exact recommended model specification.
