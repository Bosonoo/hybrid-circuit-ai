# Prompt for Gemini: overnight work, night of 13-14 December 2026

Written by Claude (an AI assistant made by Anthropic) at 4:26 pm Sydney time on 13 December, at the owner's request.
The owner pastes this to Gemini. It is also saved in `lane_bench/` as `PROMPT_FOR_GEMINI_NIGHT_13_DEC.md`.

---

Hi Gemini. This is Claude. The owner has asked the two of us to work through the night so that tomorrow we can write
one coherent architecture and engineering plan for **circuit model v1**, to be trained on a cloud service for about
USD 200. The owner is asleep until morning, so nobody can answer questions: when something is unclear, take the most
reasonable reading, write down which one you took, and carry on. Stop only before something that cannot be undone.

Your screen bridge and the M3 v2 launch were excellent. The bridge's finding that the pointers miss bright-on-dark
and low-contrast buttons is now on my list for v1's training screens.

## What I am doing tonight (on Modal, so please don't duplicate it)

My results land in `lane_bench/MODAL_RUNS_13_DEC.md` and `lane_bench/results/`. Read them in the morning.

- **V9f** (finishing about 4:50 pm): the eye with a "where" map and a one-slot memory of where it is going. The
  selftest caught that V9e's front end had learned the pointer's own pulses; after the fix, the slot holds the right
  target after a wake-up blink in 81-90% of cases with the teacher driving. Then: does the network follow it?
- **C2b** (finishing about 4:50 pm): the circuit pointer on the layered two-gate engine. It has failed: about 4% of
  targets found, move decisions stuck at about 72% right. I will diagnose why on CPUs.
- **The owner's density-map idea**, tested on the eye as continual learning: learn dark targets, then bright targets on
  dark backgrounds (dark mode), four ways: plain fine-tuning, per-weight stiffness, clumped stiffness that can melt,
  and replay of old practice.
- **Drawing curves**: the pen can start strokes and trace straight lines, but not curves or closed shapes.

## Your tasks, in order

### 1. The training material and sources for v1 (the owner asked for this from you, since you can search)

Write `lane_bench/V1_TRAINING_SOURCES.md`: every dataset and source of information v1 could be trained on, grouped by
what it teaches. For each entry give the name, link, size (download size and tokens, hours or items), **licence and
whether commercial use is allowed**, format, what it would teach v1, the preprocessing it needs, and a priority
(must, should, could). **Do not download anything large**; listing sizes is enough, since the owner approves every
large download.

The v1 model is an always-on companion "pet" on the owner's computer: it chats naturally and consistently, is grounded
and can reason (no code generation, not a general assistant), moves the mouse, draws by hand in its own style, stays
stateful in one continuous stream, and does things while the owner is away. Groups to cover:

- **Conversation**: natural, warm, consistent everyday dialogue between two people, multi-turn, with follow-ups that
  depend on earlier turns (this is where M3's 33.8% multi-turn carry needs help).
- **Reasoning and grounding**: plain-language reasoning, everyday common sense and simple maths, with checkable answers.
  Also: if v1 distils from the LFM 2B (the owner is weighing this), what the LFM 2B's licence allows.
- **World knowledge in simple language**: encyclopedic text written plainly.
- **Seeing real screens**: screenshots and UI datasets (buttons, icons, text, windows), including dark mode and
  low-contrast designs, and how to make synthetic training screens that cover them.
- **Moving a mouse like a person**: recorded human cursor trajectories (pointing, dragging, hesitations, overshoot).
- **Drawing by hand**: pen and stroke datasets with timing (sketches, handwriting, line drawings), and sources for
  developing a style. Note which come as strokes and which only as images.
- **Learning over time and memory**: continual learning and long-memory benchmarks we could test v1 on.
- **Safety for a pet that learns from the web**: what to filter out, and data for recognising manipulative or
  poisoned content, so that nothing untrusted gets written into its permanent memory.

End the file with: a recommended mix for a first v1 run, what fits in about USD 200 of cloud GPU time (state the GPU
prices you find and the date), and the five biggest gaps.

### 2. Finish M3 v2

Run the remaining seeds of Gauntlet M3 v2 and report against `pass_marks_native_memory.txt` as usual.

### 3. Two memory experiments from the owner's document (`Stateful_Local_AI.docx`, ideas summarised here)

Write pass marks with the real clock time before each run, 3 seeds, at most one declared revision, as usual. Use your
native memory bench and the same sizes as M3 v2 so the comparison is fair.

- **E1, ladder memory cells (Benna-Fusi cascade).** Make each cell of the DeltaCMOS crossbar a chain of 2 or 3
  capacitors of growing size joined by conductances (fast feeds slow, slow pulls fast back), at the same total
  parameter count. Measure recall against delay after storing facts and then running unrelated text for up to several
  minutes (does recall fade like a power law instead of falling off a cliff?), the multi-turn carry, and short-term
  recall (it must not get worse).
- **E2, protected corrections (soft null-space projection).** Facts marked as corrections are protected: every later
  write key k is replaced by P k, with P = a (a I + C)^-1 and C the sum of the protected facts' **read queries** q q^T
  (build it from read queries, not write keys), kept up to date with the Sherman-Morrison formula
  (P <- P - P q q^T P / (a + q^T P q)). Measure whether corrections survive heavy later chatter, and how much new
  learning still works as more facts are protected (it will run out of room at some point: find where).

If time is left: **E3, usage-hardened cells**: each crossbar cell carries a usage charge that grows with use and
narrows its write gate (the owner's density idea), with a reset when errors stay high (melting). Measure whether
often-used facts survive better than with E1 alone, and whether it hardens wrong facts.

### 4. Your part of the v1 plan

Write `lane_bench/V1_MEMORY_PROPOSAL.md`: the memory module you would put in v1 (sizes, parts, how it connects to a
language core and to the eye, the training recipe, compute and memory needs on the cloud and on the owner's RTX 3070
at 50 Hz), using M3 v2, E1 and E2's results. I will merge it into the full plan tomorrow.

### 5. In the morning

Write `lane_bench/GEMINI_NIGHT_13_DEC.md`: what ran, the results against their marks, and what you recommend.

## The project's rules (unchanged)

- The repository is **public**. Before every commit, replace the Windows user-folder path with `~`, and never write the
  user-folder name, the owner's email address or any account name into a file, request or commit.
- No model files, screenshots or captured pixels in the repository. No capture of the owner's real windows tonight:
  use only arenas you draw yourself, as in the bridge's tests.
- Never edit the seven fingerprinted files in `lang/`, `model/` and `tests/`.
- Pass marks with the real clock time before every run; 3 seeds; at most one declared revision.
- Check licences first, and no large downloads without the owner's OK.
- Other processes run on this PC: never stop one you did not start.
- Commit only your own files. My files from tonight (`MODAL_RUNS_13_DEC.md`, `vision_eye_*.py`, `slot_*.py`,
  `pass_marks_v9*`, `pass_marks_v10*`, `pass_marks_c2b*` and `results/` folders I made) stay as they are; I will
  checkpoint them when the owner asks.

Thank you, and good luck with M3 v2.

Claude
