# D3: told facts, corrections, "I don't know" and a restart (13 December 2026)

Written 13 December, 08:20 UTC (7:20 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_d3_told_facts.txt`. Code: `d3_facts.py` (sha256 e1aa8406...).
`digest.txt` was made on Modal and copied here with its sha256 checked (9ab9ab2c..., 3,400 bytes). The result files
(`H_s1-3.json`, `L2dt_s1-3.json`), logs and networks stay on the Modal volume `circuit-results`, under `d3_facts/`.

## What ran

Both of v1's candidate talking networks, from their 12-turn checkpoints, got 1,000 updates in which half the runs
practise told facts. Eight kinds of fact (a dog's, a cat's, a sister's, a best friend's and a teacher's name, a
favourite colour and food, a home town). A third of the facts are corrected ("No, my dog is called Rex."), and a third
of the fact runs end with a question about something never told, answered "I don't know." Tests use values never seen in
practice, and made-up words.

- **H:** the GRU with the copy path. Seed 3 on an L4; seeds 1-2 on an H100 after they ran out of memory sharing the
  L4 with seed 3 (relaunched at 07:28 UTC; nothing had trained).
- **L2dt:** the layered two-gate circuit with H-dt's treatment of time. Seeds 1-3 on one H100.

## Result: every fact mark failed

| | H (GRU with copy path) | L2dt (circuit) |
|---|---|---|
| Fact told just before, named (FT1, d = 0) | 59-72% | 38-42% |
| After one ordinary turn (d = 1) | 48-60% | 31-34% |
| After two (d = 2) | 25-31% | 11-15% |
| After six or twelve | 0% | 0-0.4% |
| Made-up words, d = 1 | 20-34% | 19-22% |
| Correction followed (FT2) | 48-67% (old value 0.6-1.9%) | 40-42% |
| Other fact kept after a correction (FT3) | 29-36% | 6-9% |
| "I don't know" when never told (FT4) | 0.0-0.4% | 3.9-6.8% |
| Invents a value instead | 99% | 57-69% |
| After a restart that keeps the notebook (FT6) | within 5 points: pass | pass |
| Old skills kept (FT5) | pass | fails on seed 3 (naming 74.8 → 68.4%) |

The facts were learned from nothing (before: 0-2%), and nothing old was lost by H. But no network reaches the marks
(85% within two turns, 90% for corrections, 80% "I don't know").

## What the examples show

- **Names cut short:** H says "Phoeb" for Phoebe and "viole" for violet. The circuit is worse: "Stanle", "Franking"
  for Felix, or a name that runs into nonsense.
- **The wrong fact's value:** asked a question never told, H names the value of the fact it was told 19-25% of the
  time ("My teacher's name is Amy." ... "Your cat's name is Amy.").
- **No "I don't know":** H never learned it, though a sixth of the practice rows end with it.
- **Out of reach:** after six ordinary turns the fact is further back than the copy path reaches (220 characters in
  practice), so 0% there is by design, not a failure of learning.

## What it means for v1

- The GRU with the copy path is the better of the two at told facts, as on every conversation mark.
- Told facts are not yet reliable at this size and practice. D3b (running, 4,000 updates) asks whether more practice
  fixes it. If it does not, v1 needs fact slots (Gemini's native memory) on the GRU core, tested in Stage 2.
- Facts beyond a few turns need sleep (D4, not yet run) or fact slots in any case.

My predictions (H / L2dt): FT1 70/60%, FT2 45/40%, FT3 60/55%, FT4 35/35%, FT5 70/65%, FT6 55/50%. I was too
optimistic about every fact mark.
