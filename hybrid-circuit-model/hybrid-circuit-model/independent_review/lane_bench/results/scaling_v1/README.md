# F2 at v1 scale: the circuit against the GRU as both grow (13 December 2026)

Written 13 December, 09:40 UTC (8:40 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_f2_scaling_v1.txt`. Code: `scaling_v1.py` (sha256 ef868531...).
Ran on three Modal H100s, 07:21-09:09 UTC, after the owner approved the TinyStories-train download (1.92 GB,
CDLA-Sharing-1.0; kept on the Modal volume only). `digest.txt` was made on Modal and copied here with its sha256 checked
(a2d951ea..., 1,544 bytes). Results, logs and networks stay on the volume, under `scaling_v1/` and `work_scaling/`.

## What ran

The layered two-gate circuit (L2, four layers, no notebook) and a one-layer GRU matched to it in size, at about 2.1M,
7.4M and 28M numbers. Each trained on the same 400 million characters of TinyStories-train, one seed. The learning
rates were fixed in advance: 0.02 for the circuit, 0.002 for the GRU, at every size.

## Result

| Size | Circuit (L2) | GRU | Gap |
|---|---|---|---|
| 2.1M | 1.2088 | 1.1055 | +0.103 |
| 7.4M | 1.1641 | 1.0013 | +0.163 |
| 28M | 1.1523 | 1.0851 | +0.067 |
| 28M GRU at lr 0.0005 (F2b) | | 0.9178 | +0.235 |

Held-out bits a character on the same held-out text as `scaling_check.py`.

- **SC0 fails** (the run's validity mark): the GRU gained only 0.020 bits from 2.1M to 28M, because its 28M size
  under-trained at the shared learning rate. **So SC2, the v1 gate's item 4, gets no verdict**, by the run's own rule.
- **SC1 fails:** the circuit gained 0.045 bits from 2.1M to 7.4M, but only 0.012 from 7.4M to 28M (0.02 needed).
- F2b (`results/f2b_gru_shape/`) trained the 28M GRU at a quarter of the learning rate: 0.918 bits, 0.235 better than
  the 28M circuit.

## What it means

- The circuit's own curve flattens: four times the numbers bought 0.012 bits. Its learning rate was also never tuned
  by size, so this may say as much about the recipe as about the circuit.
- At every size the circuit is behind a GRU of the same size, by 0.07-0.24 bits a character, depending on how well the
  GRU was trained.
- None of this changes v1's core, which the gate's item 1 had already settled (the GRU). It does mean a circuit-core v1
  would need a learning-rate sweep at size before its training could be budgeted.
- My predictions were SC0 90%, SC1 70%, SC2 40%.
