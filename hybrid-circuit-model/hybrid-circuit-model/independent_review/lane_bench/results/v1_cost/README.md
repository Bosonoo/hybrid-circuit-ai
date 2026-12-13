# v1 cost bench: what v1's candidate cores cost to train, and to run at home

Written Sunday 13 December 2026, 5:25 pm Sydney time, by Claude (an AI assistant made by Anthropic), from
`digest.txt` in this folder. Script: `v1_cost_bench.py`. No pass marks: this run measures speed and memory only, on
random characters, to price v1's training before any of the USD 200 is spent. Ran on Modal at about 5:10 pm, on an
L4, an A100 80GB and a card requested as an H100 that Modal ran on an H200. All three runs together cost about USD 1.

Gemini's two files (`native_mem_lm.py`, `native_mem_lm_v2.py`) were fetched unchanged from GitHub at commit
`fde966c`, and their sha256 was checked against the PC's copies.

## What was measured

Each core at four or three sizes, on characters (V = 64), with 64 streams x 256 characters an update:

- **L2:** the layered two-gate circuit with its notebook and copy path (`layered.py`), matmuls in bf16, with 2 and 4
  substeps a character (S).
- **HM:** Gemini's HybridMemoryCMOSLM, rev v2b: the same backbone plus delta-rule crossbars and engram slots.
- **GRU:** a 2-layer GRU, matched in size.
- **TF:** a 6-layer Transformer, matched in size: the conventional reference.

For each: training speed in characters a second, peak memory, and for L2 and the GRU the time to step one character
at batch 1 (what runs at home), in fp32 and bf16. For L2 at its two largest widths, a breakdown of where one
forward pass of its largest layer goes.

## Results

**Training cost on an H100-class card** (here an H200, assumed at USD 3.95 an hour):

| Core | About 2M | About 7M | About 27M | About 105M |
|---|---|---|---|---|
| L2, S = 2 | 205k chars/s | 189k | 95k (USD 12 per billion characters) | 57k (USD 19) |
| L2, S = 4 | 178k | 122k | 62k (USD 18) | 32k (USD 35) |
| HM, S = 2 | 71k | 67k | 34k (USD 33) | not run |
| HM, S = 4 | 67k | 57k | 28k (USD 39) | not run |
| GRU | 1,104k | 733k | 484k (USD 2) | 224k (USD 5) |
| TF | 1,556k | 1,521k | 1,009k (USD 1) | 449k (USD 2) |

- **The circuit costs about 5× a GRU and about 10× a Transformer per character at the same size.** At 27M the
  multiples are 5.1× and 10.7× (S = 2).
- **Gemini's memory model costs about 2.8× the plain circuit at 27M,** and 2.6-2.9× at 2M.
- **A circuit of 30-100M numbers can be trained on several billion characters within USD 200.** At 27M and S = 2,
  USD 100 buys about 8 billion characters. So the budget is not the limit for v1's language; the data, and how well
  the circuit improves with size, are.
- **Card choice.** The L4 is 3-12× slower than the H200 on the circuit. Only the smallest circuit is cheaper per
  character there (USD 3 against 5 per billion at 2M, S = 2); from 7M up the L4 costs 1.5-2.3× more per character.
  The A100 is 1.2-2.1× slower than the H200 and costs the same or up to 30% more per character. For v1, use
  H100-class cards.

**Where the time goes in the circuit.** One forward pass of the largest layer, at width 2048 on the H200:

| Part | Time | Share |
|---|---|---|
| Matmuls | 2.4 ms | 25% |
| Scan | 4.3 ms | 44% |
| Gates | 2.1 ms | 22% |
| Rest of the node update | 1.0 ms | 10% |

So 75% of the time goes on elementwise work. Each of those operations is cheap, but every one is a separate trip
through the card's memory. A single fused kernel for gates, node update and scan would cut that share several times.
This is the largest single saving available for v1's circuit training.

**Stepping one character at home** (batch 1, fp32, plain PyTorch without CUDA graphs; the range is over the four
sizes):

| Card | L2, S = 2 | L2, S = 4 | GRU |
|---|---|---|---|
| H200 | 6.0 ms | 10.0-10.5 ms | 0.13-0.20 ms |
| A100 | 6.4-6.9 ms | 11.2-12.2 ms | 0.18-0.37 ms |
| L4 | 10.7-11.5 ms | 19.0-20.2 ms | 0.34-1.8 ms |

bf16 gives the circuit the same times, and makes the GRU slower (0.5-3.7 ms).

The circuit's time does not grow with its size: it is the cost of launching many small operations (5 layers × S
substeps × several operations each), not of the arithmetic. On the owner's RTX 3070 laptop, S = 4 would sit at or
over the 20 ms tick.

**The same step recorded once as a CUDA graph and replayed** (`v1_step_bench.py`, on the L4, which is close to the
owner's laptop card; `step_digest_L4.txt`; the graph's logits were identical to the plain step's in every case):

| Core | About 2M | About 27M | About 105M |
|---|---|---|---|
| L2, S = 2 (fp32 / bf16) | 0.78 / 0.86 ms | 1.65 / 1.29 ms | 3.97 / 2.44 ms |
| L2, S = 4 (fp32 / bf16) | 1.41 / 1.46 ms | 3.12 / 2.31 ms | 7.76 / 4.63 ms |
| HM, S = 2 / S = 4 (fp32) | 0.92 / 1.51 ms | 1.73 / 2.85 ms | not run |
| GRU (fp32) | 0.04 ms | 0.47 ms | 1.67 ms |

So **v1's runtime must replay its one-tick step as a recorded CUDA graph** (as C2b and C2c already do for the eye). It
then steps a 27M circuit with Gemini's memory in under 3 ms of the 20 ms tick, and even a 105M circuit in under 5 ms
in bf16, leaving the rest of the tick for the eye and the hand. The graph changes no number the network computes.

## What it means for v1

- **Cost is not the limit.** USD 200 can train a circuit core 15-50× the size of today's 2M toys on billions of
  characters.
- **The open question is whether quality keeps up with size.** That is the v1 gate's item 4, the scaling curve. It
  needs a larger text file than the 19 MB one on the volume.
- **The home runtime needs CUDA graphs.** With them every candidate steps in 0.8-7.8 ms of the 20 ms tick on an L4.
- **A fused gates + node update + scan kernel** would make circuit training several times cheaper. It is worth
  writing before v1's main run if the circuit is chosen.
