# The language experiment

Can a circuit made of conductances learn to predict text at all? This is the first test of that, on simple English. It was built and tested on 2 Dec 2026 and has not been run on real text yet.

## What is compared

All three are scored in bits per character on held-out text (the last 5% of the file, never trained on). Lower is better.

- **Floor:** letter-pair counts. It knows only which letter tends to follow which.
- **Circuit:** one dense gate-coupled circuit (`model/gpu_circuit.py`), trained by backprop through its exact steps.
- **Ceiling:** an ordinary recurrent network (a GRU) with as many trainable numbers as the circuit, trained on the same text in the same order for the same number of passes. In the pilot it is trained at two learning rates and the better run is the ceiling; the main runs use that rate.

## How text goes through the circuit

- **In:** each character has its own input node. While the character lasts (20 ms), a current is pushed into that node, the way commands push current into W and D.
- **Out:** each character has its own output node. The reader takes the output node with the highest voltage as the guess for the next character. For training, the voltages become probabilities through one number, beta: `p = softmax(beta * v_out)`. Nothing else sits between the circuit and the text.
- **Inside:** every weight is a conductance, every node is a capacitor, and every node other than the inputs is gated by every node's gate signal. Most nodes start quicker than a character and about 15% start slow, so they can hold context.
- **Step size:** training mixes 2 and 4 exact steps per character (10 ms and 5 ms), chosen at random for each update. The finished circuit is then tested at 8 steps per character, a step it never trained on. Without the mix, a circuit trained at one step size scored 1.25 bits per character at that step and 1.81 with the step halved, which breaks the rule that behaviour must not change when the step is halved.

## Pass marks

Proposed on 2 Dec 2026. Kayne confirms or edits them before the run starts, and they do not change after that.

1. **Beats the floor:** the circuit's held-out bits per character are below the letter-pair floor's.
2. **Closes half the gap:** (floor − circuit) / (floor − ceiling) is at least 0.5.
3. **Step check:** at 8 steps per character, held-out bits per character differ from the 4-step figure by no more than 10% of what the circuit gained over the floor.
4. **Three seeds:** marks 1 to 3 hold for all three seeds at the main size.

The launcher stops after the pilot if the pilot circuit does not beat the floor. A failed mark is a result and is kept.

## Stages

| Stage | What runs | Expected time |
|---|---|---|
| Dry run | 40 updates at the pilot size, to check speed and GPU memory | 1 min |
| Pilot | 2,048-node circuit (8 million links), 3 passes, seed 42 | about 29 min |
| Pilot ceiling | GRU of the same size at two learning rates | a few minutes |
| Dry run, main size | 20 updates at 4,096 nodes | 1 min |
| Main, seeds 42, 43, 44 | 4,096-node circuit (34 million links), 3 passes, then its ceiling | about 77 min each |

About 4.4 hours in all, with the first answer about 35 minutes in. With `--passes 2` it is about 3 hours. The times come from speeds measured on the RTX 4080 SUPER on 2 Dec 2026: 33,000 characters a second at the pilot size and 12,500 at the main size, using up to 6.7 GB of the card. Each dry run stops the launcher if the GPU is slower or fuller than that, which usually means something else is using it.

## Running it

Use the LFM3 environment's Python (it has PyTorch), with `-I`:

    <lfm3 venv python> -I lang/run_all.py --download

`--download` fetches the text the first time: `TinyStories-valid.txt`, 19,447,282 bytes, from the Hugging Face dataset `roneneldan/TinyStories` (licence CDLA-Sharing-1.0; short stories written by GPT-3.5 and GPT-4). Without that flag the launcher refuses to start if the text is missing. The size is checked after the download.

- **Stopping and carrying on:** stop it at any time. The same command carries on: finished stages are skipped, and a circuit run restarts from its latest checkpoint (saved every 10 minutes and after each pass).
- **One copy at a time:** a second start while one is running is refused and changes nothing.
- **Progress:** `run_all.py --status` shows each stage's state and runs nothing. `runs/lang_logs/launcher.log` records what the launcher did and when.
- **The report:** `runs/lang_report.md` is written by the launcher after every stage, from the result files. It has the pass marks, every score, the step check, the text each model wrote, and fingerprints of the code.
- **Sleep:** while the launcher runs it asks Windows not to go to sleep. That ends when it ends.
- **Where things go:** results in `runs/lang_<stage>.json` and `runs/lang_summary.json`; each stage's output in `runs/lang_logs/<stage>.log`. The text and the checkpoints go beside the git repo, in `data/tinystories/` and `data/lang_runs/` (about 0.4 GB per main run).
- **Options:** `--passes 2` shortens every stage; `--keep-going` runs the main stages even if the pilot fails; `--scale tiny --text FILE` runs everything in a few minutes on any text file, to test the plumbing.
- **Handing the run to someone else:** `lang/RUN_HANDOFF.md` has the full instructions.

## What was tested on 2 Dec 2026

Only the plumbing, on a 400 KB stand-in text of made-up template stories. These are not results about English.

- Every stage ran through the launcher at tiny scale; a second run skipped them all; a stopped run carried on from its checkpoint.
- A 384-node circuit went from 4.3 to 1.46 bits per character in 2.4 minutes (floor 2.88), and scored 1.457, 1.460 and 1.495 at 2, 4 and 8 steps per character.
- At tiny scale over 3 passes the circuit closed 72–80% of the gap to the ceiling on that text.

## Limits to keep in mind

- The circuit's own settings (learning rate, starting values, share of slow nodes) were chosen once and are not tuned. The ceiling gets two learning rates.
- Training keeps the state in 32-bit numbers for speed. The exactness checks in `tests/test_gpu_circuit.py` use 64-bit.
- The wiring is dense: every node gates every node.
- The currents pushed into the input nodes are ideal sources, as the command currents are in W1.
