# Checkpoint inventory

The local folder is `~/Documents/data/chatgpt-v1/`, or the
`chatgpt-v1` subdirectory of `TALK_DATA`. Model files and checksums stay
off the public branch. The original six starting checkpoints remain in
the project's existing data folder. They are separate from this inventory.

| Filename | Contents | Count |
|---|---|---:|
| `cf1_{M,H}_fixed_s{1,2,3}.pt` | Practice from fixed word lists | 6 |
| `cf1_{M,H}_fresh_s{1,2,3}.pt` | Practice including newly made words | 6 |
| `cf1r_{M,H}_s{1,2,3}.pt` | Complete revised model including the frozen base | 6 |
| `cf2_{M,H}_s{1,2,3}_o{0,1,2,3}_one.pt` | Separate first-night model for each synthetic owner | 24 |

`M` is the circuit. `H` is the separate GRU comparison. The local window
uses just one `cf1r_M` model and the original character vocabulary.
Closing it discards the live state. It never changes the weights.

## Local check

From `lane_bench` with PyTorch installed, run
`python -I -B cg_verify_archive.py`. To select another folder use
`--root PATH`. Only load model files you trust. The check uses weights-only
deserialization on CPU. It performs no training and does not run the
network on user input.

The [checklist](../../pass_marks_cg_archive.txt) separates verification during
transfer from internal consistency. During retrieval each
file is compared with its source using SHA-256. The offline checker compares
the recorded identities, tensor shapes, finite values and frozen weights.
It also checks that each first-night model differs from its starting point
and from the other three synthetic owners in its group.
The checks cannot establish training quality or reconstruct a missing dataset.

Use `--available` during a partial transfer. It allows missing first-night
files and never produces a final verdict. Use `--record` only to create a
new counts-only summary where none exists. The public results themselves
can be checked without any of these models using
`python -I -B cg_verify_results.py`.
