#!/usr/bin/env python3
"""V1's sample session typed again on a processor, to each of its three seeds: as it is, with its links wiped at
every line end, and with the bank cut.

Written by Claude (an AI assistant made by Anthropic) on 16 December 2026, for the paper on V1. It is a look and
not a test: thirteen lines, typed by the scripts' own `say`. It trains nothing and changes nothing. It answers two
questions the paper asks:

  1. Do the finished networks give the same replies on another machine? Each seed's result file records the
     thirteen replies it gave on the graphics card that trained it ("sample"). This script types the same lines
     on a processor and counts the replies that are the same to the character.
  2. What does a network say with its links wiped? The fixed test gives the scores (fresh_wiped, fresh_cut in the
     result files); this shows the replies themselves.

It also holds each reply to the right reply by the text's own rule (desk_world.reread).

usage, from anywhere:
  python -I -B v1_sample_on_cpu.py --nets FOLDER [--out FILE.json]

FOLDER holds v1_run2_CF_s1.pt, v1_run2_CF_s2.pt and v1_run2_CF_s3.pt (not in the repository: see hf_v1/README.md).
What it printed on 16 December 2026 is in ../counts/v1_sample_cpu_16_dec.json.
"""
import argparse
import json
import sys
from pathlib import Path

LB = Path(__file__).resolve().parents[2]          # .../independent_review/lane_bench
if str(LB) not in sys.path:
    sys.path.insert(0, str(LB))

import torch

import circuit_lang as cl
import circuit_lang3 as c3
import circuit_v1 as v1
import circuit_v1_long as vl
import desk_world as dw


def with_flag(arm, flag, lines):
    setattr(arm.net, flag, True)
    try:
        return cl.say(arm, lines)
    finally:
        setattr(arm.net, flag, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", required=True, help="the folder that holds the three network files")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    c3.NETS = Path(a.nets)
    out = {}
    for s in (1, 2, 3):
        recorded = json.loads((LB / "results" / "circuit_v1" / "run2" / f"CF_s{s}.json").read_text())["sample"]
        arm = vl.load("run2", "CF", s)
        lines = list(v1.SAMPLE)
        said = cl.say(arm, lines)
        right = [dw.reread("".join(f"Q: {q}\nA: {r}\n" for q, r in zip(lines[: i + 1], said[: i + 1])))[-1][1]
                 for i in range(len(lines))]
        out[s] = dict(lines=lines, said=said, recorded=recorded, same=sum(x == y for x, y in zip(said, recorded)),
                      right=right, n_right=sum(x == y for x, y in zip(said, right)),
                      wiped=with_flag(arm, "wipe", lines), cut=with_flag(arm, "cut_links", lines))
        print(f"seed {s}: {out[s]['same']} of {len(lines)} replies are the same as the ones recorded on the training "
              f"machine; {out[s]['n_right']} of {len(lines)} are the right reply by the text's rule", flush=True)
    v1.unpoint()
    for i, q in enumerate(out[1]["lines"]):
        print(f"{i + 1:2d} you: {q}")
        for s in (1, 2, 3):
            print(f"     seed {s}: {out[s]['said'][i]!r}   wiped: {out[s]['wiped'][i]!r}   cut: {out[s]['cut'][i]!r}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
