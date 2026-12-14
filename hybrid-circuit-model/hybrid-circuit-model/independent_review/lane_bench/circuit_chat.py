"""Type to a trained CL1 network (15 December 2026).

circuit_lang.py trains and tests the networks; this only loads one and passes lines to it. Each line you type is
given to the network as "Q: <line>", and it writes its reply one character at a time, each its own first choice,
until it ends the line. Its state runs on from line to line, as in a session. An empty line starts a new session
(the network is given the empty line that ends a session, as in its practice text).

The network has only ever read talk_world.py's small world: names of a dog, cat, sister, brother, friend and
teacher; a favourite colour and food; where you live; a ball under the left, middle or right cup and swaps of two
cups; who is in which room; how many apples, books, coins, marbles, pens, shells, stamps or cards you have; a light
and its switch; and a few polite lines. Outside that world its replies mean nothing.

usage (from lane_bench/):
  python -I -B -u circuit_chat.py --arm TH --seed 1                     type lines; Ctrl-Z then Enter (Windows) or
                                                                        Ctrl-D ends
  python -I -B -u circuit_chat.py --arm TH --seed 1 --lines "Hello.|My dog's name is Rex.|What is my dog's name?"
  python -I -B -u circuit_chat.py --arm TH --seed 1 --net path/to/TH_s1.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import talk_world as tw  # noqa: E402


class Talker:
    """A loaded arm and its running state."""

    def __init__(self, arm):
        self.arm, self.dev = arm, arm.dev
        self.st = arm.start(1)

    def _feed(self, ids):
        x = torch.tensor([ids], dtype=torch.long, device=self.dev)
        lg, self.st = self.arm.run(x, self.st)
        return int(lg[0, -1].argmax())

    def new_session(self):
        self._feed([0])                                      # the empty line that ends a session

    def reply(self, line, max_len=80):
        bad = sorted({c for c in line if c not in tw.CHARS})
        if bad:
            return None, bad
        nxt, out = self._feed(list(tw.encode(f"Q: {line}\nA: ").astype(np.int64))), []
        while nxt != 0 and len(out) < max_len:
            out.append(nxt)
            nxt = self._feed([nxt])
        self._feed([0])
        return tw.decode(out), []


def load(arm_name, seed, dev, path=None):
    X = tw.readers(seed, cl.B, cl.CAL_T + 1)
    arm = cl.Arm(arm_name, seed, dev, cal=torch.from_numpy(X[:cl.CAL_B, :cl.CAL_T].astype(np.int64)))
    arm.net.load_state_dict(torch.load(path or cl.net_path(arm_name, seed), map_location=dev))
    return arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=cl.ARMS, default="TH")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--net", default=None, help="the trained network's file, if it is not where circuit_lang.py saves it")
    ap.add_argument("--lines", default=None, help="lines to type, separated by |; an empty one starts a new session")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if a.gpu and torch.cuda.is_available() else "cpu"
    cl.fast(False)
    with torch.no_grad():
        t = Talker(load(a.arm, a.seed, dev, a.net))
        if a.lines is not None:
            lines = a.lines.split("|")
        else:
            print(f"{a.arm}, seed {a.seed}, {t.arm.numbers:,} numbers. Type a line and press Enter. An empty line "
                  "starts a new session.", flush=True)
            lines = (ln.rstrip("\n") for ln in sys.stdin)
        for line in lines:
            line = line.strip()
            if not line:
                t.new_session()
                print("(new session)", flush=True)
                continue
            out, bad = t.reply(line)
            if out is None:
                print(f"   (it has never seen these characters: {' '.join(bad)}; letters and . , ? ! ' : only)", flush=True)
            elif a.lines is not None:
                print(f"Q: {line}\nA: {out}", flush=True)
            else:
                print(f"A: {out}", flush=True)


if __name__ == "__main__":
    main()
