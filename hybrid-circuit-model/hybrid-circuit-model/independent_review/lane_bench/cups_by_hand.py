"""Two ways to play the cups game in one stage, each set by hand (15 December 2026). Nothing here is trained or
scored as an arm: these are existence checks for the reasoning in pass_marks_cs2_loop_and_cups.txt and
pass_marks_cs2b_wide_loop.txt.

  links   circuit_state2.hand_set_cups: three loop cells hold the ball's place, and the whole next-place table sits
          in links made of two switches in series (one worked by a lane, one by a register cell)
  pairs   one looped layer (CS2b's LP shape): fifteen cells, one for each pair (this beat's symbol, the place before
          it). A cell is pulled up by its own symbol's lane and pulled down, harder, by every old pair that does not
          lead to its place and by the other lanes. No cell needs "this AND that" worked out for it beforehand.

usage (from lane_bench/):  python -I -B -u cups_by_hand.py
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_state as cs  # noqa: E402
import circuit_state2 as c2  # noqa: E402
import circuit_state2b as c2b  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402


def pairs_by_hand(seed=1, pull=0.3):
    net = c2b.make("SHELL", "LP", seed)
    NC, top, big = net.NC, len(net.widths), 30.0
    layer, out, d = net.layers[-1], net.Lout, net.Lout.d_in
    nxt = lambda e, s: int(cs.SWAP[e, s]) if e < 3 else s  # noqa: E731
    cells = [(e, s) for e in range(NC) for s in range(3)]   # cell p stands for (symbol e, the place s before it)
    with torch.no_grad():
        for p, (e, s) in enumerate(cells):
            layer.w_up[p], layer.w_dn[p], layer.w_bias[p], layer.w_leak[p], layer.c[p] = -big, -big, -big, -big, -big
            layer.w_up[p, e] = _logit(pull)                                  # its own symbol's lane
            for j in range(NC):
                if j != e:
                    layer.w_dn[p, j] = big                                   # any other lane
            for q, (e0, s0) in enumerate(cells):
                if nxt(e0, s0) != s:
                    layer.w_dn[p, NC + q] = big                              # an old pair that leads elsewhere
            thr = 0.4 if (e, s) == (3, 0) else 0.7                           # at rest: "a filler, the ball at cup 1"
            net.gate_a[top][p], net.gate_b[top][p] = 40.0, -40.0 * thr
        for k in range(3):
            out.w_up[k], out.w_dn[k], out.w_bias[k], out.w_leak[k], out.c[k] = -big, -big, -big, -big, -big
            for q, (e0, s0) in enumerate(cells):
                (out.w_up if nxt(e0, s0) == k else out.w_dn)[k, NC + q] = big
    return net, len(cells)


def main():
    ok = True
    for name, net, note in (("links", c2.hand_set_cups(), "3 loop cells and the two-switch links"),
                            ("pairs",) + (lambda r: (r[0], f"{r[1]} cells of one looped layer of {r[0].widths[-1]}"))(
                                pairs_by_hand())):
        b = cs.bench(net, "SHELL")
        cut = cs.bench(net, "SHELL", cut=True)[cs.FAR]
        lg = c2b.long_test(net, "SHELL")
        good = min(b.values()) == 100.0 and lg["perfect_streams"] == lg["streams"] and cut < 50.0
        ok &= good
        print(f"  [{'ok' if good else 'FAILED'}] {name}: {note}: bands {b}; 2,048 beats: {lg['all_pct']}% right, "
              f"{lg['perfect_streams']} of {lg['streams']} streams right throughout; loop cut {cut}%", flush=True)
    print("BOTH PLAY THE CUPS GAME" if ok else "A HAND-SET NETWORK FAILED", flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
