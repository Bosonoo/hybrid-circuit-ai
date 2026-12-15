"""CL7: how much of the bank's drive comes from the loop cells (15 December 2026).
Written by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_cl7_links_that_loop.txt, NOTE 1.

NOTE 1 makes the one revision CL7 is allowed depend on a number: over 16 readers x 2,048 characters from rest, the
part of the key lines' drive that comes from the loop cells, as a share of the whole drive (root-mean-square, both
centred within a head, because a head's key lines compete and a shift of them all changes nothing). This script
measures it from the saved networks of circuit_lang7.py. It changes no network and no result file of CL7's.

How: the key lines' drive is what it is without the loop cells plus what the loop cells add, and the first part
does not depend on the bank at all (it comes from the character arriving and from layers 1 and 2, which sit below
the bank). So the text is read twice, once as the network is and once with the loop cells' outputs set to nothing,
and the difference of the two drives is the loop cells' part.

usage (from lane_bench/, on the machine that holds the networks):
  python -I -B -u circuit_lang7_look.py                    every saved network of the arms with the loop
  python -I -B -u circuit_lang7_look.py --arms CFB --seeds 1,2,3
  python -I -B -u circuit_lang7_look.py check              selftest (toy networks made here, on the processor)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang3 as c3  # noqa: E402
import circuit_lang7 as c7  # noqa: E402
import talk_world as tw  # noqa: E402

SMALL = 0.10                                                 # NOTE 1: under this share on every seed, the drives "stayed small"
READERS, CHARS = 16, 2048


def share(net, text):
    """The loop cells' share of the key lines' drive over the text (both centred within a head), the mean change
    they make to a head's write strength, and the mean size of their output weights. The network is left as it was."""
    assert net.links.loop, "this arm has no loop cells"
    cen = lambda v: v - v.mean(-1, keepdim=True)  # noqa: E731
    with torch.no_grad():
        whole, base = {}, {}
        net(text, net.start(text.shape[0]), whole)
        keep = net.links.l_out.clone()
        net.links.l_out.zero_()
        try:
            net(text, net.start(text.shape[0]), base)
        finally:
            net.links.l_out.copy_(keep)
        loop = cen(whole["key_drive"] - base["key_drive"])
        return dict(key_share=round(float(loop.pow(2).mean().sqrt() / cen(whole["key_drive"]).pow(2).mean().sqrt()), 4),
                    strength_change=round(float((whole["strength"] - base["strength"]).abs().mean()), 4),
                    out_weight=round(float(keep.abs().mean()), 4))


def look(arms, seeds, dev="cpu"):
    rows = {}
    for a in arms:
        for s in seeds:
            p = c7.net_path(a, s)
            if not p.exists():
                continue
            arm = c7.Arm(a, s, dev)
            arm.net.load_state_dict(torch.load(p, map_location=dev))
            arm.net.eval()
            text = torch.from_numpy(tw.readers(s, READERS, CHARS + 1)[:, :CHARS].astype(np.int64)).to(dev)
            rows[f"{a}_s{s}"] = share(arm.net, text)
            print(f"  {a} s{s}: {rows[f'{a}_s{s}']}", flush=True)
    for a in arms:
        got = [rows[f"{a}_s{s}"]["key_share"] for s in seeds if f"{a}_s{s}" in rows]
        if len(got) == len(seeds):
            print(f"  {a}: the loop cells' share of the key lines' drive is {got}; under {SMALL:g} on every seed "
                  f"(\"stayed small\", NOTE 1): {'YES' if all(v < SMALL for v in got) else 'NO'}", flush=True)
        else:
            print(f"  {a}: {len(got)} of {len(seeds)} seeds' networks are here: nothing is said yet", flush=True)
    c7.OUT.mkdir(parents=True, exist_ok=True)
    (c7.OUT / "loop_share.json").write_text(json.dumps(rows, indent=1))
    return rows


def check():
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    X, _, _ = c3.practice_text(5, 2)
    cal = torch.from_numpy(X[:16, :c3.CAL_T3].astype(np.int64))
    arm = c7.Arm("CFB", 2, "cpu", target=150_000, cal=cal)
    text = torch.from_numpy(X[:4, 300:556].astype(np.int64))
    none = share(arm.net, text)
    with torch.no_grad():
        arm.net.links.l_out.normal_(0.0, 0.05)
    some = share(arm.net, text)
    before = arm.net.links.l_out.clone()
    with torch.no_grad():
        arm.net.links.l_out.mul_(10.0)
    more = share(arm.net, text)
    tell("1. loop cells that drive nothing have no share; the share grows as their output weights grow and stays "
         "under one; and the network is left as it was", none["key_share"] == 0.0 and none["strength_change"] == 0.0
         and 0.0 < some["key_share"] < more["key_share"] < 1.0 and some["strength_change"] > 0.0
         and torch.equal(arm.net.links.l_out, before * 10.0),
         f"shares {none['key_share']}, {some['key_share']}, {more['key_share']}")
    try:
        share(c7.Arm("CFR", 2, "cpu", target=150_000, cal=cal).net, text)
        refused = False
    except AssertionError:
        refused = True
    tell("2. an arm without loop cells is refused", refused)
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="look", choices=["look", "check"])
    ap.add_argument("--arms", default="CFB,CFL")
    ap.add_argument("--seeds", default=",".join(str(s) for s in c7.SEEDS))
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    arms = tuple(a.arms.split(","))
    assert all(c7.PARTS[x][0] for x in arms), "only CFB and CFL have loop cells"
    look(arms, tuple(int(s) for s in a.seeds.split(",")))


if __name__ == "__main__":
    main()
