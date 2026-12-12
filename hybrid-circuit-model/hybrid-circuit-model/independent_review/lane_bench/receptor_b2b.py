"""B2b: the receptor bank and four gates with more practice (11 December 2026).
Marks and predictions, written before this script ran: pass_marks_receptor_b2b.txt.

Adds one arm to receptor.py, without changing that file:
  RBG4  four gate signals a node (as G4, with G4's inner points) and the receptor bank on top (as RB)
Every other arm is receptor.py's own.

usage:
  python -I -B -u receptor_b2b.py selftest
  python -I -B -u receptor_b2b.py <run> --arm 0|RB|G4|RBG4 --updates 4000 [--seed 1] [--out folder] [--threads 2]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import receptor as R  # noqa: E402

_layout, _build = R.layout, R.build


def layout(arm):
    if arm == "RBG4":
        return 4, R.R_BANK, 6.0, 6.0
    return _layout(arm)


def build(run, arm, seed, dev, hid=R.BASE_HID):
    if arm != "RBG4":
        return _build(run, arm, seed, dev, hid)
    exp, sub, name, make = R.s1.maker(run, dev)
    R.torch.manual_seed(seed)                                 # the same order of events as step1.build
    task = make()
    n_hid = R.match_hid("G4", task.n_in, task.n_out, hid)[0]
    net = R.ArmNet(task.n_in, n_hid, task.n_out, seed, dev, lit=task.lit, arm=arm)
    return exp, sub, name, task, net, n_hid


R.layout = layout
R.build = build
R.ARMS = R.ARMS + ("RBG4",)


def selftest():
    torch = R.torch
    ok = True
    for run in ("e2.level", "e2.pulse", "e2.binary", "e2.labelled"):
        _, _, _, task, g4, h = build(run, "G4", 1, "cpu")
        _, _, _, _, rb, h2 = build(run, "RBG4", 1, "cpu")
        D0 = g4.D
        same = (h == h2 and torch.equal(rb.gc.w_up[:, :D0], g4.gc.w_up) and torch.equal(rb.gc.w_dn[:, :D0], g4.gc.w_dn)
                and torch.equal(rb.gc.a[:D0], g4.gc.a) and torch.equal(rb.gc.b[:D0], g4.gc.b)
                and torch.equal(rb.gc.c, g4.gc.c))
        thr = (-rb.gc.b[D0:] / rb.gc.a[D0:]).detach().view(task.n_in, R.R_BANK)
        thr_ok = torch.allclose(thr, torch.tensor([(k + 0.5) / 8 for k in range(8)], dtype=thr.dtype).expand_as(thr))
        bank_links = 2 * (task.n_out + h) * R.R_BANK * task.n_in
        links_ok = rb.size() == g4.size() + bank_links
        good = same and thr_ok and links_ok
        ok = ok and good
        print(f"{'ok  ' if good else 'FAIL'} {run:12s} RBG4: {h} inner points, links {rb.size():,} = G4's {g4.size():,} "
              f"+ bank {bank_links:,}; other numbers as G4's {same}; thresholds {thr_ok}", flush=True)
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        R.torch.set_num_threads(2)
        sys.exit(selftest())
    R.main()
