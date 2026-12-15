"""CL7, the one revision its pass marks allow (15 December 2026). Written by Claude (an AI assistant made by Anthropic).
Pass marks: pass_marks_cl7_links_that_loop.txt, ONE REVISION and NOTE 1.

This script is run only if NOTE 1's condition holds for an arm: its loop cells' drives stayed small, or its reset
line's pull at session ends stayed under 10%. It runs circuit_lang7.py's arms again with one thing changed: the new
numbers (the loop cells' and the reset line's) step at 0.002, and everything else steps as before (the circuit's
numbers at CL3's rate, the rest of the bank at the rate CL6 chose). The practice, the tests, the marks and the
digest are circuit_lang7.py's own, called from here; nothing in that script is changed. Results go to
results/circuit_lang7r/ and the networks to a folder of their own, so the first runs' files stay as they are.

usage (from lane_bench/):
  python -I -B -u circuit_lang7r.py check
  python -I -B -u circuit_lang7r.py all [--jobs 3] --arms CFB,CFL       only the arms NOTE 1's condition holds for
  python -I -B -u circuit_lang7r.py run --arm CFB --seed 1
  python -I -B -u circuit_lang7r.py digest
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import circuit_lang7 as c7  # noqa: E402

OUT = HERE / "results" / "circuit_lang7r"
NEW_RATE = 0.002                                             # NOTE 1: the lower of the two rates CL5 starts ordinary weights at
NEW = ("l_", "r_")                                           # the new numbers' names in the bank: the loop cells', the reset line's


class Arm(c7.Arm):
    """circuit_lang7's arm with the new numbers in an Adam group of their own, stepping at NEW_RATE."""

    def groups(self, lr0):
        out = super().groups(lr0)
        if self.name not in c7.ARMS:
            return out
        new = [p for n, p in self.net.links.named_parameters() if n.startswith(NEW)]
        ids = {id(p) for p in new}
        out[-1] = dict(params=[p for p in out[-1]["params"] if id(p) not in ids], lr=lr0, scale=1.0)
        return out + [dict(params=new, lr=NEW_RATE, scale=NEW_RATE / lr0)]


class as_revision:
    """While this is open, circuit_lang7's functions build this script's arm and write to this script's folders."""

    def __enter__(self):
        self.keep = (c7.Arm, c7.OUT, c3.NETS)
        c7.Arm, c7.OUT, c3.NETS = Arm, OUT, c3.NETS / "cl7r"
        return self

    def __exit__(self, *exc):
        c7.Arm, c7.OUT, c3.NETS = self.keep
        return False


def run(name, seed, dev, tag="", stop=None):
    with as_revision():
        c7.run(name, seed, dev, c7.OWN_RATE, tag, stop)
        p = c7.OUT / (f"{tag}{name}_s{seed}" + (f"_lr{c7.OWN_RATE:g}" if tag else "") + ".json")
        r = json.loads(p.read_text())
        r["new_lr"] = NEW_RATE
        p.write_text(json.dumps(r, indent=1))


def digest():
    with as_revision():
        c7.digest()
        p = c7.OUT / "digest.txt"
        head = (f"THE ONE REVISION (circuit_lang7r.py; {c7.MARKS}, NOTE 1): the same arms, the new numbers stepping at "
                f"{NEW_RATE:g} in place of {c7.OWN_RATE:g}. Everything below is circuit_lang7.py's digest of these runs.\n\n")
        p.write_text(head + p.read_text())
        print(head, flush=True)


def launch(specs, jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo, live, bad = list(specs), [], 0
    first = HERE / "results" / "circuit_lang7" / "card.json"  # the first runs' reading of the card serves here too
    if first.exists():
        card = json.loads(first.read_text())
        jobs = max(1, min(jobs, int(card["free_gb"] // (max(card["peak_gb"].values()) + c7.ROOM_GB))))
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    while todo or live:
        while todo and len(live) < jobs:
            a, s = todo.pop(0)
            log = open(OUT / "logs" / f"{a}_s{s}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang7r.py"), "run", "--arm", a, "--seed", str(s)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, f"{a}_s{s}"))
        time.sleep(5)
        for item in list(live):
            p, log, name = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                bad += p.returncode != 0
                print(f"{time.strftime('%H:%M:%S')} ended rc={p.returncode} {name}; {len(todo)} waiting, {len(live)} "
                      f"running", flush=True)
    print(f"{time.strftime('%H:%M:%S')} all ended; {bad} with a non-zero return code", flush=True)


def check():
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    X, _, _ = c3.practice_text(5, 2)
    cal = torch.from_numpy(X[:16, :c3.CAL_T3].astype(np.int64))
    good1, note1 = True, []
    for n in c7.ARMS:
        a, b = Arm(n, 2, "cpu", target=150_000, cal=cal), c7.Arm(n, 2, "cpu", target=150_000, cal=cal)
        g = a.groups(c7.OWN_RATE)
        new = sum(p.numel() for p in g[-1]["params"])
        want = sum(p.numel() for k, p in a.net.links.named_parameters() if k.startswith(NEW))
        ids = [id(p) for grp in g for p in grp["params"]]
        good1 &= len(g) == 3 and g[-1]["lr"] == NEW_RATE and abs(g[-1]["scale"] - NEW_RATE / c7.OWN_RATE) < 1e-12 \
            and g[1]["lr"] == c7.OWN_RATE and g[0]["lr"] == c7.c6.circuit_rate() and new == want > 0 \
            and len(ids) == len(set(ids)) == len(a.live) and len(b.groups(c7.OWN_RATE)) == 2 \
            and all(torch.equal(p, q) for p, q in zip(a.net.parameters(), b.net.parameters()))
        note1.append(f"{n}: {new:,} new numbers")
    tell("1. each arm is circuit_lang7's own network, and Adam is given its numbers in three groups that hold every "
         "trained number once: the circuit's at CL3's rate, the bank's old numbers at CL6's, the new ones at 0.002",
         good1, "; ".join(note1))
    keep_all = (cl.TEST_B, cl.TEST_CHARS, c3.B, c3.L, c3.UPDATES, c3.TARGET, c3.NETS, c7.SEEDS)
    good2, note2 = False, ""
    with tempfile.TemporaryDirectory() as tmp:
        globals()["OUT"] = Path(tmp) / "res_r"
        c3.NETS, cl.TEST_B, cl.TEST_CHARS = Path(tmp) / "nets", 8, 3000
        c3.B, c3.L, c3.UPDATES, c3.TARGET, c7.SEEDS = 8, 64, 100, 120_000, (1,)
        first = (c7.Arm, c7.OUT)
        try:
            run("CFB", 1, "cpu")
            digest()
            r = json.loads((OUT / "CFB_s1.json").read_text())
            txt = (OUT / "digest.txt").read_text()
            good2 = r["new_lr"] == NEW_RATE and "fresh_noloop" in r and txt.startswith("THE ONE REVISION") and "L1 (CFB)" in txt \
                and (c3.NETS / "cl7r" / "cl7_CFB_s1.pt").exists() and not (c3.NETS / "cl7_CFB_s1.pt").exists() \
                and (c7.Arm, c7.OUT) == first and c3.NETS == Path(tmp) / "nets"
            note2 = f"practice bits at update 100: {r['log'][0]['bits']}"
        finally:
            globals()["OUT"] = HERE / "results" / "circuit_lang7r"
            cl.TEST_B, cl.TEST_CHARS, c3.B, c3.L, c3.UPDATES, c3.TARGET, c3.NETS, c7.SEEDS = keep_all
    tell("2. a toy run goes end to end through circuit_lang7's own practice, tests and digest, writes to this script's "
         "folders only, and leaves circuit_lang7 as it was", good2, note2)
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=c7.ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--arms", default=None, help="the arms NOTE 1's condition holds for, for example CFB,CFL")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed, dev, a.tag, a.stop)
    elif a.cmd == "all":
        assert a.arms, "say which arms: --arms CFB,CFL"
        arms = tuple(a.arms.split(","))
        assert set(arms) <= set(c7.ARMS), f"arms are {c7.ARMS}"
        launch([(arm, s) for arm in arms for s in c7.SEEDS if not (OUT / f"{arm}_s{s}.json").exists()], a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
