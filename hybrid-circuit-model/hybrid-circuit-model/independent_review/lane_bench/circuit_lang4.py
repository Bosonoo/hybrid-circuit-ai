"""CL4 (15 December 2026): how much text practice sees at once. Pass marks: pass_marks_cl4_practice_window.txt.

CL1 found that the two arms that learn talk_world.py's typed conversations both lose replies with the distance since
a thing was told: about 70% right after one or two turns, about 25% after eleven or more. Practice in CL1 to CL3
shows the learner 256 characters at a time, about four turns. The state is carried on from one stretch to the next,
but what the learner is shown about cause and effect stops at the edge of the stretch: it is never shown that a
reply depended on something told ten turns before.

This script changes one thing: the same circuit, the same number of characters an update (16,384), read as fewer
readers over a longer stretch.

  W256    64 readers x 256 characters: CL3's own runs of the arm, not run again.
  W1024   16 readers x 1,024 characters, about seventeen turns.

A reader is put back to rest with a chance, each update, that keeps the same 8,000 characters or so between
restarts. Everything else is circuit_lang3.py's: the circuit, its start, the trim, Adam, the schedule, the tests.
Two arms are run: C, the cascade, and CH, the cascade with memory cells (pass marks).

usage (from lane_bench/):
  python -I -B -u circuit_lang4.py check
  python -I -B -u circuit_lang4.py run --arm C --seed 1 --lr 0.125 [--tag pilot --stop 600] [--fast]
  python -I -B -u circuit_lang4.py pilot --arm C,CH [--jobs 3]  two short runs an arm, then the rates the marked runs use
  python -I -B -u circuit_lang4.py all --arm C,CH [--jobs 3]    three marked runs an arm in one queue, then the digests
  python -I -B -u circuit_lang4.py digest --arm C
  python -I -B -u circuit_lang4.py cross                        C against CH on each stretch, and the marks between them
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import talk_world as tw  # noqa: E402

OUT = HERE / "results" / "circuit_lang4"
CL3_OUT = c3.OUT
MARKS = "pass_marks_cl4_practice_window.txt"
SEEDS = c3.SEEDS
WB, WL = 16, 1024                                            # readers and characters a stretch
W_RESTART = c3.P_RESTART * WL / c3.L                         # the same characters between restarts, on average
PILOT_SEED, PILOT_STOP = c3.PILOT_SEED, c3.PILOT_STOP
STEP = c3.STEP
M_V0, W1_GAIN, W2_GAIN, W3_BITS = 10.0, 5.0, 10.0, 0.02      # the marks' numbers, as the pass marks give them
X1_GAIN, X2_GAIN = 5.0, 10.0                                 # CH against C on the long stretch (CL3's M1 and M5)


def wide():
    """Set circuit_lang3's practice to this script's stretch. The characters an update stay the same."""
    assert WB * WL == c3.B * c3.L or (c3.B, c3.L) == (WB, WL)
    c3.B, c3.L, c3.P_RESTART = WB, WL, W_RESTART


def tile(st, n):
    """A state of WB readers given to n readers: reader i gets the state of reader i mod WB."""
    k = -(-n // WB)
    if isinstance(st, dict):
        return {key: v.repeat(k, 1)[:n] for key, v in st.items()}
    return st.repeat(1, k, 1)[:, :n]


def net_path(name, seed):
    return c3.NETS / f"cl4_{name}_s{seed}.pt"


def run(name, seed, dev, lr0, tag="", stop=None):
    wide()
    OUT.mkdir(parents=True, exist_ok=True)
    arm, log, seconds, st = c3.practice(name, seed, dev, lr0, stop=stop)
    res = dict(arm=name, seed=seed, lr=lr0, updates=len(log) * 100, numbers=arm.numbers, size=arm.size, log=log,
               readers=WB, stretch=WL, seconds=round(seconds, 1),
               device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if not tag:
        st_all = tile(st, cl.TEST_B)
        res["fresh"] = cl.bench(arm, tw.PRACTICE_TURNS)
        res["long"] = cl.bench(arm, tw.LONG_TURNS)
        res["fresh_on"] = c3.bench_from(arm, tw.PRACTICE_TURNS, st_all)
        res["long_on"] = c3.bench_from(arm, tw.LONG_TURNS, st_all)
        res["sample"] = cl.say(arm, cl.SAMPLE)
        if name != "GRU":
            text = torch.from_numpy(tw.readers(seed, 16, 513)[:, :512].astype(np.int64)).to(dev)
            was, cl.FAST["on"] = cl.FAST["on"], False
            res["look_end"] = c3.look(arm.net, text)
            cl.FAST["on"] = was
        c3.NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), net_path(name, seed))
        torch.save(st, c3.NETS / f"cl4_{name}_s{seed}_state.pt")
    fname = f"{tag}{name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
    (OUT / f"{fname}.json").write_text(json.dumps(res, indent=1))
    tail = (f"from rest: told {res['fresh']['told']}% long {res['long']['told']}% bits {res['fresh']['bits']}; carried "
            f"on: told {res['fresh_on']['told']}% long {res['long_on']['told']}% bits {res['fresh_on']['bits']}") \
        if not tag else f"practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}"
    print(f"[{fname}] {tail}", flush=True)


# ------------------------------------------------------------------------------------ the pilot and the launcher
def cl3_rate(name):
    return json.loads((CL3_OUT / "rates.json").read_text())[name]


def pilot_rows(name):
    rows = []
    for p in sorted(OUT.glob(f"pilot{name}_s{PILOT_SEED}_lr*.json")):
        r = json.loads(p.read_text())
        ok = r["updates"] >= PILOT_STOP and r["log"]
        rows.append((r["lr"], r["log"][-1]["bits"] if ok else float("inf"), r["updates"], r["seconds"]))
    return sorted(rows)


def launch(specs, jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo, live, bad = list(specs), [], 0
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    while todo or live:
        while todo and len(live) < jobs:
            a, s, lr, tag, stop = todo.pop(0)
            name = f"{tag}{a}_s{s}" + (f"_lr{lr:g}" if tag else "")
            log = open(OUT / "logs" / f"{name}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang4.py"), "run", "--arm", a, "--seed", str(s),
                   "--lr", str(lr), "--fast"] + (["--tag", tag, "--stop", str(stop)] if tag else [])
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, name))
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


def pilot(names, jobs):
    """Each arm on the long stretch at the rate CL3 chose for it and at that rate over STEP, all in one queue. An
    arm's marked runs use the one with the lower practice loss over updates 501 to 600 (a run whose loss stops being
    a number counts as the worst)."""
    OUT.mkdir(parents=True, exist_ok=True)
    specs = []
    for name in names:
        base = cl3_rate(name)
        have = {lr for lr, *_ in pilot_rows(name)}
        specs += [(name, PILOT_SEED, lr, "pilot", PILOT_STOP) for lr in (base, round(base / STEP, 6)) if lr not in have]
    launch(specs, jobs)
    rates = OUT / "rates.json"
    got = json.loads(rates.read_text()) if rates.exists() else {}
    for name in names:
        rows = pilot_rows(name)
        for row in rows:
            print("  %s lr %g: %.4f bits (%d updates, %.0f s)" % ((name,) + row), flush=True)
        got[name] = min((bits, lr) for lr, bits, *_ in rows)[1]
        print(f"rate for the marked runs of {name} on the long stretch: {got[name]}", flush=True)
    rates.write_text(json.dumps(got))


# ------------------------------------------------------------------------------------ digest
def digest(name):
    wide_, short = {}, {}
    for s in SEEDS:
        for folder, into in ((OUT, wide_), (CL3_OUT, short)):
            p = folder / f"{name}_s{s}.json"
            if p.exists():
                into[s] = json.loads(p.read_text())
    lines = [f"CL4 (circuit_lang4.py; {MARKS}): the stretch of text practice sees at once. Arm {name} of circuit_lang3.py.",
             f"W256: {64} readers x 256 characters, CL3's own runs. W1024: {WB} readers x {WL} characters. The same "
             f"16,384 characters an update, 6,000 updates, the same text, tests and seeds.",
             "'told': questions about things the session told, per cent of replies right, every character the arm's "
             "first choice. 'from rest': every reader starts the test at rest; 'carried on': from the state practice "
             "stopped in. 'state threads': the mean of cups, count and light.", ""]
    rows = pilot_rows(name)
    if rows:
        best = min((bits, lr) for lr, bits, *_ in rows)[1]
        lines.append(f"The pilot on the long stretch (seed {PILOT_SEED}, not marked): practice bits a character over updates "
                     f"{PILOT_STOP - 99}-{PILOT_STOP}; '*' is the rate the marked runs use")
        lines += [f"  lr {lr:<7g} {bits:.4f}{' *' if lr == best else '  '}  ({upd} updates, {sec / max(upd, 1):.3f} s/update)"
                  for lr, bits, upd, sec in rows]
        lines.append("")
    lines.append("stretch seed     lr   bits | from rest: told not-told state-threads  long-told | carried on: told "
                 "long-told | s/update")
    for label, res in (("W256", short), ("W1024", wide_)):
        for s in SEEDS:
            r = res.get(s)
            if r is None:
                continue
            f, lg, fo, lo = r["fresh"], r["long"], r["fresh_on"], r["long_on"]
            lines.append(f"{label:7s} {s:4d} {r['lr']:6g} {f['bits']:6.4f} | {f['told']:15.2f} {f['untold']:8.2f} "
                         f"{c3.state_threads(f):13.2f} {lg['told']:10.2f} | {fo['told']:16.2f} {lo['told']:9.2f} | "
                         f"{r['seconds'] / max(r['updates'], 1):8.3f}")
    for title, key in (("by thread", "thread"), ("by the number of turns since it was last told or changed", "gap"),
                       ("by the number of changes since the thing was first told", "changes")):
        for test, tl in (("fresh", "fresh sessions"), ("long", "long sessions")):
            got = [(label, s, res[s][test][key]) for label, res in (("W256", short), ("W1024", wide_)) for s in SEEDS
                   if s in res]
            if not got:
                continue
            cols = list(got[0][2])
            lines += ["", f"Questions about things told, {tl}, from rest, {title}",
                      "stretch seed " + " ".join(f"{c:>7s}" for c in cols)]
            lines += [f"{label:7s} {s:4d} " + " ".join("      -" if d[c] is None else f"{d[c]:7.2f}" for c in cols)
                      for label, s, d in got]
    marks_at = (100, 300, 600, 1000, 2000, 3000, 4000, 5000, 6000)
    lines += ["", "Practice bits a character at each hundred of updates named (seed 1)",
              "stretch " + " ".join(f"{u:>6d}" for u in marks_at)]
    for label, res in (("W256", short), ("W1024", wide_)):
        if 1 in res:
            by = {row["update"]: row["bits"] for row in res[1]["log"]}
            lines.append(f"{label:7s} " + " ".join(f"{by[u]:6.3f}" if u in by else "     -" for u in marks_at))
    ends = [(s, wide_[s]) for s in SEEDS if s in wide_ and wide_[s].get("look_end")]
    if ends:
        lines += ["", "W1024: the memory cells' switches after practice (look() in circuit_lang3.py)"]
        lines += [f"  s{s}: {r['look_end']}" for s, r in ends]
    both = all(s in short and s in wide_ for s in SEEDS)
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    val = lambda res, f, test="fresh": [f(res[s][test]) for s in SEEDS] if both else []  # noqa: E731
    cmp_ = lambda u, v, ok: None if not both else all(ok(a, b) for a, b in zip(u, v))  # noqa: E731
    told = lambda r: r["told"]  # noqa: E731
    tw_, ts = val(wide_, told), val(short, told)
    on_w = val(wide_, told, "fresh_on")
    gw, gs = val(wide_, lambda r: r["gap"]["11+"]), val(short, lambda r: r["gap"]["11+"])
    bw, bs = val(wide_, lambda r: r["bits"]), val(short, lambda r: r["bits"])
    lines += ["", "MARKS (each on every one of seeds 1-3; fresh sessions from rest, questions about things told, unless said)",
              f"  V0  W1024 from rest {tw_} and carried on {on_w} agree within {M_V0:g} points: "
              f"{word(cmp_(tw_, on_w, lambda a, b: abs(a - b) <= M_V0))}",
              f"  W1  a longer stretch keeps more of what is told: W1024 {tw_} is {W1_GAIN:g} points or more above W256 {ts}: "
              f"{word(cmp_(tw_, ts, lambda a, b: a - b >= W1_GAIN))}",
              f"  W2  and it is distance that it mends: at 11 turns or more since a thing was told, W1024 {gw} is "
              f"{W2_GAIN:g} points or more above W256 {gs}: {word(cmp_(gw, gs, lambda a, b: a - b >= W2_GAIN))}",
              f"  W3  the wording is not what pays for it: W1024's bits a character {bw} are within {W3_BITS:g} of W256's "
              f"{bs} or below: {word(cmp_(bw, bs, lambda a, b: a <= b + W3_BITS))}"]
    if both:
        lines.append(f"  Means over seeds, told from rest: W256 {np.mean(ts):.2f}, W1024 {np.mean(tw_):.2f}; at 11 turns or "
                     f"more: W256 {np.mean(gs):.2f}, W1024 {np.mean(gw):.2f}")
    samp = [(label, res[1]["sample"]) for label, res in (("W256", short), ("W1024", wide_)) if 1 in res]
    if samp:
        lines += ["", "A session typed to seed 1, from rest (the line typed; the right reply; each run's reply)"]
        for i, (q, want) in enumerate(zip(cl.SAMPLE, cl.SAMPLE_WANT)):
            lines.append(f"  {q}")
            lines.append(f"      right: {want}")
            lines += [f"      {label:6s}: {out[i]}" + ("" if out[i] == want else "    <- wrong") for label, out in samp]
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"digest_{name}.txt").write_text(text)
    print(text)


def cross(names=("C", "CH")):
    """C against CH on each stretch, and the two marks between them on the long stretch."""
    a, b = names
    got = {}
    for name in names:
        for label, folder in (("W256", CL3_OUT), ("W1024", OUT)):
            for s in SEEDS:
                p = folder / f"{name}_s{s}.json"
                if p.exists():
                    got[(name, label, s)] = json.loads(p.read_text())
    lines = [f"CL4 (circuit_lang4.py; {MARKS}): {a} against {b} (circuit_lang3.py's arms) on each stretch of practice.",
             "W256: 64 readers x 256 characters, CL3's own runs. W1024: 16 readers x 1,024 characters, this test's runs.",
             "Fresh sessions, from rest, questions about things told, per cent of replies right; '11+': 11 turns or more "
             "since the thing was last told or changed.", "",
             "arm  stretch seed   bits    told  1-2 turns   3-5   6-10    11+  long-told  carried-on-told"]
    for name in names:
        for label in ("W256", "W1024"):
            for s in SEEDS:
                r = got.get((name, label, s))
                if r is None:
                    continue
                f, g = r["fresh"], r["fresh"]["gap"]
                cell = lambda v: "      -" if v is None else f"{v:7.2f}"  # noqa: E731
                lines.append(f"{name:4s} {label:7s} {s:4d} {f['bits']:6.4f} {f['told']:7.2f}    {cell(g.get('1-2'))} "
                             f"{cell(g.get('3-5'))} {cell(g.get('6-10'))} {cell(g.get('11+'))} {r['long']['told']:10.2f} "
                             f"{r['fresh_on']['told']:16.2f}")
    lines.append("")
    lines.append("Means over the seeds that are in")
    for name in names:
        for label in ("W256", "W1024"):
            rs = [got[(name, label, s)] for s in SEEDS if (name, label, s) in got]
            if rs:
                far = [r["fresh"]["gap"]["11+"] for r in rs if r["fresh"]["gap"].get("11+") is not None]
                lines.append(f"  {name:4s} {label:7s} ({len(rs)} seeds): told {np.mean([r['fresh']['told'] for r in rs]):6.2f}   "
                             f"11+ {np.mean(far) if far else float('nan'):6.2f}   long-told "
                             f"{np.mean([r['long']['told'] for r in rs]):6.2f}   bits {np.mean([r['fresh']['bits'] for r in rs]):.4f}")
    both = all((n, "W1024", s) in got for n in names for s in SEEDS)
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    val = lambda n, f: [f(got[(n, "W1024", s)]["fresh"]) for s in SEEDS] if both else []  # noqa: E731
    cmp_ = lambda u, v, ok: None if not both else all(ok(x, y) for x, y in zip(u, v))  # noqa: E731
    ta, tb = val(a, lambda r: r["told"]), val(b, lambda r: r["told"])
    ga, gb = val(a, lambda r: r["gap"]["11+"]), val(b, lambda r: r["gap"]["11+"])
    lines += ["", "MARKS (each on every one of seeds 1-3; the long stretch; fresh sessions from rest, questions about things told)",
              f"  X1  with the long stretch, memory cells help the cascade: {b} {tb} is {X1_GAIN:g} points or more above {a} "
              f"{ta}: {word(cmp_(tb, ta, lambda x, y: x - y >= X1_GAIN))}",
              f"  X2  and they help at a distance: at 11 turns or more, {b} {gb} is {X2_GAIN:g} points or more above {a} {ga}: "
              f"{word(cmp_(gb, ga, lambda x, y: x - y >= X2_GAIN))}"]
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest_cross.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    b0, l0, p0 = c3.B, c3.L, c3.P_RESTART
    wide()
    X, Y, R = c3.practice_text(5, 24)
    heads = all(tw.decode(X[b, u * WL:u * WL + 3]) == "Q: " for u in range(24) for b in range(WB) if R[u, b] or u == 0)
    tell(f"1. the practice text is {WB} readers x {WL} characters an update, the same characters an update as before, and "
         "every piece starts a session", X.shape == (WB, 24 * WL) and WB * WL == b0 * l0 and heads,
         f"{int(R.sum())} restarts in 24 updates of {WB} readers; chance {W_RESTART:.3f} an update, "
         f"{WL / W_RESTART:,.0f} characters between restarts on average (before: {l0 / p0:,.0f})")
    arm = c3.Arm("CH", 1, dev, target=40_000, cal=torch.from_numpy(X[:, :256].astype(np.int64)))
    x = torch.from_numpy(X[:, :128].astype(np.int64)).to(dev)
    with torch.no_grad():
        st = arm.net(x, arm.net.start(WB))[1]
    big = tile(st, 64)
    good = all(v.shape[0] == 64 and bool((v[:WB] == st[k]).all()) and bool((v[WB:2 * WB] == st[k]).all()) for k, v in big.items())
    garm = c3.Arm("GRU", 1, dev, target=40_000)
    h = garm.run(x, None)[1]
    hb = tile(h, 64)
    good &= hb.shape[1] == 64 and bool((hb[:, 16:32] == h).all())
    tell("2. a state of 16 readers is handed to 64 test readers in turn", good)
    c3.B, c3.L, c3.P_RESTART = b0, l0, p0
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "pilot", "all", "digest", "cross"])
    ap.add_argument("--arm", default="C", help="one arm; pilot and all also take several, for example C,CH")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    arms = tuple(a.arm.split(","))
    assert set(arms) <= set(c3.ARMS), f"arms are {c3.ARMS}"
    assert len(arms) == 1 or a.cmd in ("pilot", "all"), "only pilot and all take several arms"
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.fast and dev == "cuda":
        cl.fast(True)
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed, dev, a.lr, a.tag, a.stop)
    elif a.cmd == "pilot":
        pilot(arms, a.jobs)
    elif a.cmd == "all":
        pick = json.loads((OUT / "rates.json").read_text())
        assert set(arms) <= set(pick), "the pilot has not chosen a rate for every arm asked for"
        launch([(arm, s, pick[arm], "", None) for s in SEEDS for arm in arms
                if not (OUT / f"{arm}_s{s}.json").exists()], a.jobs)
        for arm in arms:
            digest(arm)
        if len(arms) > 1:
            cross(arms[:2])
    elif a.cmd == "cross":
        cross()
    else:
        digest(a.arm)


if __name__ == "__main__":
    main()
