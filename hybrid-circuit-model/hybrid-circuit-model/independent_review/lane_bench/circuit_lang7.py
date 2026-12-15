"""CL7: links that loop (15 December 2026). Written by Claude (an AI assistant made by Anthropic).
Pass marks: pass_marks_cl7_links_that_loop.txt.

WHY. CL6's links (circuit_lang6.py, the owner's idea) keep what the circuit is told. Its own sample sessions show
what they cannot do. After "I swap the left cup and the right cup." the ball is still under the left cup. After "I
get two more apples." there are still three. Asked where it lives without having been told, it names a town.
Both come from the wiring, not from too little practice:
  1. Nothing the bank reads can reach what it writes. Its value lines are driven by layers 1 and 2, which sit below
     it, and what is read goes up to layers 3 and 4. So a thing it holds can be replaced by a new statement and can
     never be changed by a rule (swap, two more, press the switch).
  2. A link written in an earlier session is still there in the next one. talk_world's text says that nothing told
     in one session holds in the next, and a line that was written reads the same whichever session wrote it.

WHAT IS BUILT, on CL6's arm CF (the cascade with the bank of links; no memory cells).
  THE LOOP. D_L loop cells inside the bank. A loop cell reads the bank's outputs of the beat before, the shared sums
  of layers 1 and 2 and the character arriving, and it drives the key lines, the value lines and the write strengths
  alongside what already drives them. So what was read on one beat can decide what is looked up and what is written
  on the next: read, work out, write back. This is the owner's "the cascade can linger, mix with further input": a
  signal read out of the links goes round and meets what arrives next. A loop cell drives nothing when practice
  starts, so an arm with the loop starts out as CF.
  THE RESET LINE. One line a head that pulls every link of that head towards rest (a memristor bank's erase line). It
  can be pulled only on a beat where a line ends; how hard is set by the shared sums (and the loop cells, where
  there are any), trained, and it starts almost shut.
The state has one more part: the bank's outputs of the last beat (what the loop cells read next). It is still one
network with one state, and every part of the state is a voltage.

ARMS.  CFL: CF with the loop.  CFR: CF with the reset line.  CFB: CF with both.
Practice and tests are CL3's and CL6's, on talk_world's text, at a million trained numbers in all, so CL6's CF runs
are the runs to beat, seed for seed. No rate is searched: the circuit's numbers step at CL3's rate and the bank's own
numbers, the new ones among them, at the rate CL6's search chose for CF.
Tests added: the fresh sessions again with the loop cut (the loop cells read rest instead of the bank's outputs),
and with the reset line held shut.

usage (from lane_bench/):
  python -I -B -u circuit_lang7.py check [--cpu]
  python -I -B -u circuit_lang7.py all [--jobs 3] [--arms CFB,CFL,CFR]
  python -I -B -u circuit_lang7.py run --arm CFB --seed 1 [--tag pilot --stop 600]
  python -I -B -u circuit_lang7.py digest
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import circuit_lang6 as c6  # noqa: E402
import talk_world as tw  # noqa: E402

OUT = HERE / "results" / "circuit_lang7"
MARKS = "pass_marks_cl7_links_that_loop.txt"
ARMS = ("CFB", "CFL", "CFR")
PARTS = dict(CFB=(True, True), CFL=(True, False), CFR=(False, True))     # (the loop, the reset line)
SEEDS = c3.SEEDS
HEADS, D_KEY, D_VAL, D_F, N_C, REST = c6.HEADS, c6.D_KEY, c6.D_VAL, c6.D_F, c6.N_C, c6.REST
D_L = 48                                                     # loop cells: as many as the shared sums
RESET_START = -6.0                                           # the reset drive to start with: a pull of 0.25% a line end
RESET_GAIN = 8.0                                             # the drive's gain: one unit of change in its sum opens or shuts it
OWN_RATE = 0.00032                                           # the bank's own numbers: the rate CL6's search chose for CF
WORKED = ("cups", "count", "light")                          # the threads where a held thing is changed by a rule
M_V0, M_LOOP, M_CUT, M_KNOW, M_SHUT, M_KEEP, M_BITS = 10.0, 8.0, 8.0, 90.0, 5.0, 2.0, 0.02   # the marks' numbers
ROOM_GB = 0.9
# CL6's CF runs, seeds 1, 2, 3 (results/circuit_lang6/digest.txt, copied 06:55 UTC on 15 December)
CF = dict(told=[78.04, 76.67, 83.77], untold=[77.55, 79.70, 78.72], late=[51.67, 46.67, 63.89], long=[64.87, 63.19, 71.87],
          bits=[0.1526, 0.1558, 0.1534], fact=[90.00, 81.37, 90.46], cups=[70.97, 74.48, 76.95], place=[88.42, 88.10, 89.20],
          count=[67.62, 63.11, 69.98], light=[67.76, 75.27, 91.62])
P = nn.Parameter


def worked(thread):
    """The mean of the three threads' figures where a held thing is changed by a rule."""
    return round(sum(thread[k] for k in WORKED) / len(WORKED), 2)


CF_WORKED = [worked({k: CF[k][i] for k in WORKED}) for i in range(3)]


# ------------------------------------------------------------------------------------ the bank with the loop
class LoopMemory(c6.LinkMemory):
    """circuit_lang6.LinkMemory with the loop cells, the reset line, or both. Its CL6 part is made from the same
    seed in the same order, so an arm here starts with CF's bank. The cascade hands the last beat's outputs in as
    `o_prev` before a call and takes `o_last` after it."""

    def __init__(self, W, seed, loop, reset):
        super().__init__(W, seed)
        g = torch.Generator().manual_seed(seed * 7919 + 7)
        rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
        self.loop, self.reset = loop, reset
        self.n_k, self.n_v = HEADS * D_KEY, HEADS * D_VAL
        if loop:
            self.l_o = P(rn(N_C, D_L) / math.sqrt(N_C))      # a loop cell's drive: the bank's outputs of the beat before ...
            self.l_f = P(rn(D_F, D_L) / math.sqrt(D_F))      # ... the shared sums ...
            self.l_x = P(rn(c3.V, D_L))                      # ... and the character arriving
            self.l_b = P(torch.zeros(D_L))
            n_out = self.n_k + self.n_v + HEADS + (HEADS if reset else 0)
            self.l_out = P(torch.zeros(D_L, n_out))          # what it drives: key lines, value lines, strengths, reset lines
        if reset:
            self.r_f = P(torch.zeros(D_F, HEADS))            # the reset line's drive from the shared sums
            self.r_b = P(torch.full((HEADS,), RESET_START / RESET_GAIN))
        self.cut_loop = self.no_reset = False                # the two added tests
        self.o_prev = self.o_last = None

    def forward(self, x, v1, v2, G, kp, wipe=False, probe=None):
        """As circuit_lang6.LinkMemory.forward. The loop makes a beat's drives depend on the beat before, so they
        are worked out beat by beat."""
        Bn, T = x.shape
        f = (torch.cat([v1, v2], -1) - 0.5) @ self.feat
        kd0 = self.k_x[x] + f @ self.k_f + self.k_b
        vd0 = self.v_x[x] + f @ self.v_f + self.v_b
        wd0 = self.w_x[x] + f @ self.w_f + self.w_b
        sharp = self.temp.clamp(-4.0, 6.0).exp()[:, None]
        g0 = self.null.exp()[:, None]
        one = torch.ones(Bn, HEADS, 1, dtype=f.dtype, device=f.device)
        ends = x == 0
        if self.loop:
            ud0 = self.l_x[x] + f @ self.l_f + self.l_b
        if self.reset:
            rd0 = f @ self.r_f + self.r_b
        o_prev = self.o_prev if self.o_prev is not None else torch.full((Bn, N_C), REST, dtype=f.dtype, device=f.device)
        n_k, n_v = self.n_k, self.n_v
        outs, seen = [], dict(kd=[], k=[], eta=[], rho=[])
        for t in range(T):
            kd, vd, wd = kd0[:, t], vd0[:, t], wd0[:, t]
            rd = rd0[:, t] if self.reset else None
            if self.loop:
                back = torch.zeros_like(o_prev) if self.cut_loop else o_prev - REST
                d = torch.tanh(ud0[:, t] + back @ self.l_o) @ self.l_out
                kd, vd, wd = kd + d[:, :n_k], vd + d[:, n_k:n_k + n_v], wd + d[:, n_k + n_v:n_k + n_v + HEADS]
                if self.reset:
                    rd = rd + d[:, n_k + n_v + HEADS:]
            kd = kd.unflatten(-1, (HEADS, D_KEY))
            kt = torch.softmax(kd * sharp, -1)
            val = torch.cat([torch.sigmoid(vd).unflatten(-1, (HEADS, D_VAL)), one], -1)
            eta = torch.sigmoid(wd)
            o = (torch.matmul(kt.unsqueeze(2), G).squeeze(2) + REST * g0) / (1.0 + g0)     # read through the present key
            G = G + (eta[:, :, None] * kp).unsqueeze(-1) * (val.unsqueeze(2) - G)           # write on the last one
            if self.reset:
                rho = torch.sigmoid(RESET_GAIN * rd) * ends[:, t, None]                     # only where a line ends
                if not self.no_reset:
                    G = G + rho[:, :, None, None] * (REST - G)
            kp, o_prev = kt, o.flatten(-2)
            if wipe:
                end = ends[:, t]
                G = torch.where(end[:, None, None, None], torch.full_like(G, REST), G)
                kp = torch.where(end[:, None, None], torch.zeros_like(kp), kp)
                o_prev = torch.where(end[:, None], torch.full_like(o_prev, REST), o_prev)
            outs.append(o.flatten(-2))
            if probe is not None:
                seen["kd"].append(kd), seen["k"].append(kt), seen["eta"].append(eta)
                if self.reset:
                    seen["rho"].append(rho)
        self.o_last = o_prev
        if probe is not None:
            probe["key_drive"], probe["key"] = torch.stack(seen["kd"], 1), torch.stack(seen["k"], 1)
            probe["strength"], probe["links"] = torch.stack(seen["eta"], 1), G
            if self.reset:
                probe["reset"] = torch.stack(seen["rho"], 1)
        return torch.stack(outs, 1), G, kp


class LoopCascade(c6.LinkCascade):
    """circuit_lang6.LinkCascade (no memory cells) with LoopMemory as its bank. The state has one more part: the
    bank's outputs of the last beat."""

    def __init__(self, V_, width, seed, dev, loop, reset):
        super().__init__(V_, width, seed, dev, hold=False)
        self.links = LoopMemory(width, seed, loop, reset).to(dev)

    def start(self, Bn):
        st = super().start(Bn)
        st["lread"] = torch.full((Bn, N_C), REST, dtype=torch.float32, device=self.in_gain.device)
        return st

    def forward(self, x, st, probe=None):
        self.links.o_prev = st["lread"]
        try:
            lg, new = super().forward(x, st, probe)
            new["lread"] = self.links.o_last.detach()
        finally:
            self.links.o_prev = self.links.o_last = None
        return lg, new


def width_for(name, target=None):
    """The width at which the arm trains closest to `target` numbers."""
    target = target or c3.TARGET
    count = lambda w: LoopCascade(c3.V, w, 1, "cpu", *PARTS[name]).trained()  # noqa: E731
    lo, hi = 16, 512
    while hi - lo > 1:
        md = (lo + hi) // 2
        lo, hi = (md, hi) if count(md) < target else (lo, md)
    return min((lo, hi), key=lambda w: abs(count(w) - target))


class Arm(c6.Arm):
    """circuit_lang6's arm, with this script's three added. Any other name is circuit_lang6's own."""

    def __init__(self, name, seed, dev, target=None, cal=None):
        if name not in ARMS:
            super().__init__(name, seed, dev, target, cal)
            return
        self.name = self.arm = name
        self.dev = dev
        self.net = LoopCascade(c3.V, width_for(name, target), seed, dev, *PARTS[name])
        if cal is not None:
            c6.start_up(self.net, cal.to(dev), seed)
        self.size, self.numbers = self.net.W, self.net.trained()
        self.live = self.net.live()
        self.trims = False

    def groups(self, lr0):
        """lr0 is the rate of the bank's own numbers. The circuit's numbers step at CL3's rate."""
        if self.name not in ARMS:
            return super().groups(lr0)
        own, rate = self.net.own(), c6.circuit_rate()
        ids = {id(p) for p in own}
        return [dict(params=[p for p in self.live if id(p) not in ids], lr=rate, scale=rate / lr0),
                dict(params=own, lr=lr0, scale=1.0)]


def practice(name, seed, dev, lr0, stop=None):
    """circuit_lang3.practice, building this script's arms."""
    keep, c3.Arm = c3.Arm, Arm
    try:
        return c3.practice(name, seed, dev, lr0, stop=stop)
    finally:
        c3.Arm = keep


def look(net, text):
    """circuit_lang6.look, and for an arm with the reset line: its mean pull on an empty line (a line end straight
    after a line end: a session's end) and on every other line end."""
    out = c6.look(net, text)
    if net.links.reset:
        with torch.no_grad():
            probe = {}
            net(text, net.start(text.shape[0]), probe)
            rho = probe["reset"].mean(-1)
            ends = text == 0
            empty = ends.clone()
            empty[:, 0] = False
            empty[:, 1:] &= ends[:, :-1]
            other = ends & ~empty
            out["reset_at_empty_line"] = round(float(rho[empty].mean()), 4) if bool(empty.any()) else None
            out["reset_at_other_line_ends"] = round(float(rho[other].mean()), 4) if bool(other.any()) else None
    return out


def net_path(name, seed):
    return c3.NETS / f"cl7_{name}_s{seed}.pt"


def bench_with(arm, flag):
    """The fresh sessions from rest with one of the tests' switches on. wipe and cut_links are the cascade's
    (CL6's); cut_loop and no_reset are the bank's."""
    where = arm.net if flag in ("wipe", "cut_links") else arm.net.links
    setattr(where, flag, True)
    try:
        return cl.bench(arm, tw.PRACTICE_TURNS)
    finally:
        setattr(where, flag, False)


def run(name, seed, dev, lr0, tag="", stop=None):
    OUT.mkdir(parents=True, exist_ok=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    arm, log, seconds, st = practice(name, seed, dev, lr0, stop=stop)
    loop, reset = PARTS[name]
    res = dict(arm=name, seed=seed, lr=lr0, circuit_lr=c6.circuit_rate(), updates=len(log) * 100, numbers=arm.numbers,
               size=arm.size, own=sum(p.numel() for p in arm.net.own()), log=log, seconds=round(seconds, 1),
               device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if dev == "cuda":
        res["card_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    if not tag:                                              # a run with a tag keeps its practice log only
        assert cl.TEST_B == c3.B
        res["fresh"] = cl.bench(arm, tw.PRACTICE_TURNS)
        res["long"] = cl.bench(arm, tw.LONG_TURNS)
        res["fresh_on"] = c3.bench_from(arm, tw.PRACTICE_TURNS, st)
        res["long_on"] = c3.bench_from(arm, tw.LONG_TURNS, st)
        res["fresh_wiped"] = bench_with(arm, "wipe")
        res["fresh_cut"] = bench_with(arm, "cut_links")
        if loop:
            res["fresh_noloop"] = bench_with(arm, "cut_loop")
        if reset:
            res["fresh_noreset"] = bench_with(arm, "no_reset")
        res["sample"] = cl.say(arm, cl.SAMPLE)
        text = torch.from_numpy(tw.readers(seed, 16, 2049)[:, :2048].astype(np.int64)).to(dev)
        res["look_end"] = look(arm.net, text)
        res["beta"] = round(float(arm.net.beta.detach()), 3)
        c3.NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), net_path(name, seed))
        torch.save(st, c3.NETS / f"cl7_{name}_s{seed}_state.pt")
    fname = f"{tag}{name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
    (OUT / f"{fname}.json").write_text(json.dumps(res, indent=1))
    if tag:
        tail = f"practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}"
    else:
        f_ = res["fresh"]
        tail = (f"from rest: told {f_['told']}% (cups, count, light: {worked(f_['thread'])}%) not-told {f_['untold']}% "
                f"long {res['long']['told']}% bits {f_['bits']}; carried on: told {res['fresh_on']['told']}%"
                + (f"; loop cut: cups, count, light {worked(res['fresh_noloop']['thread'])}%" if loop else "")
                + (f"; reset held shut: not-told {res['fresh_noreset']['untold']}%" if reset else ""))
    print(f"[{fname}] {tail}", flush=True)


# ------------------------------------------------------------------------------------ the runs
def fit(jobs):
    """No more runs at a time than the card has room for now (card.json, written by the selftest on the card)."""
    p = OUT / "card.json"
    if not p.exists():
        return jobs
    card = json.loads(p.read_text())
    return max(1, min(jobs, int(card["free_gb"] // (max(card["peak_gb"].values()) + ROOM_GB))))


def launch(specs, jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo, live, bad = list(specs), [], 0
    jobs = fit(jobs)
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    while todo or live:
        while todo and len(live) < jobs:
            a, s, lr, tag, stop = todo.pop(0)
            name = f"{tag}{a}_s{s}" + (f"_lr{lr:g}" if tag else "")
            log = open(OUT / "logs" / f"{name}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang7.py"), "run", "--arm", a, "--seed", str(s),
                   "--lr", str(lr)] + (["--tag", tag, "--stop", str(stop)] if tag else [])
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


# ------------------------------------------------------------------------------------ digest
def digest():
    got = {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(OUT.glob("CF?_s?.json")))
           if "fresh" in r}
    ok = lambda v: "PASS" if v else "FAIL"  # noqa: E731
    c = lambda v: "     -" if v is None else f"{v:6.2f}"  # noqa: E731
    L = [f"CL7 (circuit_lang7.py; {MARKS}): links that loop.",
         "On CL6's CF (the cascade with a bank of links that remember). CFL: with loop cells (the bank's outputs of the "
         "beat before drive its own key lines, value lines and write strengths on the next). CFR: with a reset line a "
         "head (pulls the head's links towards rest, only where a line ends). CFB: both. About 1,000,000 trained numbers; "
         "6,000 updates of 64 readers x 256 characters of talk_world.py's text; CL3's practice and tests; no rate searched.",
         "'told': questions about things the session told, right to the letter, fresh sessions of 6-20 turns from rest; "
         "'worked': the mean of the cups, count and light threads' figures (a held thing changed by a rule); 'not-told': "
         "questions about things not told, answered \"I don't know.\"; 'late': told, 11 turns or more after; 'long': "
         "sessions of 30-48 turns; 'no loop': worked, with the loop cut; 'shut': not-told, with the reset line held shut. "
         "CF is CL6's runs (its digest of 06:55 UTC on 15 December).", "",
         "arm  seed   numbers cells    own   bits |   told worked not-told   late   long | carried on | no loop   shut "
         "| wiped | s/update"]
    for i, s in enumerate(SEEDS):
        L.append(f"CF   {s:4d} {'-':>9s} {'-':>5s} {'-':>6s} {CF['bits'][i]:6.4f} | {c(CF['told'][i])} {c(CF_WORKED[i])} "
                 f"{c(CF['untold'][i]):>8s} {c(CF['late'][i])} {c(CF['long'][i])} | {'-':>10s} | {'-':>7s} {'-':>6s} | "
                 f"{'-':>5s} | (CL6)")
    for (a, s), r in sorted(got.items()):
        f = r["fresh"]
        nl = worked(r["fresh_noloop"]["thread"]) if "fresh_noloop" in r else None
        ns = r["fresh_noreset"]["untold"] if "fresh_noreset" in r else None
        L.append(f"{a:4s} {s:4d} {r['numbers']:9,d} {r['size']:5d} {r['own']:6,d} {f['bits']:6.4f} | {c(f['told'])} "
                 f"{c(worked(f['thread']))} {c(f['untold']):>8s} {c(f['gap']['11+'])} {c(r['long']['told'])} | "
                 f"{c(r['fresh_on']['told']):>10s} | {c(nl):>7s} {c(ns):>6s} | {c(r['fresh_wiped']['told']):>5s} | "
                 f"{r['seconds'] / max(r['updates'], 1):7.3f}")
    if got:
        cols = list(next(iter(got.values()))["fresh"]["thread"])
        L += ["", "Questions about things told, fresh, from rest, by thread", "arm  seed " + " ".join(f"{k:>8s}" for k in cols)]
        L += [f"CF   {s:4d} " + " ".join(f"{c(CF[k][i]):>8s}" for k in cols) for i, s in enumerate(SEEDS)]
        L += [f"{a:4s} {s:4d} " + " ".join(f"{c(r['fresh']['thread'][k]):>8s}" for k in cols) for (a, s), r in sorted(got.items())]
        for key, title in (("fresh_noloop", "The same with the loop cut"), ("fresh_noreset", "The same with the reset line held shut")):
            rows = [(a, s, r) for (a, s), r in sorted(got.items()) if key in r]
            if rows:
                L += ["", title + " (and not-told)", "arm  seed " + " ".join(f"{k:>8s}" for k in cols) + " not-told"]
                L += [f"{a:4s} {s:4d} " + " ".join(f"{c(r[key]['thread'][k]):>8s}" for k in cols) + f" {c(r[key]['untold']):>8s}"
                      for a, s, r in rows]
        L += ["", "The bank after practice (16 readers x 2,048 characters from rest), per head: the strongest key line's mean "
              "activity; the lines it takes to hold 90% of the activity; the mean write strength; the share of links more "
              "than 0.05 from rest at the end; the sharpness; the conductance of the link to mid-rail; and the reset line's "
              "mean pull on an empty line (a session's end) and on other line ends"]
        L += [f"  {a} s{s}: {r['look_end']}" for (a, s), r in sorted(got.items())]
    L += ["", "MARKS (each on every one of seeds 1-3, against CF's run of the same seed; fresh sessions from rest)"]
    verdicts = {}
    for a in ARMS:
        rs = [got.get((a, s)) for s in SEEDS]
        if not all(rs):
            L.append(f"  {a}: {sum(r is not None for r in rs)} of 3 seeds in: no verdict")
            continue
        loop, reset = PARTS[a]
        told, on = [r["fresh"]["told"] for r in rs], [r["fresh_on"]["told"] for r in rs]
        bits, unt = [r["fresh"]["bits"] for r in rs], [r["fresh"]["untold"] for r in rs]
        wk = [worked(r["fresh"]["thread"]) for r in rs]
        v = dict(V0=all(abs(x - y) <= M_V0 for x, y in zip(told, on)),
                 T1=all(x >= y - M_KEEP for x, y in zip(told, CF["told"])) and all(x <= y + M_BITS for x, y in zip(bits, CF["bits"])))
        L.append(f"  V0 ({a})  from rest and carried on agree within {M_V0:g} points: {told} / {on}: {ok(v['V0'])}")
        L.append(f"  T1 ({a})  nothing lost: told {told} no more than {M_KEEP:g} points below CF's {CF['told']}, and bits a "
                 f"character {bits} within {M_BITS:g} of CF's {CF['bits']} or below: {ok(v['T1'])}")
        if loop:
            cut = [worked(r["fresh_noloop"]["thread"]) for r in rs]
            v["L1"] = all(x >= y + M_LOOP for x, y in zip(wk, CF_WORKED))
            v["L2"] = all(x <= y - M_CUT for x, y in zip(cut, wk))
            L.append(f"  L1 ({a})  the loop lets it work things out: cups, count and light {wk} are {M_LOOP:g} points or more "
                     f"above CF's {CF_WORKED}: {ok(v['L1'])}")
            L.append(f"  L2 ({a})  it is the loop that does it: with the loop cut they are {cut}, {M_CUT:g} points or more "
                     f"below {wk}: {ok(v['L2'])}")
        if reset:
            shut = [r["fresh_noreset"]["untold"] for r in rs]
            v["R1"] = all(x >= M_KNOW for x in unt)
            v["R2"] = all(x <= y - M_SHUT for x, y in zip(shut, unt))
            L.append(f"  R1 ({a})  it says what it was not told: \"I don't know.\" {unt} is {M_KNOW:g}% or more (CF: "
                     f"{CF['untold']}): {ok(v['R1'])}")
            L.append(f"  R2 ({a})  it is the reset line that does it: held shut, \"I don't know.\" is {shut}, {M_SHUT:g} points "
                     f"or more below {unt}: {ok(v['R2'])}")
        verdicts[a] = (v, sum(told) / 3)
    if len(verdicts) == len(ARMS):
        cands = [(sum(v.get(k, False) for k in ("L1", "R1")), mean, a) for a, (v, mean) in verdicts.items() if v["T1"] and v["V0"]]
        cands = [x for x in cands if x[0] > 0]
        L.append("  THE RULE (written before the runs): v1's next network is the arm that passes V0 and T1 and the most of "
                 "L1 and R1 (the higher mean told if two are level); if none passes L1 or R1 it stays CF. By that rule: "
                 + (max(cands)[2] if cands else "CF"))
    for (a, s), r in sorted(got.items()):
        if s == 1:
            L += ["", f"A session typed to {a}, seed 1, from rest (the line typed; the right reply; its reply)"]
            for q, want, said in zip(cl.SAMPLE, cl.SAMPLE_WANT, r["sample"]):
                L += [f"  {q}", f"      right: {want}", f"      {a:5s}: {said}" + ("" if said == want else "    <- wrong")]
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    V = c3.V
    z = lambda n: torch.zeros(1, n, 8) + 0.5  # noqa: E731
    G0, k0 = torch.full((1, HEADS, D_KEY, D_VAL + 1), REST), torch.zeros(1, HEADS, D_KEY)

    def by_hand(loop, reset):
        """A bank with every drive set by hand: one key line a symbol, a value a symbol, full strength, no null link."""
        m = LoopMemory(8, 1, loop, reset)
        with torch.no_grad():
            for p_ in m.parameters():
                p_.zero_()
            m.k_x.copy_(40.0 * F.one_hot(torch.arange(V) % D_KEY, D_KEY).float().repeat(1, HEADS))
            m.v_x.copy_(torch.linspace(-3.0, 3.0, V)[:, None].expand(V, HEADS * D_VAL))
            m.w_b.fill_(40.0)
            m.null.fill_(-40.0)
        return m

    # 1. with the loop cells driving nothing and the reset line shut, the bank is CL6's
    seq = [5, 9, 5, 11, 9, 5, 5, 12, 9, 0, 5, 9, 0, 0, 5, 9]
    x = torch.tensor([seq])
    torch.manual_seed(0)
    old = c6.LinkMemory(8, 3)
    new = LoopMemory(8, 3, True, True)
    with torch.no_grad():
        new.r_b.fill_(-40.0)
        v1, v2 = torch.rand(1, len(seq), 8), torch.rand(1, len(seq), 8)
        a_o, a_G, a_k = old(x, v1, v2, G0, k0)
        b_o, b_G, b_k = new(x, v1, v2, G0, k0)
        same = all(torch.equal(getattr(old, n), getattr(new, n)) for n, _ in old.named_parameters())
    tell("1. the bank's CL6 part is made as CL6 makes it, and with the loop cells driving nothing (as they start) and "
         "the reset line shut it gives what CL6's bank gives", same and torch.allclose(a_o, b_o, atol=1e-6)
         and torch.allclose(a_G, b_G, atol=1e-6) and torch.allclose(a_k, b_k, atol=1e-6),
         f"largest difference in an output {float((a_o - b_o).abs().max()):.1e}")
    # 2. the reset line, set by hand: fully open, it empties every link at a line end and only there
    m = by_hand(False, True)
    with torch.no_grad():
        m.r_b.fill_(40.0)
        o_r, G_r, _ = m(x, z(len(seq)), z(len(seq)), G0, k0)
        m.no_reset = True
        o_n, G_n, _ = m(x, z(len(seq)), z(len(seq)), G0, k0)
        m.no_reset = False
        m.r_b.fill_(-40.0)
        o_s, G_s, _ = m(x, z(len(seq)), z(len(seq)), G0, k0)
    tell("2. the reset line set by hand: pulled fully at a line end, what the lines held before is gone after it; held "
         "shut by the test's switch it is as if it were not there; and it does nothing before the first line end",
         torch.equal(o_r[:, :10], o_s[:, :10]) and torch.allclose(o_n, o_s, atol=1e-6) and torch.allclose(G_n, G_s, atol=1e-6)
         and float((o_r[0, 10:12] - REST).abs().max()) < 1e-6 and float((o_s[0, 10:12] - REST).abs().max()) > 0.1
         and float((G_r - REST).abs().max()) > 0.3)
    # 3. the loop, set by hand: one loop cell reads one output line and drives every value line. A write goes to the
    #    line that was read on the beat before, with a value worked out from what that read gave: read, then write back.
    m = by_hand(True, False)
    with torch.no_grad():
        m.v_x.zero_()                                        # values now come from the loop alone
        m.l_o[0, 0] = 50.0                                   # loop cell 0 reads output line 0 (head 0, value line 0)
        m.l_out[0, m.n_k:m.n_k + m.n_v] = 4.0                # and drives every value line
        Gh = G0.clone()
        Gh[0, :, 5 % D_KEY, :] = 0.9                         # symbol 5's key line holds 0.9 on every value line
        Gh[0, :, 9 % D_KEY, :] = 0.1                         # symbol 9's holds 0.1
        xs_ = torch.tensor([[5, 7, 9, 7, 5, 9, 7, 7]])       # read 5's line, then 9's; later read both again
        at = lambda o_, t: float(o_.view(1, 8, HEADS, D_VAL + 1)[0, t, 0, 0])  # noqa: E731
        o_l, _, _ = m(xs_, z(8), z(8), Gh, k0)
        m.cut_loop = True
        o_c, _, _ = m(xs_, z(8), z(8), Gh, k0)
        m.cut_loop = False
    tell("3. the loop set by hand: the line just read is written back with a value worked out from what was read (a "
         "line that read 0.9 then reads above it, one that read 0.1 then reads below it), and with the loop cut both "
         "are written back the same", abs(at(o_l, 0) - 0.9) < 1e-6 and abs(at(o_l, 2) - 0.1) < 1e-6 and at(o_l, 4) > 0.95
         and at(o_l, 5) < 0.05 and abs(at(o_c, 4) - at(o_c, 5)) < 1e-6,
         f"0.9 came back as {at(o_l, 4):.3f}, 0.1 as {at(o_l, 5):.3f}; cut: {at(o_c, 4):.3f} and {at(o_c, 5):.3f}")
    # 4-8: the cascade with the bank, small
    X, _, _ = c3.practice_text(5, 2)
    SMALL = 150_000
    cal = torch.from_numpy(X[:16, :c3.CAL_T3].astype(np.int64))
    arms = {n: Arm(n, 2, "cpu", target=SMALL, cal=cal) for n in ARMS}
    cf = c6.Arm("CF", 2, "cpu", target=SMALL, cal=cal)
    xs = torch.from_numpy(X[:3, 300:396].astype(np.int64))
    sizes = {n: (a.numbers, a.size, sum(p.numel() for p in a.net.own())) for n, a in arms.items()}
    tell("4. the three arms are built near the size asked for, the state has the bank's last outputs in it, and Adam is "
         "given the circuit's numbers and the bank's own in two groups that hold every trained number once",
         all(abs(v[0] - SMALL) < 0.03 * SMALL for v in sizes.values())
         and all(a.net.start(2)["lread"].shape == (2, N_C) and len(a.groups(OWN_RATE)) == 2
                 and sum(len(g_["params"]) for g_ in a.groups(OWN_RATE)) == len(a.live) for a in arms.values())
         and sizes["CFB"][2] > sizes["CFL"][2] > sizes["CFR"][2] > sum(p.numel() for p in cf.net.own()),
         "; ".join(f"{n}: {v[0]:,} numbers, {v[1]} cells, {v[2]:,} of the bank's own" for n, v in sizes.items()))
    good5, worst = True, 0.0
    with torch.no_grad():
        for n, a in arms.items():
            for p_ in (a.net.links.l_out,) if a.net.links.loop else ():
                p_.normal_(0.0, 0.3)                         # as after practice: the loop cells drive something
            if a.net.links.reset:
                a.net.links.r_b.fill_(-0.1)
            whole, st_w = a.net(xs, a.net.start(3))
            h1, st1 = a.net(xs[:, :40], a.net.start(3))
            h2, st2 = a.net(xs[:, 40:], st1)
            st, beats = a.net.start(3), []
            for t in range(xs.shape[1]):
                lg, st = a.net(xs[:, t:t + 1], st)
                beats.append(lg)
            d2 = float((torch.cat([h1, h2], 1) - whole).abs().max())
            d1 = float((torch.cat(beats, 1) - whole).abs().max())
            ds = max(float((st[k] - st_w[k]).abs().max()) for k in st_w)
            worst = max(worst, d1, d2, ds)
            good5 &= d1 < 2e-3 and d2 < 2e-3 and ds < 2e-3 and set(st_w) == set(a.net.start(3)) \
                and float((st_w["lread"] - REST).abs().max()) > 0.01
    tell("5. a stretch read whole, in two parts, and beat by beat (the state handed on each time) gives the same "
         "logits and ends in the same state, the bank's last outputs among it", good5, f"largest difference {worst:.2e}")
    with torch.no_grad():
        a = arms["CFB"]
        base, _ = a.net(xs, a.net.start(3))
        x2 = xs.clone()
        x2[:, 50] = (x2[:, 50] + 7) % (V - 1)
        alt, _ = a.net(x2, a.net.start(3))
        before, after = float((alt[:, :50] - base[:, :50]).abs().max()), float((alt[:, 50:] - base[:, 50:]).abs().max())
        a.net.links.cut_loop = True
        noloop, _ = a.net(xs, a.net.start(3))
        a.net.links.cut_loop = False
        a.net.links.no_reset = True
        noreset, _ = a.net(xs, a.net.start(3))
        a.net.links.no_reset = False
        first_end = int((xs[0] == 0).nonzero()[0])
        rs = a.rest(a.net(xs, a.net.start(3))[1], torch.tensor([True, False, True]))
    tell("6. nothing reaches back (a character changed at beat 51 leaves every earlier logit as it was); the two added "
         "tests change the logits, the reset one only after the first line end; and a reader put to rest has its "
         "bank's last outputs at rest", before < 1e-6 and after > 1e-4 and float((noloop - base).abs().max()) > 1e-4
         and float((noreset[0, :first_end + 1] - base[0, :first_end + 1]).abs().max()) == 0.0
         and float((noreset - base).abs().max()) > 1e-5 and bool((rs["lread"][0] == REST).all()) and bool((rs["links"][2] == REST).all()),
         f"before {before:.1e}, after {after:.1e}; first line end at beat {first_end + 1}")
    a = arms["CFB"]
    lg, _ = a.net(xs, a.net.start(3))
    lg[:, -1].logsumexp(-1).sum().backward()
    tell("7. the last beat's logits depend on every one of the bank's own numbers, the loop cells' and the reset line's "
         "among them", all(p_.grad is not None and float(p_.grad.abs().max()) > 0 for p_ in a.net.own()),
         ", ".join(n for n, p_ in a.net.links.named_parameters() if p_.grad is None or float(p_.grad.abs().max()) == 0) or "all reached")
    for p_ in a.net.parameters():
        p_.grad = None
    keep_all = (OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS, c3.B, c3.L, c3.UPDATES, c3.TARGET)
    good8, note8 = False, ""
    with tempfile.TemporaryDirectory() as tmp:
        globals()["OUT"], globals()["SEEDS"] = Path(tmp) / "res", (1,)      # one seed an arm here, so the marks are judged
        c3.NETS, cl.TEST_B, cl.TEST_CHARS = Path(tmp) / "nets", 8, 3000
        c3.B, c3.L, c3.UPDATES, c3.TARGET = 8, 64, 100, 120_000
        try:
            for n in ARMS:
                run(n, 1, "cpu", OWN_RATE)
            run("CFB", 7, "cpu", OWN_RATE, tag="pilot", stop=100)
            r = json.loads((OUT / "CFB_s1.json").read_text())
            digest()
            arm2 = Arm("CFB", 1, "cpu")
            arm2.net.load_state_dict(torch.load(net_path("CFB", 1)))
            txt = (OUT / "digest.txt").read_text()
            good8 = cl.say(arm2, cl.SAMPLE[:4]) == r["sample"][:4] and "fresh_noloop" in r and "fresh_noreset" in r \
                and "reset_at_empty_line" in r["look_end"] and "THE RULE" in txt and "L1 (CFL)" in txt and "R1 (CFR)" in txt \
                and "fresh_noloop" not in json.loads((OUT / "CFR_s1.json").read_text()) and (OUT / "pilotCFB_s7_lr0.00032.json").exists()
            note8 = f"practice bits at update 100: {r['log'][0]['bits']}"
        finally:
            globals()["OUT"], globals()["SEEDS"] = keep_all[0], c3.SEEDS
            c3.NETS, cl.TEST_B, cl.TEST_CHARS, c3.B, c3.L, c3.UPDATES, c3.TARGET = keep_all[1:]
    tell("8. toy runs go end to end for the three arms: practice, the tests with the loop cut and the reset held shut, "
         "the look, the files, the digest with its marks and its rule, and a saved network opened again says what it "
         "said", good8, note8)
    ref = HERE / "results" / "circuit_lang6" / "digest.txt"
    if ref.exists():                                         # CF's figures typed above are the ones in CL6's digest
        rows = [ln.split() for ln in ref.read_text().splitlines() if ln.startswith("CF ")]
        main_, thread = rows[:3], rows[3:6]
        good9 = [float(r_[8]) for r_ in main_] == CF["told"] and [float(r_[9]) for r_ in main_] == CF["late"] \
            and [float(r_[10]) for r_ in main_] == CF["untold"] and [float(r_[11]) for r_ in main_] == CF["long"] \
            and [float(r_[6]) for r_ in main_] == CF["bits"] \
            and all([float(r_[2 + j]) for r_ in thread] == CF[k] for j, k in enumerate(("fact", "cups", "place", "count", "light")))
        tell("9. CF's figures in this script are the ones in CL6's digest", good9, f"worked: {CF_WORKED}")
    if dev == "cuda":                                        # the pace and the card memory of each arm at full size
        peak = {}
        Xc, Yc, _ = c3.practice_text(5, 6)
        for n in ARMS:
            torch.cuda.reset_peak_memory_stats()
            arm = Arm(n, 1, dev, cal=torch.from_numpy(Xc[:cl.CAL_B, :c3.CAL_T3].astype(np.int64)))
            opt = torch.optim.Adam(arm.groups(OWN_RATE))
            st = arm.start(c3.B)
            t0 = time.perf_counter()
            for u in range(6):
                xb = torch.from_numpy(Xc[:, u * c3.L:(u + 1) * c3.L].astype(np.int64)).to(dev)
                yb = torch.from_numpy(Yc[:, u * c3.L:(u + 1) * c3.L].astype(np.int64)).to(dev)
                lg, st = arm.run(xb, st, train=True)
                loss = F.cross_entropy(lg.reshape(-1, c3.V), yb.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if u == 0:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
            torch.cuda.synchronize()
            peak[n] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            print(f"  timing {n}: {(time.perf_counter() - t0) / 5:.3f} s an update, {peak[n]} GB of the card at most; "
                  f"{arm.numbers:,} numbers, {arm.size} cells, loss {float(loss):.3f}", flush=True)
            del arm, opt, st, lg, loss
            torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "card.json").write_text(json.dumps(dict(total_gb=round(total / 2 ** 30, 2), free_gb=round(free / 2 ** 30, 2),
                                                       peak_gb=peak)))
        tell("10. on the card: the three arms practise at full size, and the card's free memory and each arm's most are "
             "written down for the launcher", all(math.isfinite(v) for v in peak.values()),
             f"{round(free / 2 ** 30, 1)} GB free of {round(total / 2 ** 30, 1)}")
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=OWN_RATE, help="the rate of the bank's own numbers")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS), help="the arms to run now, in this order, for example CFB")
    a = ap.parse_args()
    arms = tuple(a.arms.split(","))
    assert set(arms) <= set(ARMS), f"arms are {ARMS}"
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed, dev, a.lr, a.tag, a.stop)
    elif a.cmd == "all":
        launch([(arm, s, OWN_RATE, "", None) for arm in arms for s in SEEDS
                if not (OUT / f"{arm}_s{s}.json").exists()], a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
