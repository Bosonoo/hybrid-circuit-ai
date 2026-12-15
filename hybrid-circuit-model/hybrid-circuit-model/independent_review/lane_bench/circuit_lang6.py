"""CL6: links that remember (15 December 2026). Written by Claude (an AI assistant made by Anthropic).
Pass marks: pass_marks_cl6_link_memory.txt.

THE IDEA is the owner's (15 December, 3:06 pm Sydney): "nodes can have multiple connections to other nodes, and
when information is passed from node to node, it acts like a circuit with each connection acting like a memristor
... the cascade can linger, mix with further input (which may even aid memory)". A memristor is a link whose state
depends on what has passed through it. Every result so far keeps what the circuit is told on its cells' charges, a
few hundred voltages. A circuit has far more links than cells.

WHAT IS BUILT. One bank of links that remember, put where circuit_lang5.py puts its clump: between layers 2 and 3
of the cascade. The bank has HEADS heads. A head has D_KEY key lines and D_VAL + 1 value lines and a link at every
crossing, each link holding a voltage (the memristor's state). On every beat, in every head:
  - The key lines are driven by the character arriving and by sums of layer 1's and layer 2's voltages, and they
    compete: the line driven hardest takes most of the head's activity (a softmax whose sharpness is trained).
  - READ. The head's output nodes are joined to the links on the active key lines, so each output is the average of
    the voltages held along those lines, with one more link to the middle of the rails: a voltage divider, as
    everywhere in this circuit.
  - WRITE. The links on the key lines that were active on the beat BEFORE are driven towards the value lines'
    present voltages, as far as the head's write strength says: a link moves by strength x key activity x (value -
    link). The value lines carry the character arriving now and sums of layers 1 and 2; one of them is always high,
    so a line that has been written reads differently from one that never was.
So a link holds what came next the last time the circuit was where it is now, and reading through the present key
gives it back. A line keeps what it holds until it is written again, which is what a corrected fact needs.
The links' voltages are state: they are returned with the cells' charges, carried from stretch to stretch, saved
with them and put to rest with them (every link at the middle of the rails). Nothing else is kept. It is one
network with one state.
This is one way of making the owner's idea exact, built once with reasons and not tuned: the write is a
memristor's (activity at both ends moves the link), the competition among key lines is his "strongest path", and
what is written lingers and mixes with what comes later.

ARMS.  CF: the cascade (circuit_lang3's C) with the links.  CFH: the cascade with memory cells (CH) with the links.
Practice and tests are circuit_lang3's, on talk_world's text, at a million numbers, so CL3's C and CH runs are the
runs to beat. The circuit's numbers step at the rate CL3 chose (0.125); the links' own numbers (the drives of the
key lines, the value lines and the write strength) are ordinary weights and step at a rate of their own, searched
as circuit_lang5.py searches a clump's.
Two more tests say whether the links do the work: the fresh sessions again with every link put back to rest at
every line end (`wiped`), and with the bank's outputs held at rest (`cut`).

usage (from lane_bench/):
  python -I -B -u circuit_lang6.py check [--cpu]
  python -I -B -u circuit_lang6.py pilot [--jobs 3] [--arms CF,CFH]
  python -I -B -u circuit_lang6.py all [--jobs 3] [--arms CF,CFH]
  python -I -B -u circuit_lang6.py run --arm CF --seed 1 --lr 0.005 [--tag pilot --stop 600]
  python -I -B -u circuit_lang6.py digest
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
import circuit_lang5 as c5  # noqa: E402
import layered as ly  # noqa: E402
import talk_world as tw  # noqa: E402

OUT = HERE / "results" / "circuit_lang6"
MARKS = "pass_marks_cl6_link_memory.txt"
ARMS = ("CF", "CFH")
BASE = dict(CF="C", CFH="CH")                                # the CL3 arm each is measured against
SEEDS = c3.SEEDS
S, DT = c3.S, c3.DT
HEADS, D_KEY, D_VAL, D_F = 4, 64, 23, 48                     # heads; key lines and value lines a head; shared sums
N_C = HEADS * (D_VAL + 1)                                    # values the bank gives back: 96, as CL5's clumps
REST = 0.5                                                   # a link at rest: the middle of the rails
SHARP = 3.0                                                  # start_up: the spread of a head's key-line drives times its sharpness
CIRCUIT_RATE = 0.125                                         # CL3's rate for C and for CH (its pass marks, NOTE 3)
PILOT_SEED, PILOT_STOP = c3.PILOT_SEED, c3.PILOT_STOP
PILOT_RATES = c5.PILOT_RATES                                 # the links' own rate: 0.002 and 0.005 to start with
STEP, MAX_STEPS = c3.STEP, c3.MAX_STEPS
M_V0, M_GAIN, M_LATE, M_WIPE, M_BITS = 10.0, 5.0, 10.0, 10.0, 0.02       # the marks' numbers, as the pass marks give them
ROOM_GB = 0.9
# CL3's first group (its digest of 04:52 UTC, 15 December; pass_marks_cl3_cascade_parts.txt, NOTE 4): questions about
# things told from rest, the same at 11 turns or more, bits a character; seeds 1, 2, 3
CL3 = dict(C=dict(told=[56.14, 55.85, 53.95], late=[25.00, 26.67, 21.11], bits=[0.1645, 0.1693, 0.1683], long=[41.63, 41.18, 40.52]),
           CH=dict(told=[61.53, 58.77, 59.90], late=[28.89, 31.67, 26.11], bits=[0.1592, 0.1625, 0.1590], long=[47.95, 44.81, 45.63]))
P = nn.Parameter
assert N_C == c5.N_C


def circuit_rate():
    """The rate the circuit's numbers step at. CL3's rates.json is read where it is at hand and must agree."""
    f = c3.OUT / "rates.json"
    if f.exists():
        got = json.loads(f.read_text())
        assert got.get("C", CIRCUIT_RATE) == CIRCUIT_RATE and got.get("CH", CIRCUIT_RATE) == CIRCUIT_RATE
    return CIRCUIT_RATE


# ------------------------------------------------------------------------------------ the links
class LinkMemory(nn.Module):
    """The bank described at the top. Its numbers are ordinary weights: the drives of the key lines, of the value
    lines and of the write strength, each a sum over the character arriving and D_F sums of layers 1 and 2."""

    def __init__(self, W, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed * 7919 + 6)
        rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
        V = c3.V
        self.feat = P(rn(2 * W, D_F) / math.sqrt(2 * W))     # D_F sums of layers 1 and 2, used by all three drives
        self.k_x = P(rn(V, HEADS * D_KEY))                   # a key line's drive: the character arriving ...
        self.k_f = P(rn(D_F, HEADS * D_KEY))                 # ... and the sums
        self.k_b = P(torch.zeros(HEADS * D_KEY))
        self.temp = P(torch.zeros(HEADS))                    # log of how sharply a head's key lines compete (start_up)
        self.v_x = P(rn(V, HEADS * D_VAL))                   # a value line's drive
        self.v_f = P(rn(D_F, HEADS * D_VAL))
        self.v_b = P(torch.zeros(HEADS * D_VAL))
        self.w_x = P(torch.zeros(V, HEADS))                  # a head's write strength: one half to start with
        self.w_f = P(torch.zeros(D_F, HEADS))
        self.w_b = P(torch.zeros(HEADS))
        self.null = P(torch.full((HEADS,), -2.0))            # log conductance of the link to the middle of the rails

    def forward(self, x, v1, v2, G, kp, wipe=False, probe=None):
        """x: (B, T) symbols. v1, v2: (B, T, W), the two layers' voltages at each beat's start. G: (B, HEADS, D_KEY,
        D_VAL + 1), the links. kp: (B, HEADS, D_KEY), the key lines' activity on the beat before the first. Returns
        the outputs (B, T, N_C), and the links and the key activity after the last beat. wipe: every link is put
        back to rest when a line ends (symbol 0), after that beat's read and write."""
        f = (torch.cat([v1, v2], -1) - 0.5) @ self.feat
        kd = (self.k_x[x] + f @ self.k_f + self.k_b).unflatten(-1, (HEADS, D_KEY))
        k = torch.softmax(kd * self.temp.clamp(-4.0, 6.0).exp()[:, None], -1)
        val = torch.sigmoid(self.v_x[x] + f @ self.v_f + self.v_b).unflatten(-1, (HEADS, D_VAL))
        val = torch.cat([val, torch.ones_like(val[..., :1])], -1)
        eta = torch.sigmoid(self.w_x[x] + f @ self.w_f + self.w_b)
        outs = []
        for t in range(x.shape[1]):
            kt = k[:, t]
            outs.append(torch.matmul(kt.unsqueeze(2), G).squeeze(2))             # read through the present key
            G = G + (eta[:, t, :, None] * kp).unsqueeze(-1) * (val[:, t].unsqueeze(2) - G)   # write on the last one
            kp = kt
            if wipe:
                end = x[:, t] == 0
                G = torch.where(end[:, None, None, None], torch.full_like(G, REST), G)
                kp = torch.where(end[:, None, None], torch.zeros_like(kp), kp)
        g0 = self.null.exp()[:, None]
        o = (torch.stack(outs, 1) + REST * g0) / (1.0 + g0)
        if probe is not None:
            probe["key_drive"], probe["key"], probe["strength"], probe["links"] = kd, k, eta, G
        return o.flatten(-2), G, kp


# ------------------------------------------------------------------------------------ the cascade with the links
class LinkCascade(c3.Cascade):
    """circuit_lang3.Cascade, with memory cells or without, and the bank between layers 2 and 3. Layers 3 and 4 and
    the output cells are made again with N_C more sources and read the bank's outputs through gates, as CL5's clumps
    are read. A memory cell's switch still reads cells only. The state has two more parts: the links and the key
    activity of the last beat."""

    def __init__(self, V_, width, seed, dev, hold=False):
        super().__init__(V_, width, seed, dev, hold=hold)
        W = width
        mk = lambda d_in, w, k: ly.ConductanceLayer(d_in, w, 2, seed * 100 + k, dev, rise_only_first=V_,  # noqa: E731
                                                    log_cap=True)
        self.L3 = mk(V_ + 2 * W + N_C, W, 3)                 # sources in order: lanes, layer 1, layer 2, the bank
        self.L4 = mk(V_ + 3 * W + N_C, W, 4)                 # ... then layer 3
        self.Lout = mk(V_ + 4 * W + N_C, V_, 5)              # ... then layer 4
        g = torch.Generator(device=dev).manual_seed(seed * 100 + 29)     # the bank's outputs are read through gates
        r1, r2, r3, r4 = (torch.rand(N_C, generator=g, device=dev, dtype=torch.float64) for _ in range(4))
        a_p = 6.0 + 6.0 * r1                                 # drawn as the cascade draws a layer's gates
        a_n = -(6.0 + 6.0 * r3)
        self.c_a = P(torch.cat([a_p, a_n]))
        self.c_b = P(torch.cat([-a_p * (0.45 + 0.33 * r2), -a_n * (0.22 + 0.33 * r4)]))
        self.links = LinkMemory(W, seed).to(dev)
        self.wipe = self.cut_links = False

    def own(self):
        """The bank's own numbers: ordinary weights, not conductances."""
        return list(self.links.parameters())

    def trained(self):
        return super().trained() + 4 * N_C + sum(p.numel() for p in self.own())

    def start(self, Bn):
        st = super().start(Bn)
        dev = self.in_gain.device
        st["links"] = torch.full((Bn, HEADS * D_KEY * (D_VAL + 1)), REST, dtype=torch.float32, device=dev)
        st["lkey"] = torch.zeros((Bn, HEADS * D_KEY), dtype=torch.float32, device=dev)
        return st

    def _switch(self, k, ps, probe):
        return super()._switch(k, ps[:3] + ps[4:] if k >= 3 else ps, probe)      # without the bank's gates

    def forward(self, x, st, probe=None):
        """x: (B, T) symbols. Returns the logits after every beat (B, T, V) and the state after the last beat: the
        cells' voltages, the links' voltages and the last key activity."""
        Bn, T = x.shape
        N, V_, dt = T * S, self.V, torch.float32
        cur = (F.one_hot(x, V_).to(dt) * (ly.K_MAX * torch.sigmoid(self.in_gain)).to(dt)).repeat_interleave(S, dim=1)
        g_in = torch.sigmoid(self.in_leak.to(dt))
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.in_c.to(dt))
        e_in = torch.exp(-(g_in / C_in) * DT)
        v_in = ly.parallel_scan(e_in.view(1, 1, V_).expand(Bn, N, V_).contiguous(),
                                (1.0 - e_in).view(1, 1, V_) * (cur / g_in.clamp_min(1e-12)), st["v_in"])
        g0 = self._bank(v_in, 0)
        v1 = self._layer(1, self.L1, [g0], st["v1"], probe)
        g1 = self._bank(v1, 1)
        v2 = self._layer(2, self.L2, [g0, g1], st["v2"], probe)
        g2 = self._bank(v2, 2)
        o, G, kp = self.links(x, v1[:, 0:N:S], v2[:, 0:N:S], st["links"].reshape(Bn, HEADS, D_KEY, D_VAL + 1),
                              st["lkey"].reshape(Bn, HEADS, D_KEY), self.wipe, probe)
        if self.cut_links:
            o = torch.full_like(o, REST)
        a, b = self.c_a.to(dt), self.c_b.to(dt)
        gc = (torch.sigmoid(o * a[:N_C] + b[:N_C]).repeat_interleave(S, dim=1),      # held through the beat
              torch.sigmoid(o * a[N_C:] + b[N_C:]).repeat_interleave(S, dim=1))
        if probe is not None:
            probe["bank"] = o
        v3 = self._layer(3, self.L3, [g0, g1, g2, gc], st["v3"], probe)
        g3 = self._bank(v3, 3)
        v4 = self._layer(4, self.L4, [g0, g1, g2, gc, g3], st["v4"], probe)
        g4 = self._bank(v4, 4)
        vo = self._layer(5, self.Lout, [g0, g1, g2, gc, g3, g4], st["vo"], probe)
        new = dict(v_in=v_in[:, -1].detach(), v1=v1[:, -1].detach(), v2=v2[:, -1].detach(), v3=v3[:, -1].detach(),
                   v4=v4[:, -1].detach(), vo=vo[:, -1].detach(), links=G.detach().flatten(1), lkey=kp.detach().flatten(1))
        return self.beta.to(dt) * vo[:, S::S], new


def start_up(net, cal, seed):
    """Starting values from text and no answers. The memory cells' switches as circuit_lang3 starts them; each
    head's sharpness so that its key-line drives, times the sharpness, spread by SHARP over the text; and, because
    layers 3 and 4 read the bank, their switches once more with the bank as it now is."""
    with torch.no_grad():
        if net.hold:
            c3.start_up(net, cal, seed)
        net.links.temp.zero_()
        probe = {}
        net(cal, net.start(cal.shape[0]), probe)
        net.links.temp.copy_(torch.log(SHARP / probe["key_drive"].std(dim=(0, 1, 3)).clamp_min(1e-6)))
        if net.hold:
            c3.start_up(net, cal, seed)


def width_for(name, target=None):
    """The width at which the arm trains closest to `target` numbers."""
    target = target or c3.TARGET
    count = lambda w: LinkCascade(c3.V, w, 1, "cpu", hold="H" in name).trained()  # noqa: E731
    lo, hi = 16, 512
    while hi - lo > 1:
        md = (lo + hi) // 2
        lo, hi = (md, hi) if count(md) < target else (lo, md)
    return min((lo, hi), key=lambda w: abs(count(w) - target))


class Arm(c3.Arm):
    """circuit_lang3's arm, with this script's two added. Any other name is circuit_lang3's own."""

    def __init__(self, name, seed, dev, target=None, cal=None):
        if name not in ARMS:
            super().__init__(name, seed, dev, target, cal)
            return
        self.name = self.arm = name
        self.dev = dev
        self.net = LinkCascade(c3.V, width_for(name, target), seed, dev, hold="H" in name)
        if cal is not None:
            start_up(self.net, cal.to(dev), seed)
        self.size, self.numbers = self.net.W, self.net.trained()
        self.live = self.net.live()
        self.trims = "H" in name

    def groups(self, lr0):
        """lr0 is the links' own rate. The circuit's numbers step at CL3's rate, a memory cell's switch at SW_STEP of
        it; circuit_lang3.practice multiplies lr0 by a group's scale."""
        if self.name not in ARMS:
            return super().groups(lr0)
        own, rate = self.net.own(), circuit_rate()
        sw = [p for n, p in self.net.named_parameters() if n.startswith(("sw_", "s_"))]
        ids = {id(p) for p in own} | {id(p) for p in sw}
        out = [dict(params=[p for p in self.live if id(p) not in ids], lr=rate, scale=rate / lr0)]
        if sw:
            out.append(dict(params=sw, lr=rate * c3.SW_STEP, scale=rate * c3.SW_STEP / lr0))
        return out + [dict(params=own, lr=lr0, scale=1.0)]


def practice(name, seed, dev, lr0, stop=None):
    """circuit_lang3.practice, building this script's arms."""
    keep, c3.Arm = c3.Arm, Arm
    try:
        return c3.practice(name, seed, dev, lr0, stop=stop)
    finally:
        c3.Arm = keep


def look(net, text):
    """The bank after practice, over the text, per head: the mean activity of the strongest key line (1.0: one line
    takes all), how many lines it takes to hold 90% of the activity on average, the mean write strength, and the
    share of links more than 0.05 from rest at the end."""
    with torch.no_grad():
        probe = {}
        net(text, net.start(text.shape[0]), probe)
        k, G = probe["key"], probe["links"]
        srt = k.sort(-1, descending=True).values.cumsum(-1)
        r = lambda v: [round(float(u), 3) for u in v]  # noqa: E731
        return dict(strongest=r(k.max(-1).values.mean((0, 1))), lines_for_90=r(((srt < 0.9).sum(-1) + 1).float().mean((0, 1))),
                    strength=r(probe["strength"].mean((0, 1))), moved=r(((G - REST).abs() > 0.05).float().mean((0, 2, 3))),
                    sharpness=r(net.links.temp.exp()), null=r(net.links.null.exp()))


def net_path(name, seed):
    return c3.NETS / f"cl6_{name}_s{seed}.pt"


def bench_with(arm, flag):
    """The fresh sessions from rest with the links wiped at every line end, or with the bank cut."""
    setattr(arm.net, flag, True)
    try:
        return cl.bench(arm, tw.PRACTICE_TURNS)
    finally:
        setattr(arm.net, flag, False)


def run(name, seed, dev, lr0, tag="", stop=None):
    OUT.mkdir(parents=True, exist_ok=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    arm, log, seconds, st = practice(name, seed, dev, lr0, stop=stop)
    res = dict(arm=name, seed=seed, lr=lr0, circuit_lr=circuit_rate(), updates=len(log) * 100, numbers=arm.numbers,
               size=arm.size, own=sum(p.numel() for p in arm.net.own()), log=log, seconds=round(seconds, 1),
               device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if dev == "cuda":
        res["card_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    if not tag:                                              # a pilot keeps its practice log only
        assert cl.TEST_B == c3.B
        res["fresh"] = cl.bench(arm, tw.PRACTICE_TURNS)
        res["long"] = cl.bench(arm, tw.LONG_TURNS)
        res["fresh_on"] = c3.bench_from(arm, tw.PRACTICE_TURNS, st)
        res["long_on"] = c3.bench_from(arm, tw.LONG_TURNS, st)
        res["fresh_wiped"] = bench_with(arm, "wipe")
        res["fresh_cut"] = bench_with(arm, "cut_links")
        res["sample"] = cl.say(arm, cl.SAMPLE)
        text = torch.from_numpy(tw.readers(seed, 16, 513)[:, :512].astype(np.int64)).to(dev)
        res["look_end"] = look(arm.net, text)
        res["beta"] = round(float(arm.net.beta.detach()), 3)
        c3.NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), net_path(name, seed))
        torch.save(st, c3.NETS / f"cl6_{name}_s{seed}_state.pt")
    fname = f"{tag}{name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
    (OUT / f"{fname}.json").write_text(json.dumps(res, indent=1))
    tail = (f"from rest: told {res['fresh']['told']}% (11 turns or more {res['fresh']['gap']['11+']}%) long "
            f"{res['long']['told']}% bits {res['fresh']['bits']}; carried on: told {res['fresh_on']['told']}%; links wiped "
            f"at line ends: told {res['fresh_wiped']['told']}%; bank cut: told {res['fresh_cut']['told']}%") \
        if not tag else f"practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}"
    print(f"[{fname}] {tail}", flush=True)


# ------------------------------------------------------------------------------------ the rate search and the runs
def pilot_rows():
    rows = []
    for p in sorted(OUT.glob(f"pilot*_s{PILOT_SEED}_lr*.json")):
        r = json.loads(p.read_text())
        ok = r["updates"] >= PILOT_STOP and r["log"]
        rows.append((r["arm"], r["lr"], r["log"][-1]["bits"] if ok else float("inf"), r["updates"], r["seconds"]))
    return sorted(rows)


def best(rows, arm):
    return min((bits, lr) for a, lr, bits, *_ in rows if a == arm)


def wider(rows, arm):
    """circuit_lang5.wider: one step past an arm's better rate if that is the highest or the lowest it has tried,
    at most MAX_STEPS times each way."""
    tried = sorted(lr for a, lr, *_ in rows if a == arm)
    if not tried:
        return None
    lr = best(rows, arm)[1]
    if lr == tried[-1] and sum(t > max(PILOT_RATES) * 1.0001 for t in tried) < MAX_STEPS:
        return round(lr * STEP, 6)
    if lr == tried[0] and sum(t < min(PILOT_RATES) * 0.9999 for t in tried) < MAX_STEPS:
        return round(lr / STEP, 6)
    return None


def fit(jobs):
    """No more runs at a time than the card has room for now (card.json: the selftest's reading of each arm's most
    and of the card's free memory when it ran)."""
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
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang6.py"), "run", "--arm", a, "--seed", str(s),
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


def pilot(jobs, arms=ARMS):
    """Each arm's links at the two starting rates; then, as long as an arm's better rate is at the edge of what it
    has tried, one more rate past that edge, at most MAX_STEPS times each way."""
    Pl = lambda a, lr: (a, PILOT_SEED, lr, "pilot", PILOT_STOP)  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    have = {(a, lr) for a, lr, *_ in pilot_rows()}
    launch([Pl(a, lr) for lr in PILOT_RATES for a in arms if (a, lr) not in have], jobs)
    while True:
        rows = pilot_rows()
        more = [Pl(a, lr) for a, lr in ((a, wider(rows, a)) for a in arms) if lr is not None]
        if not more:
            break
        launch(more, jobs)
    rows = pilot_rows()
    for row in rows:
        print("  %s links' own lr %g: %.4f bits (%d updates, %.0f s)" % row, flush=True)
    rates = OUT / "rates.json"
    pick = json.loads(rates.read_text()) if rates.exists() else {}
    pick.update({a: best(rows, a)[1] for a in arms})
    rates.write_text(json.dumps(pick))
    print(f"the links' rates for the marked runs: {pick}", flush=True)


# ------------------------------------------------------------------------------------ digest
def digest():
    got = {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(OUT.glob("C*_s?.json")))
           if "fresh" in r}
    L = [f"CL6 (circuit_lang6.py; {MARKS}): links that remember, the owner's idea of 15 December.",
         "CF: the cascade with a bank of links between layers 2 and 3 (4 heads, 64 key lines and 24 value lines a head; "
         "a link is written when its key line was active on the beat before, and read through the present key). CFH: the "
         "same on the cascade with memory cells. About 1,000,000 trained numbers; 6,000 updates of 64 readers x 256 "
         "characters of talk_world.py's text; CL3's practice and tests.",
         "'told': questions about things the session told, right to the letter, fresh sessions of 6-20 turns from rest; "
         "'late': the same 11 turns or more after the thing was told or changed; 'long': sessions of 30-48 turns; "
         "'wiped': fresh sessions again with every link put back to rest at every line end; 'cut': with the bank's "
         "outputs held at rest. C and CH are CL3's runs (its digest of 04:52 UTC on 15 December).", ""]
    rows = pilot_rows()
    if rows:
        pick = json.loads((OUT / "rates.json").read_text()) if (OUT / "rates.json").exists() else {}
        L.append(f"The rate search (seed {PILOT_SEED}, not marked): practice bits a character over updates {PILOT_STOP - 99}-"
                 f"{PILOT_STOP}, by the links' own starting rate; '*' is the rate the arm's marked runs use")
        L += [f"  {a:4s} lr {lr:<8g} {bits:.4f}{' *' if pick.get(a) == lr else '  '}  ({n} updates, {sec / max(n, 1):.3f} s/update)"
              for a, lr, bits, n, sec in rows] + [""]
    c = lambda v: "     -" if v is None else f"{v:6.2f}"  # noqa: E731
    L.append("arm  seed  own lr   numbers cells    own   bits |   told   late not-told   long | carried on | wiped    cut | s/update")
    for name in ("C", "CH"):
        for i, s in enumerate(SEEDS):
            r = CL3[name]
            L.append(f"{name:4s} {s:4d}       - {'-':>9s} {'-':>5s} {'-':>6s} {r['bits'][i]:6.4f} | {c(r['told'][i])} {c(r['late'][i])} "
                     f"{'-':>8s} {c(r['long'][i])} | {'-':>10s} | {'-':>5s} {'-':>6s} | (CL3)")
    for (a, s), r in sorted(got.items()):
        f = r["fresh"]
        L.append(f"{a:4s} {s:4d} {r['lr']:7g} {r['numbers']:9,d} {r['size']:5d} {r['own']:6,d} {f['bits']:6.4f} | {c(f['told'])} "
                 f"{c(f['gap']['11+'])} {c(f['untold']):>8s} {c(r['long']['told'])} | {c(r['fresh_on']['told']):>10s} | "
                 f"{c(r['fresh_wiped']['told'])} {c(r['fresh_cut']['told'])} | {r['seconds'] / max(r['updates'], 1):7.3f}")
    for title, pick_ in (("Questions about things told, fresh, from rest, by thread", lambda r: r["fresh"]["thread"]),
                         ("The same, by the number of turns since the thing was last told or changed", lambda r: r["fresh"]["gap"]),
                         ("The same with the links wiped at every line end, by turns since", lambda r: r["fresh_wiped"]["gap"])):
        if got:
            cols = list(pick_(next(iter(got.values()))))
            L += ["", title, "arm  seed " + " ".join(f"{k:>8s}" for k in cols)]
            L += [f"{a:4s} {s:4d} " + " ".join(f"{c(pick_(r)[k]):>8s}" for k in cols) for (a, s), r in sorted(got.items())]
    if got:
        L += ["", "The bank after practice (look() in circuit_lang6.py, 16 readers x 512 characters from rest), per head: the "
              "strongest key line's mean activity; the lines it takes to hold 90% of the activity; the mean write strength; the "
              "share of links more than 0.05 from rest at the end; the sharpness; the conductance of the link to mid-rail"]
        L += [f"  {a} s{s}: {r['look_end']}" for (a, s), r in sorted(got.items())]
    L += ["", "MARKS (each on every one of seeds 1-3; fresh sessions from rest, questions about things told, unless said)"]
    for a in ARMS:
        rs = [got.get((a, s)) for s in SEEDS]
        if not all(rs):
            L.append(f"  {a}: {sum(r is not None for r in rs)} of 3 seeds in: no verdict")
            continue
        b, tag = CL3[BASE[a]], ("F" if a == "CF" else "H")
        told, on = [r["fresh"]["told"] for r in rs], [r["fresh_on"]["told"] for r in rs]
        late, bits = [r["fresh"]["gap"]["11+"] for r in rs], [r["fresh"]["bits"] for r in rs]
        wiped = [r["fresh_wiped"]["told"] for r in rs]
        ok = lambda v: "PASS" if v else "FAIL"  # noqa: E731
        L.append(f"  V0 ({a})  from rest and carried on agree within {M_V0:g} points: {told} / {on}: "
                 f"{ok(all(abs(x - y) <= M_V0 for x, y in zip(told, on)))}")
        L.append(f"  {tag}1  the links help: {a} {told} is {M_GAIN:g} points or more above {BASE[a]} {b['told']}: "
                 f"{ok(all(x >= y + M_GAIN for x, y in zip(told, b['told'])))}")
        L.append(f"  {tag}2  they keep things longer: at 11 turns or more {a} {late} is {M_LATE:g} points or more above {BASE[a]} "
                 f"{b['late']}: {ok(all(x is not None and x >= y + M_LATE for x, y in zip(late, b['late'])))}")
        L.append(f"  {tag}3  it is the links that do it: wiped at every line end {a} gives {wiped}, {M_WIPE:g} points or more below "
                 f"{told}: {ok(all(x <= y - M_WIPE for x, y in zip(wiped, told)))}")
        L.append(f"  {tag}4  the wording does not pay for it: bits a character {bits} within {M_BITS:g} of {BASE[a]}'s {b['bits']} or "
                 f"below: {ok(all(x <= y + M_BITS for x, y in zip(bits, b['bits'])))}")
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

    # 1. the bank by itself, its drives set by hand: one key line a symbol, a value a symbol, full strength, no null link
    torch.manual_seed(0)
    V, m = c3.V, LinkMemory(8, 1)
    with torch.no_grad():
        for p_ in m.parameters():
            p_.zero_()
        m.k_x.copy_(40.0 * F.one_hot(torch.arange(V) % D_KEY, D_KEY).float().repeat(1, HEADS))
        code = torch.linspace(-3.0, 3.0, V)
        m.v_x.copy_(code[:, None].expand(V, HEADS * D_VAL))
        m.w_b.fill_(40.0)
        m.null.fill_(-40.0)
    seq = [5, 9, 5, 11, 9, 5, 5, 12, 9, 0, 5, 9]
    x = torch.tensor([seq])
    z = torch.zeros(1, len(seq), 8) + 0.5
    G0, k0 = torch.full((1, HEADS, D_KEY, D_VAL + 1), REST), torch.zeros(1, HEADS, D_KEY)
    o, G1, _ = m(x, z, z, G0, k0)
    o = o.view(1, len(seq), HEADS, D_VAL + 1)
    want, flag, held, prev = [], [], {}, None
    for s_ in seq:                                           # what a table kept by hand gives
        want.append(float(torch.sigmoid(code[held[s_]])) if s_ in held else REST)
        flag.append(1.0 if s_ in held else REST)
        if prev is not None:
            held[prev] = s_
        prev = s_
    good1 = torch.allclose(o[0, :, 0, 0], torch.tensor(want), atol=1e-5) and torch.allclose(o[0, :, 2, -1], torch.tensor(flag), atol=1e-5)
    ow, Gw, kw = m(x, z, z, G0, k0, wipe=True)
    ow = ow.view(1, len(seq), HEADS, D_VAL + 1)
    good1 &= float((ow[0, 10:, 0, :] - REST).abs().max()) < 1e-6 and torch.equal(ow[0, :10], o[0, :10]) \
        and float((G1 - REST).abs().max()) > 0.3
    tell("1. the bank alone, set by hand: reading a key gives what followed that key the last time, a later write "
         "replaces an earlier one, a key never written reads the middle of the rails, the always-high line tells the "
         "two apart, and a wipe at a line end empties every link", good1)
    # 2-8: the cascade with the links, small
    X, _, _ = c3.practice_text(5, 2)
    SMALL = 150_000
    cal = torch.from_numpy(X[:16, :c3.CAL_T3].astype(np.int64))
    arms = {n: Arm(n, 2, "cpu", target=SMALL, cal=cal) for n in ARMS}
    xs = torch.from_numpy(X[:3, 300:396].astype(np.int64))
    sizes = {n: (a.numbers, a.size, sum(p.numel() for p in a.net.own())) for n, a in arms.items()}
    live_count = {n: sum(p.numel() for p in a.net.live()) for n, a in arms.items()}
    tell("2. both arms are built near the size asked for, the count of trained numbers is the count of what Adam is "
         "given less the links the masks leave out, and the state has the links and the last key in it",
         all(abs(v[0] - SMALL) < 0.03 * SMALL for v in sizes.values())
         and all(a.numbers <= live_count[n] for n, a in arms.items())
         and all(a.net.start(2)["links"].shape == (2, HEADS * D_KEY * (D_VAL + 1)) and a.net.start(2)["lkey"].shape == (2, HEADS * D_KEY)
                 for a in arms.values())
         and len(arms["CFH"].groups(0.005)) == 3 and len(arms["CF"].groups(0.005)) == 2
         and sum(len(g_["params"]) for g_ in arms["CFH"].groups(0.005)) == len(arms["CFH"].live),
         "; ".join(f"{n}: {v[0]:,} numbers, {v[1]} cells, {v[2]:,} of the links' own" for n, v in sizes.items()))
    good3, worst = True, 0.0
    with torch.no_grad():
        for n, a in arms.items():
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
            good3 &= d1 < 2e-3 and d2 < 2e-3 and ds < 2e-3 and float((st_w["links"] - REST).abs().max()) > 0.05
    tell("3. a stretch read whole, in two parts, and beat by beat (the state handed on each time) gives the same "
         "logits and ends in the same state, the links among it", good3, f"largest difference {worst:.2e}")
    with torch.no_grad():
        a = arms["CF"]
        base, _ = a.net(xs, a.net.start(3))
        x2 = xs.clone()
        x2[:, 50] = (x2[:, 50] + 7) % (V - 1)
        alt, _ = a.net(x2, a.net.start(3))
        before, after = float((alt[:, :50] - base[:, :50]).abs().max()), float((alt[:, 50:] - base[:, 50:]).abs().max())
    tell("4. nothing reaches back: a character changed at beat 51 leaves every earlier logit as it was and changes "
         "later ones", before < 1e-6 and after > 1e-4, f"before {before:.1e}, after {after:.1e}")
    a = arms["CFH"]
    with torch.no_grad():
        _, st = a.net(xs, a.net.start(3))
        pick = torch.tensor([True, False, True])
        rs = a.rest(st, pick)
    tell("5. a reader put to rest has its links at the middle of the rails and no last key, and the others keep theirs",
         bool((rs["links"][0] == REST).all()) and bool((rs["lkey"][2] == 0).all()) and torch.equal(rs["links"][1], st["links"][1])
         and torch.equal(rs["v2"][1], st["v2"][1]) and bool((rs["v2"][0] == 0.5).all()))
    with torch.no_grad():
        a = arms["CF"]
        plain, _ = a.net(xs, a.net.start(3))
        a.net.wipe = True
        wiped, st_wiped = a.net(xs, a.net.start(3))
        a.net.wipe = False
        a.net.cut_links = True
        cut, _ = a.net(xs, a.net.start(3))
        a.net.cut_links = False
        keep = a.net.links.w_b.clone()
        a.net.links.w_b.fill_(-60.0)                         # a bank that never writes
        never, _ = a.net(xs, a.net.start(3))
        a.net.links.w_b.copy_(keep)
        first_end = int((xs[0] == 0).nonzero()[0])
    tell("6. the two extra tests do what they say: wiping at line ends changes nothing before the first line end and "
         "something after; a bank that is cut gives what a bank that never writes gives",
         float((wiped[0, :first_end + 1] - plain[0, :first_end + 1]).abs().max()) == 0.0 and float((wiped - plain).abs().max()) > 1e-4
         and float((cut - never).abs().max()) < 1e-5 and float((cut - plain).abs().max()) > 1e-4,
         f"first line end at beat {first_end + 1}")
    a = arms["CF"]
    lg, _ = a.net(xs, a.net.start(3))
    lg[:, -1].logsumexp(-1).sum().backward()
    gv = a.net.links.v_x.grad
    early = int(xs[0, 3])
    tell("7. the last beat's logits depend, through the links, on what was written long before: the gradient reaches "
         "the value drive of a character read 90 beats earlier, and every one of the links' own numbers",
         gv is not None and float(gv[early].abs().max()) > 0 and all(p_.grad is not None and float(p_.grad.abs().max()) > 0
                                                                     for p_ in a.net.own()))
    for p_ in a.net.parameters():
        p_.grad = None
    keep_all = (OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS, c3.B, c3.L, c3.UPDATES, c3.TARGET)
    good8, note8 = False, ""
    with tempfile.TemporaryDirectory() as tmp:
        globals()["OUT"] = Path(tmp) / "res"
        c3.NETS, cl.TEST_B, cl.TEST_CHARS = Path(tmp) / "nets", 8, 3000
        c3.B, c3.L, c3.UPDATES, c3.TARGET = 8, 64, 100, 120_000
        try:
            run("CFH", 1, "cpu", 0.005)
            run("CF", 7, "cpu", 0.005, tag="pilot", stop=100)
            r = json.loads((OUT / "CFH_s1.json").read_text())
            digest()
            arm2 = Arm("CFH", 1, "cpu")
            arm2.net.load_state_dict(torch.load(net_path("CFH", 1)))
            good8 = cl.say(arm2, cl.SAMPLE[:4]) == r["sample"][:4] and "fresh_wiped" in r and "fresh_cut" in r \
                and (OUT / "digest.txt").exists() and len(r["look_end"]["strongest"]) == HEADS and pilot_rows()[0][0] == "CF"
            note8 = f"practice bits at update 100: {r['log'][0]['bits']}"
        finally:
            globals()["OUT"] = keep_all[0]
            c3.NETS, cl.TEST_B, cl.TEST_CHARS, c3.B, c3.L, c3.UPDATES, c3.TARGET = keep_all[1:]
    tell("8. toy runs go end to end: practice with trims, the tests with the links wiped and cut, the look, the files, "
         "the digest, and a saved network opened again says what it said", good8, note8)
    if dev == "cuda":                                        # the pace and the card memory of each arm at full size
        peak = {}
        Xc, Yc, _ = c3.practice_text(5, 6)
        for n in ARMS:
            torch.cuda.reset_peak_memory_stats()
            arm = Arm(n, 1, dev, cal=torch.from_numpy(Xc[:cl.CAL_B, :c3.CAL_T3].astype(np.int64)))
            opt = torch.optim.Adam(arm.groups(0.005))
            st = arm.start(c3.B)
            t0 = time.perf_counter()
            for u in range(6):
                xb = torch.from_numpy(Xc[:, u * c3.L:(u + 1) * c3.L].astype(np.int64)).to(dev)
                yb = torch.from_numpy(Yc[:, u * c3.L:(u + 1) * c3.L].astype(np.int64)).to(dev)
                if arm.trims and u % c3.TRIM_EVERY == 0:
                    c3.trim(arm.net, xb, st)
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
        tell("9. on the card: both arms practise at full size, and the card's free memory and each arm's most are "
             "written down for the launcher", all(math.isfinite(v) for v in peak.values()),
             f"{round(free / 2 ** 30, 1)} GB free of {round(total / 2 ** 30, 1)}")
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "pilot", "all", "digest"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS), help="the arms to search or run now, for example CF")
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
    elif a.cmd == "pilot":
        pilot(a.jobs, arms)
    elif a.cmd == "all":
        pick = json.loads((OUT / "rates.json").read_text())
        assert set(arms) <= set(pick), "the search has not chosen a rate for every arm asked for"
        launch([(arm, s, pick[arm], "", None) for s in SEEDS for arm in arms
                if not (OUT / f"{arm}_s{s}.json").exists()], a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
