"""CL5 (15 December 2026): clumps that keep nothing, inside the cascade. Pass marks: pass_marks_cl5_clumps.txt.

The owner's idea of 15 December: mix clumps of transformers into the circuit. The circuit passes its own voltages
to a transformer and gets something back; the transformer remembers nothing, that is the circuit's job; it only
crunches the voltages. Is that still one continuous, stateful model, and does it help?

It is one model as long as the clump keeps nothing from one beat to the next and is trained together with the
circuit. Here a clump sits in circuit_lang3.py's cascade between layers 2 and 3. At the start of every beat it is
given the character arriving and the voltages of layers 1 and 2 as they stand; it gives back 96 values between
the rails, which stay put through that beat's small steps and are read by layers 3 and 4 and the output cells
through a rising and a falling gate each, as any cell is read. The state carried from one stretch of text to the
next is the cascade's own cell voltages and nothing else (selftest 3). Layers 1 and 2 do not read the clump: this
is the one-way half of the idea, which keeps the cascade's exact scan; a clump whose values go back into the cells
it reads is a loop, and is left for a later test (pass marks). Three clumps, the cascade's width cut back so that
each arm still trains about a million numbers:

  CA  lookup cells: attention built from circuit parts. The cells of layers 1 and 2 are taken sixteen at a time
      as slots. A slot shows a key, and each of six heads a query: weighted sums of voltages. A head's output node
      is tied to the same-numbered cell of every slot by a link whose conductance is the exponential of how well
      the head's query matches that slot's key, and by one more link to the middle of the rails. A node's voltage
      settles at the average of what it is tied to, weighted by conductance, so each head reads out the slot that
      matches (or a blend). That average is the arithmetic of a transformer's attention, to the letter.
  CT  an ordinary transformer: the character, the same slots and six read-out tokens as a sequence, two blocks
      (attention over the sequence, then a two-layer network), 40 numbers a token.
  CM  an ordinary network with no attention: two hidden layers of 128 over the same inputs. It tells more
      arithmetic a beat ("density") apart from looking things up.
  C   no clump: circuit_lang3.py's own marked runs of the cascade, not run again.

Practice, text and tests are CL3's (64 readers x 256 characters, restarts, 6,000 updates). The circuit's numbers
step at the rate CL3's pilot chose for C; a clump's own numbers are ordinary weights and take their own, much
smaller rate, piloted as the GRU's was.

usage (from lane_bench/):
  python -I -B -u circuit_lang5.py check
  python -I -B -u circuit_lang5.py run --arm CA --seed 1 --lr 0.005 [--tag pilot --stop 600]
  python -I -B -u circuit_lang5.py pilot [--jobs 3] [--arms CA,CT,CM]   the pilot's runs, then the rates chosen
  python -I -B -u circuit_lang5.py all [--jobs 3] [--arms CA,CT,CM]     the marked runs, then the digest
  python -I -B -u circuit_lang5.py digest
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import layered as ly  # noqa: E402
import talk_world as tw  # noqa: E402

OUT = HERE / "results" / "circuit_lang5"
CL3_OUT = c3.OUT
MARKS = "pass_marks_cl5_clumps.txt"
ARMS = ("CA", "CT", "CM")
KIND = dict(CA="lookup cells", CT="a transformer", CM="a plain network", C="no clump")
SEEDS = c3.SEEDS
V, S, DT = c3.V, c3.S, c3.DT
SLOT, HEADS = 16, 6                                          # cells a slot; heads (CA) or read-out tokens (CT)
N_C = SLOT * HEADS                                           # values a clump gives back
D_KEY = 16                                                   # CA: numbers in a key and in a query
D_TF, TF_BLOCKS, TF_HEADS = 40, 2, 4                         # CT
H_MLP = 128                                                  # CM
PILOT_SEED, PILOT_STOP = c3.PILOT_SEED, c3.PILOT_STOP
PILOT_RATES = (0.002, 0.005)                                 # a clump's own rate: the GRU's two starting rates
STEP, MAX_STEPS = c3.STEP, c3.MAX_STEPS
M_V0, M_GAIN, M_NEAR, M_BITS = 10.0, 5.0, 5.0, 0.02          # the marks' numbers, as the pass marks give them
ROOM_GB = 0.9                                                # what a run takes on the card beyond its own tensors
P = nn.Parameter


def circuit_rate():
    """The rate CL3's pilot chose for the cascade; the circuit's numbers step at it in every arm here."""
    return json.loads((CL3_OUT / "rates.json").read_text())["C"]


def slots(v1, v2):
    """Layers 1 and 2 as slots: (.., W) and (.., W) -> (.., slots, SLOT). Cells past the last whole slot of a layer
    are in no slot."""
    g = v1.shape[-1] // SLOT
    n = g * SLOT
    return torch.cat([v1[..., :n].unflatten(-1, (g, SLOT)), v2[..., :n].unflatten(-1, (g, SLOT))], -2)


# ------------------------------------------------------------------------------------ the three clumps
class Lookup(nn.Module):
    """CA. Every head's output node j is tied to cell j of every slot by a link of conductance exp(match), and to
    the middle of the rails by a link of conductance exp(null)."""

    def __init__(self, W, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed * 7919 + 5)
        rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
        G = 2 * (W // SLOT)
        self.key = P(rn(G, D_KEY, SLOT) / math.sqrt(SLOT))   # a slot's key: sums of its own cells' voltages
        self.key_b = P(torch.zeros(G, D_KEY))
        self.q_x = P(0.5 * rn(V, HEADS * D_KEY))             # a head's query: the character arriving ...
        self.q_v = P(rn(HEADS * D_KEY, 2 * W) / math.sqrt(2 * W))    # ... and sums of layers 1 and 2
        self.q_b = P(torch.zeros(HEADS * D_KEY))
        self.temp = P(torch.zeros(HEADS))                    # log of how sharply a match picks (set by start_up)
        self.null = P(torch.zeros(HEADS))                    # log conductance of the link to the middle of the rails

    def match(self, x, v1, v2):
        vals = slots(v1, v2)
        k = torch.einsum("gds,btgs->btgd", self.key, vals - 0.5) + self.key_b
        q = self.q_x[x] + (torch.cat([v1, v2], -1) - 0.5) @ self.q_v.T + self.q_b
        return torch.einsum("bthd,btgd->bthg", q.unflatten(-1, (HEADS, D_KEY)), k) / math.sqrt(D_KEY), vals

    def forward(self, x, v1, v2, probe=None):
        m, vals = self.match(x, v1, v2)
        lg = torch.cat([m * self.temp.clamp(-4.0, 6.0).exp()[:, None],
                        self.null[:, None].expand(*m.shape[:2], HEADS, 1)], -1)
        share = torch.softmax(lg, -1)                        # each link's share of the node's total conductance
        if probe is not None:
            probe["match"], probe["share"] = m, share
        return (torch.einsum("bthg,btgs->bths", share[..., :-1], vals) + 0.5 * share[..., -1:]).flatten(-2)


class Block(nn.Module):
    """One transformer block, written out: attention over the sequence, then a two-layer network, each added to
    what came in, each after a normalising step."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, h):
        Bn, n, d = h.shape
        q, k, v = self.qkv(self.n1(h)).view(Bn, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        h = h + self.proj(a.transpose(1, 2).reshape(Bn, n, d))
        return h + self.f2(F.gelu(self.f1(self.n2(h))))


class Transformer(nn.Module):
    """CT. The sequence at a beat: the character, one token a slot, HEADS read-out tokens. What the read-out tokens
    hold after the blocks becomes the SLOT values each gives back."""

    def __init__(self, W, seed):
        super().__init__()
        torch.manual_seed(seed * 7919 + 6)
        G = 2 * (W // SLOT)
        self.emb = nn.Embedding(V, D_TF)
        self.inp = P(torch.randn(G, D_TF, SLOT) / math.sqrt(SLOT))
        self.pos = P(0.5 * torch.randn(G, D_TF))
        self.read = P(0.5 * torch.randn(HEADS, D_TF))
        self.blocks = nn.ModuleList(Block(D_TF, TF_HEADS) for _ in range(TF_BLOCKS))
        self.norm, self.out = nn.LayerNorm(D_TF), nn.Linear(D_TF, SLOT)

    def forward(self, x, v1, v2, probe=None):
        Bn, T = x.shape
        tok = torch.einsum("gds,btgs->btgd", self.inp, slots(v1, v2) - 0.5) + self.pos
        h = torch.cat([self.emb(x)[:, :, None, :], tok, self.read.expand(Bn, T, HEADS, D_TF)], 2).flatten(0, 1)
        for blk in self.blocks:
            h = blk(h)
        return torch.sigmoid(self.out(self.norm(h[:, -HEADS:]))).reshape(Bn, T, N_C)


class Plain(nn.Module):
    """CM. The same inputs through two hidden layers; nothing in it compares one thing with another."""

    def __init__(self, W, seed):
        super().__init__()
        torch.manual_seed(seed * 7919 + 7)
        self.emb = nn.Embedding(V, H_MLP)
        self.l1, self.l2, self.l3 = nn.Linear(2 * W, H_MLP), nn.Linear(H_MLP, H_MLP), nn.Linear(H_MLP, N_C)

    def forward(self, x, v1, v2, probe=None):
        h = F.gelu(self.emb(x) + self.l1(torch.cat([v1, v2], -1) - 0.5))
        return torch.sigmoid(self.l3(F.gelu(self.l2(h))))


CLUMPS = dict(A=Lookup, T=Transformer, M=Plain)


# ------------------------------------------------------------------------------------ the cascade with a clump
class ClumpCascade(c3.Cascade):
    """circuit_lang3.Cascade (no memory cells, no looped layer) with a clump between layers 2 and 3. Layers 3 and 4
    and the output cells are made again with N_C more sources; everything else is the cascade's."""

    def __init__(self, V_, width, seed, dev, kind):
        super().__init__(V_, width, seed, dev)
        self.kind, W = kind, width
        mk = lambda d_in, w, k: ly.ConductanceLayer(d_in, w, 2, seed * 100 + k, dev, rise_only_first=V_,  # noqa: E731
                                                    log_cap=True)
        self.L3 = mk(V_ + 2 * W + N_C, W, 3)                 # sources in order: lanes, layer 1, layer 2, the clump
        self.L4 = mk(V_ + 3 * W + N_C, W, 4)                 # ... then layer 3
        self.Lout = mk(V_ + 4 * W + N_C, V_, 5)              # ... then layer 4
        g = torch.Generator(device=dev).manual_seed(seed * 100 + 19)     # the clump's values are read through gates
        r1, r2, r3, r4 = (torch.rand(N_C, generator=g, device=dev, dtype=torch.float64) for _ in range(4))
        a_p = 6.0 + 6.0 * r1                                 # drawn as the cascade draws a layer's gates
        a_n = -(6.0 + 6.0 * r3)
        self.c_a = P(torch.cat([a_p, a_n]))
        self.c_b = P(torch.cat([-a_p * (0.45 + 0.33 * r2), -a_n * (0.22 + 0.33 * r4)]))
        self.clump = CLUMPS[kind](W, seed).to(dev)

    def own(self):
        """The clump's own numbers: ordinary weights, not conductances."""
        return list(self.clump.parameters())

    def trained(self):
        return super().trained() + 4 * N_C + sum(p.numel() for p in self.own())

    def forward(self, x, st, probe=None):
        """x: (B, T) symbols. Returns the logits after every beat (B, T, V) and the state after the last beat: the
        cascade's cell voltages. The clump adds nothing to the state."""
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
        o = self.clump(x, v1[:, 0:N:S], v2[:, 0:N:S], probe)             # from the voltages at each beat's start
        a, b = self.c_a.to(dt), self.c_b.to(dt)
        gc = (torch.sigmoid(o * a[:N_C] + b[:N_C]).repeat_interleave(S, dim=1),      # and held through the beat
              torch.sigmoid(o * a[N_C:] + b[N_C:]).repeat_interleave(S, dim=1))
        if probe is not None:
            probe["clump"] = o
        v3 = self._layer(3, self.L3, [g0, g1, g2, gc], st["v3"], probe)
        g3 = self._bank(v3, 3)
        v4 = self._layer(4, self.L4, [g0, g1, g2, gc, g3], st["v4"], probe)
        g4 = self._bank(v4, 4)
        vo = self._layer(5, self.Lout, [g0, g1, g2, gc, g3, g4], st["vo"], probe)
        new = dict(v_in=v_in[:, -1].detach(), v1=v1[:, -1].detach(), v2=v2[:, -1].detach(), v3=v3[:, -1].detach(),
                   v4=v4[:, -1].detach(), vo=vo[:, -1].detach())
        return self.beta.to(dt) * vo[:, S::S], new


def start_up(net, cal):
    """CA only: with the heads' sharpness at one, the matches are measured on the calibration text and each head's
    sharpness is set so that its matches spread by one. No answer is used. CT and CM start as they are made."""
    if net.kind != "A":
        return
    with torch.no_grad():
        net.clump.temp.zero_()
        probe = {}
        net(cal, net.start(cal.shape[0]), probe)
        net.clump.temp.copy_(-torch.log(probe["match"].std(dim=(0, 1, 3)).clamp_min(1e-6)))


def width_for(name, target=None):
    """The width at which the arm trains closest to `target` numbers."""
    target = target or c3.TARGET
    count = lambda w: ClumpCascade(V, w, 1, "cpu", name[1]).trained()  # noqa: E731
    lo, hi = 2 * SLOT, 512
    while hi - lo > 1:
        md = (lo + hi) // 2
        lo, hi = (md, hi) if count(md) < target else (lo, md)
    return min((lo, hi), key=lambda w: abs(count(w) - target))


class Arm(c3.Arm):
    """circuit_lang3's arm, with this script's three added. Any other name is circuit_lang3's own."""

    def __init__(self, name, seed, dev, target=None, cal=None):
        if name not in ARMS:
            super().__init__(name, seed, dev, target, cal)
            return
        self.name = self.arm = name
        self.dev = dev
        self.net = ClumpCascade(V, width_for(name, target), seed, dev, name[1])
        if cal is not None:
            start_up(self.net, cal.to(dev))
        self.size, self.numbers = self.net.W, self.net.trained()
        self.live = self.net.live()
        self.trims = False

    def groups(self, lr0):
        """lr0 is the clump's own rate. The circuit's numbers (the clump's gates among them) step at the rate CL3
        chose for the cascade; circuit_lang3.practice multiplies lr0 by a group's scale."""
        if self.name not in ARMS:
            return super().groups(lr0)
        own = self.net.own()
        ids, rate = {id(p) for p in own}, circuit_rate()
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
    """CA after practice: how its heads use their links. Per head, over the text: the mean share of the strongest
    link (1.0: it always reads one slot whole), and the mean share of the link to the middle of the rails."""
    if net.kind != "A":
        return None
    with torch.no_grad():
        probe = {}
        net(text, net.start(text.shape[0]), probe)
        sh = probe["share"]
        return dict(strongest=[round(float(v), 3) for v in sh[..., :-1].max(-1).values.mean((0, 1))],
                    middle=[round(float(v), 3) for v in sh[..., -1].mean((0, 1))],
                    slots=sh.shape[-1] - 1, sharpness=[round(float(v), 2) for v in net.clump.temp.exp()])


def net_path(name, seed):
    return c3.NETS / f"cl5_{name}_s{seed}.pt"


def run(name, seed, dev, lr0, tag="", stop=None):
    OUT.mkdir(parents=True, exist_ok=True)
    arm, log, seconds, st = practice(name, seed, dev, lr0, stop=stop)
    res = dict(arm=name, seed=seed, lr=lr0, circuit_lr=circuit_rate(), updates=len(log) * 100, numbers=arm.numbers,
               size=arm.size, own=sum(p.numel() for p in arm.net.own()), log=log, seconds=round(seconds, 1),
               device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if not tag:                                              # a pilot keeps its practice log only
        assert cl.TEST_B == c3.B
        res["fresh"] = cl.bench(arm, tw.PRACTICE_TURNS)
        res["long"] = cl.bench(arm, tw.LONG_TURNS)
        res["fresh_on"] = c3.bench_from(arm, tw.PRACTICE_TURNS, st)
        res["long_on"] = c3.bench_from(arm, tw.LONG_TURNS, st)
        res["sample"] = cl.say(arm, cl.SAMPLE)
        text = torch.from_numpy(tw.readers(seed, 16, 513)[:, :512].astype(np.int64)).to(dev)
        res["look_end"] = look(arm.net, text)
        res["beta"] = round(float(arm.net.beta.detach()), 3)
        c3.NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), net_path(name, seed))
        torch.save(st, c3.NETS / f"cl5_{name}_s{seed}_state.pt")
    fname = f"{tag}{name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
    (OUT / f"{fname}.json").write_text(json.dumps(res, indent=1))
    tail = (f"from rest: told {res['fresh']['told']}% long {res['long']['told']}% bits {res['fresh']['bits']}; carried "
            f"on: told {res['fresh_on']['told']}% long {res['long_on']['told']}% bits {res['fresh_on']['bits']}") \
        if not tag else f"practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}"
    print(f"[{fname}] {tail}", flush=True)


# ------------------------------------------------------------------------------------ the pilot and the launcher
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
    """circuit_lang3.wider for this script's starting rates: one step past an arm's better rate if that is the
    highest or the lowest it has tried, at most MAX_STEPS times each way."""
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
    """No more runs at a time than the card holds: the selftest on the card writes down the card's size and the
    most each arm's practice took (card.json). Without that file the number asked for stands."""
    p = OUT / "card.json"
    if not p.exists():
        return jobs
    card = json.loads(p.read_text())
    return max(1, min(jobs, int(card["total_gb"] // (max(card["peak_gb"].values()) + ROOM_GB))))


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
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang5.py"), "run", "--arm", a, "--seed", str(s),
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
    """Every arm's clump at its two starting rates; then, as long as an arm's better rate is at the edge of what it
    has tried, one more rate past that edge, at most MAX_STEPS times each way. The same rule for every arm."""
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
        print("  %s clump lr %g: %.4f bits (%d updates, %.0f s)" % row, flush=True)
    rates = OUT / "rates.json"
    pick = json.loads(rates.read_text()) if rates.exists() else {}
    pick.update({a: best(rows, a)[1] for a in arms})
    rates.write_text(json.dumps(pick))
    print(f"clump rates for the marked runs: {pick}", flush=True)


# ------------------------------------------------------------------------------------ digest
def digest():
    names = ("C",) + ARMS
    got = {}
    for name in names:
        for s in SEEDS:
            p = (CL3_OUT if name == "C" else OUT) / f"{name}_s{s}.json"
            if p.exists():
                got[(name, s)] = json.loads(p.read_text())
    have = lambda n: all((n, s) in got for s in SEEDS)  # noqa: E731
    lines = [f"CL5 (circuit_lang5.py; {MARKS}): clumps that keep nothing, between layers 2 and 3 of circuit_lang3.py's "
             "cascade.",
             "C: no clump, CL3's own marked runs. CA: lookup cells (attention from circuit parts). CT: a transformer. "
             "CM: a plain network, no attention.",
             "Each arm trains about a million numbers; 6,000 updates of 64 readers x 256 characters; CL3's text, tests "
             "and seeds.",
             "'told': questions about things the session told, per cent of replies right, every character the arm's "
             "first choice. 'from rest': every reader starts the test at rest; 'carried on': from the state practice "
             "stopped in. 'state threads': the mean of cups, count and light.", ""]
    rows = pilot_rows()
    if rows:
        lines.append(f"The pilot (seed {PILOT_SEED}, not marked): practice bits a character over updates {PILOT_STOP - 99}-"
                     f"{PILOT_STOP}, by the clump's own rate; '*' is the rate the marked runs use")
        for name in ARMS:
            mine = [r for r in rows if r[0] == name]
            if mine:
                pick = best(rows, name)[1]
                lines.append(f"  {name:3s} " + "   ".join(f"{lr:g}: {bits:.4f}{'*' if lr == pick else ' '}"
                                                           for _, lr, bits, *_ in mine))
        lines.append("")
    lines.append("arm seed  cells  numbers  of them the clump's | clump lr   bits | from rest: told not-told state-threads "
                 "long-told | carried on: told long-told | s/update")
    for name in names:
        for s in SEEDS:
            r = got.get((name, s))
            if r is None:
                continue
            f, lg, fo, lo = r["fresh"], r["long"], r["fresh_on"], r["long_on"]
            lines.append(f"{name:3s} {s:4d} {r['size']:6d} {r['numbers']:8,d} {r.get('own', 0):20,d} | "
                         f"{(('%g' % r['lr']) if name != 'C' else '-'):>8s} {f['bits']:6.4f} | {f['told']:15.2f} "
                         f"{f['untold']:8.2f} {c3.state_threads(f):13.2f} {lg['told']:10.2f} | {fo['told']:16.2f} "
                         f"{lo['told']:9.2f} | {r['seconds'] / max(r['updates'], 1):8.3f}")
    for title, key in (("by thread", "thread"), ("by the number of turns since it was last told or changed", "gap"),
                       ("by the number of changes since the thing was first told", "changes")):
        for test, tl in (("fresh", "fresh sessions"), ("long", "long sessions")):
            part = [(n, s, got[(n, s)][test][key]) for n in names for s in SEEDS if (n, s) in got]
            if not part:
                continue
            cols = list(part[0][2])
            lines += ["", f"Questions about things told, {tl}, from rest, {title}",
                      "arm seed " + " ".join(f"{c:>7s}" for c in cols)]
            lines += [f"{n:3s} {s:4d} " + " ".join("      -" if d[c] is None else f"{d[c]:7.2f}" for c in cols)
                      for n, s, d in part]
    marks_at = (100, 300, 600, 1000, 2000, 3000, 4000, 5000, 6000)
    lines += ["", "Practice bits a character at each hundred of updates named (seed 1)",
              "arm " + " ".join(f"{u:>6d}" for u in marks_at)]
    for name in names:
        if (name, 1) in got:
            by = {row["update"]: row["bits"] for row in got[(name, 1)]["log"]}
            lines.append(f"{name:3s} " + " ".join(f"{by[u]:6.3f}" if u in by else "     -" for u in marks_at))
    ends = [(s, got[("CA", s)]["look_end"]) for s in SEEDS if ("CA", s) in got and got[("CA", s)].get("look_end")]
    if ends:
        lines += ["", "CA after practice: how each head uses its links (the mean share of its strongest link; the mean "
                  "share of its link to the middle of the rails; its sharpness)"]
        lines += [f"  s{s}: strongest {e['strongest']}  middle {e['middle']}  sharpness {e['sharpness']}  ({e['slots']} slots)"
                  for s, e in ends]
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    val = lambda n, f, test="fresh": [f(got[(n, s)][test]) for s in SEEDS] if have(n) else None  # noqa: E731
    cmp_ = lambda u, v, ok: None if u is None or v is None else all(ok(a, b) for a, b in zip(u, v))  # noqa: E731
    told = lambda r: r["told"]  # noqa: E731
    bits = lambda r: r["bits"]  # noqa: E731
    fact = lambda r: r["thread"]["fact"]  # noqa: E731
    t = {n: val(n, told) for n in names}
    lines += ["", "MARKS (each on every one of seeds 1-3; fresh sessions from rest, questions about things told, unless said)"]
    for n in ARMS:
        on = val(n, told, "fresh_on")
        lines.append(f"  V0 {n}  from rest {t[n]} and carried on {on} agree within {M_V0:g} points: "
                     f"{word(cmp_(t[n], on, lambda a, b: abs(a - b) <= M_V0))}")
    up = lambda a, b: a - b >= M_GAIN  # noqa: E731
    lines += [f"  A1  lookup cells help the cascade: CA {t['CA']} is {M_GAIN:g} points or more above C {t['C']}: "
              f"{word(cmp_(t['CA'], t['C'], up))}",
              f"  T1  a transformer clump helps the cascade: CT {t['CT']} is {M_GAIN:g} points or more above C {t['C']}: "
              f"{word(cmp_(t['CT'], t['C'], up))}",
              f"  D1  more arithmetic a beat alone helps the cascade: CM {t['CM']} is {M_GAIN:g} points or more above C "
              f"{t['C']}: {word(cmp_(t['CM'], t['C'], up))}",
              f"  A2  it is the looking up, not the arithmetic: CA {t['CA']} is {M_GAIN:g} points or more above CM {t['CM']}: "
              f"{word(cmp_(t['CA'], t['CM'], up))}",
              f"  T2  the same for the transformer: CT {t['CT']} is {M_GAIN:g} points or more above CM {t['CM']}: "
              f"{word(cmp_(t['CT'], t['CM'], up))}",
              f"  A3  built from circuit parts, the lookup keeps up with the transformer: CA {t['CA']} is within "
              f"{M_NEAR:g} points of CT {t['CT']} or above: {word(cmp_(t['CA'], t['CT'], lambda a, b: a >= b - M_NEAR))}"]
    fa, fc = val("CA", fact), val("C", fact)
    lines.append(f"  F1  on the facts thread, which is all looking up, CA {fa} is {M_GAIN:g} points or more above C {fc}: "
                 f"{word(cmp_(fa, fc, up))}")
    bc = val("C", bits)
    for n in ARMS:
        bn = val(n, bits)
        lines.append(f"  B1 {n}  the wording does not pay for it: bits a character {bn} within {M_BITS:g} of C's {bc} or "
                     f"below: {word(cmp_(bn, bc, lambda a, b: a <= b + M_BITS))}")
    done = [n for n in names if have(n)]
    if done:
        lines.append("  Means over seeds, told from rest: " + ", ".join(f"{n} {np.mean(t[n]):.2f}" for n in done))
    samp = [(n, got[(n, 1)]["sample"]) for n in names if (n, 1) in got]
    if samp:
        lines += ["", "A session typed to seed 1, from rest (the line typed; the right reply; each arm's reply)"]
        for i, (q, want) in enumerate(zip(cl.SAMPLE, cl.SAMPLE_WANT)):
            lines.append(f"  {q}")
            lines.append(f"      right: {want}")
            lines += [f"      {n:5s}: {out[i]}" + ("" if out[i] == want else "    <- wrong") for n, out in samp]
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def _slow(net, x, st):
    """The same network worked the plain way: one small step at a time, every cell's step written out, no scan. The
    clump is asked once a beat, with the voltages as they stand when the beat starts. For the selftest only."""
    Bn, T = x.shape
    V_, dt = net.V, torch.float32
    v = {k: t.clone() for k, t in st.items()}
    cur_k = ly.K_MAX * torch.sigmoid(net.in_gain).to(dt)
    g_in = torch.sigmoid(net.in_leak.to(dt))
    e_in = torch.exp(-(g_in / (0.002 + (0.5 - 0.002) * torch.sigmoid(net.in_c.to(dt)))) * DT)

    def gates(i, mid):
        bk, d = net.banks[i], mid.shape[-1]
        a, b = bk.a.to(dt), bk.b.to(dt)
        return torch.sigmoid(mid * a[:d] + b[:d]), torch.sigmoid(mid * a[d:] + b[d:])

    def free(lay, ps, ns, v0):
        Wm, g_bias, g_leak, C = lay.physical(dt)
        G = torch.cat(ps + ns, -1) @ Wm.T
        up, dn = G[:, :lay.width] + g_bias, G[:, lay.width:] + g_leak
        a = torch.exp(-(up + dn) * (DT / C))
        return a * v0 + (1.0 - a) * up / (up + dn)

    out = []
    ca, cb = net.c_a.to(dt), net.c_b.to(dt)
    for i in range(T):
        o = net.clump(x[:, i:i + 1], v["v1"][:, None], v["v2"][:, None])[:, 0]
        pc, nc = torch.sigmoid(o * ca[:N_C] + cb[:N_C]), torch.sigmoid(o * ca[N_C:] + cb[N_C:])
        for _ in range(S):
            new_in = e_in * v["v_in"] + (1.0 - e_in) * (F.one_hot(x[:, i], V_).to(dt) * cur_k / g_in)
            p0, n0 = gates(0, 0.5 * (v["v_in"] + new_in))
            new1 = free(net.L1, [p0], [n0], v["v1"])
            p1, n1 = gates(1, 0.5 * (v["v1"] + new1))
            new2 = free(net.L2, [p0, p1], [n0, n1], v["v2"])
            p2, n2 = gates(2, 0.5 * (v["v2"] + new2))
            new3 = free(net.L3, [p0, p1, p2, pc], [n0, n1, n2, nc], v["v3"])
            p3, n3 = gates(3, 0.5 * (v["v3"] + new3))
            new4 = free(net.L4, [p0, p1, p2, pc, p3], [n0, n1, n2, nc, n3], v["v4"])
            p4, n4 = gates(4, 0.5 * (v["v4"] + new4))
            newo = free(net.Lout, [p0, p1, p2, pc, p3, p4], [n0, n1, n2, nc, n3, n4], v["vo"])
            v = dict(v_in=new_in, v1=new1, v2=new2, v3=new3, v4=new4, vo=newo)
        out.append(net.beta.to(dt) * v["vo"])
    return torch.stack(out, 1), v


def check(dev):
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    global circuit_rate
    have_rate = (CL3_OUT / "rates.json").exists()
    real_rate = circuit_rate() if have_rate else None
    keep_rate, circuit_rate = circuit_rate, (lambda: 0.125)   # the selftest's own arithmetic does not read CL3's file
    X, Y, _ = c3.practice_text(5, 2)
    cal = torch.from_numpy(X[:cl.CAL_B, :c3.CAL_T3].astype(np.int64))
    x = torch.from_numpy(X[:3, :40].astype(np.int64))
    SMALL = 150_000
    arms = {n: Arm(n, 2, "cpu", target=SMALL, cal=cal) for n in ARMS}
    for a in arms.values():                                  # move the clump's gates and links off their start
        with torch.no_grad():
            for p in a.net.own():
                p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(1)))
    worst, same_state = 0.0, True
    for n, a in arms.items():
        with torch.no_grad():
            lg, st = a.run(x, a.start(3))
            lg2, st2 = _slow(a.net, x, a.start(3))
        worst = max(worst, float((lg - lg2).abs().max()))
        same_state &= all(float((st[k] - st2[k]).abs().max()) < 1e-4 for k in st)
    tell("1. each arm's logits and end state are those of the same network worked one small step at a time, the "
         "clump asked once a beat with the voltages at the beat's start", worst < 2e-4 and same_state,
         f"largest difference in a logit {worst:.1e}")
    late, keys, moved, split = 0.0, True, True, 0.0
    for n, a in arms.items():
        x2 = x.clone()
        x2[:, 25:] = (x2[:, 25:] + 7) % (V - 1)
        with torch.no_grad():
            la, sa = a.run(x, a.start(3))
            lb, _ = a.run(x2, a.start(3))
            l1, s1 = a.run(x[:, :17], a.start(3))
            l2, s2 = a.run(x[:, 17:], s1)
        late = max(late, float((la[:, :25] - lb[:, :25]).abs().max()))
        moved &= bool((lb[:, 25:] - la[:, 25:]).abs().max() > 1e-3)
        split = max(split, float((torch.cat([l1, l2], 1) - la).abs().max()))
        keys &= set(sa) == set(a.net.start(3)) == {"v_in", "v1", "v2", "v3", "v4", "vo"}
    tell("2. nothing later in the text reaches an earlier reply: changing the text from character 26 on leaves the "
         "first 25 logits as they were and moves later ones", late < 1e-6 and moved, f"largest change before {late:.1e}")
    tell("3. a clump keeps nothing: the state carried on is the cascade's six sets of cell voltages and nothing else, "
         "and the text read in two parts with only that state handed on gives what it gives read whole",
         keys and split < 2e-4, f"largest difference in a logit {split:.1e}")
    by_hand = lambda net: (sum(p.numel() for p in net.parameters())        # noqa: E731
                           - sum(2 * int((1 - lay.mask).sum().item()) for lay in net.layers()) - 2 * V)
    plain_net = c3.Cascade(V, 40, 1, "cpu")
    full = {}
    for n in ARMS:
        w = width_for(n)
        net = ClumpCascade(V, w, 1, "cpu", n[1])
        full[n] = (w, net.trained(), sum(p.numel() for p in net.own()), 2 * (w // SLOT), by_hand(net))
    tell("4. each arm trains a million numbers to within half of one per cent, and the count is every number the "
         "network holds less the links the masks leave out and the lanes' unused falling gates (true of CL3's cascade "
         "too)", plain_net.trained() == by_hand(plain_net)
         and all(abs(v[1] - c3.TARGET) <= 0.005 * c3.TARGET and v[1] == v[4] for v in full.values()),
         "; ".join(f"{n}: {v[0]} cells a layer, {v[1]:,} numbers, {v[2]:,} the clump's own, {v[3]} slots"
                   for n, v in full.items()))
    lk = arms["CA"].net.clump
    with torch.no_grad():
        v1, v2 = torch.rand(2, 5, arms["CA"].size), torch.rand(2, 5, arms["CA"].size)
        xs = torch.randint(0, V - 1, (2, 5))
        probe = {}
        o = lk(xs, v1, v2, probe).unflatten(-1, (HEADS, SLOT))
        vals = slots(v1, v2)
        lo = torch.minimum(vals.min(2).values, torch.tensor(0.5))[:, :, None]
        hi = torch.maximum(vals.max(2).values, torch.tensor(0.5))[:, :, None]
        inside = bool(((o >= lo - 1e-6) & (o <= hi + 1e-6)).all())
        sums = float((probe["share"].sum(-1) - 1.0).abs().max())
        keep = [p.clone() for p in lk.parameters()]
        G = vals.shape[2]
        lk.key.zero_(), lk.q_x.zero_(), lk.q_v.zero_()
        code = F.one_hot(torch.arange(G) % D_KEY, D_KEY).float()         # slot g is made to show the key e_(g mod D_KEY)
        lk.key_b.copy_(4.0 * code)
        want = (torch.arange(HEADS) + 1) % G                             # and head h to ask for slot want[h]
        lk.q_b.copy_((4.0 * code[want]).flatten())
        lk.temp.fill_(4.0), lk.null.fill_(-20.0)
        picked = lk(xs, v1, v2).unflatten(-1, (HEADS, SLOT))
        alike = code[want] @ code.T                                      # (heads, slots): slots showing the wanted key
        err = float((picked - torch.einsum("hg,btgs->bths", alike / alike.sum(1, keepdim=True), vals)).abs().max())
        for p, k in zip(lk.parameters(), keep):
            p.copy_(k)
    tell("5. CA: a head's output lies between the voltages it is tied to, its links' shares sum to one, and a head whose "
         "query matches one slot's key reads out that slot's cells (slots showing the same key are averaged)",
         inside and sums < 1e-5 and err < 1e-4, f"shares off one by {sums:.1e}; read-out off by {err:.1e}; {G} slots")
    grads = True
    for n, a in arms.items():
        a.net.zero_grad()
        lg, _ = a.run(x, a.start(3), train=True)
        F.cross_entropy(lg.reshape(-1, V), torch.from_numpy(Y[:3, :40].astype(np.int64)).reshape(-1)).backward()
        got = {k: float(p.grad.abs().max()) if p.grad is not None else 0.0 for k, p in a.net.named_parameters()
               if k.startswith(("clump.", "c_"))}
        grads &= all(g > 0.0 and math.isfinite(g) for g in got.values())
        gr = a.groups(0.005)
        grads &= abs(gr[0]["lr"] - circuit_rate()) < 1e-12 and abs(0.005 * gr[0]["scale"] - circuit_rate()) < 1e-12 \
            and gr[1]["lr"] == 0.005 and {id(p) for p in gr[1]["params"]} == {id(p) for p in a.net.own()} \
            and len(gr[0]["params"]) + len(gr[1]["params"]) == len(a.live)
    tell("6. practice reaches every number of a clump and of its gates, and the two rates go to the right numbers: the "
         "circuit's to the circuit's, the clump's to the clump's own", grads)
    with torch.no_grad():
        probe = {}
        net = Arm("CA", 2, "cpu", target=SMALL, cal=cal).net
        net(cal, net.start(cal.shape[0]), probe)
        spread = (probe["match"] * net.clump.temp.exp()[:, None]).std(dim=(0, 1, 3))
    tell("7. CA's start-up leaves each head's matches spread by one on the calibration text",
         bool(((spread - 1.0).abs() < 1e-3).all()), f"spreads {[round(v, 4) for v in spread.tolist()]}; sharpness "
         f"{[round(v, 1) for v in net.clump.temp.detach().exp().tolist()]}")
    plain = c3.Arm("C", 2, "cpu", target=40_000)
    same = Arm("C", 2, "cpu", target=40_000)
    with torch.no_grad():
        eq = torch.equal(plain.run(x, plain.start(3))[0], same.run(x, same.start(3))[0])
    tell("8. any other arm asked of this script is circuit_lang3's own, number for number", eq)
    if have_rate or dev == "cuda":
        tell("9. CL3's pilot chose 0.125 for the cascade, the rate the pass marks name for the circuit's numbers",
             real_rate == 0.125, f"rates.json says {real_rate}")
    else:
        print("       9. CL3's results are not in this folder, so the cascade's rate is not checked here", flush=True)
    if dev == "cuda":
        Xg = torch.from_numpy(X[:, :c3.L].astype(np.int64)).to(dev)
        Yg = torch.from_numpy(Y[:, :c3.L].astype(np.int64)).to(dev)
        card = dict(total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2), peak_gb={}, s_update={})
        for n in ARMS:
            torch.cuda.reset_peak_memory_stats()
            a = Arm(n, 1, dev, cal=Xg[:cl.CAL_B])
            opt = torch.optim.Adam(a.groups(0.005))
            st, t0 = a.start(c3.B), None
            for u in range(4):
                if u == 1:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                lg, st = a.run(Xg, st, train=True)
                loss = F.cross_entropy(lg.reshape(-1, V), Yg.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            card["peak_gb"][n] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            card["s_update"][n] = round((time.perf_counter() - t0) / 3, 3)
            print(f"       {n} on the card: {card['s_update'][n]:.3f} s an update, {card['peak_gb'][n]:.2f} GB at most, "
                  f"loss {float(loss):.3f}", flush=True)
            del a, opt, lg, loss, st
            torch.cuda.empty_cache()
        if ok_all:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "card.json").write_text(json.dumps(card))
            circuit_rate = keep_rate
            print(f"       the card holds {card['total_gb']} GB: {fit(99)} runs at a time at most", flush=True)
    circuit_rate = keep_rate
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
    ap.add_argument("--arms", default=",".join(ARMS), help="the arms to pilot or run now, for example CA,CT")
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
        assert set(arms) <= set(pick), "the pilot has not chosen a rate for every arm asked for"
        launch([(arm, s, pick[arm], "", None) for s in SEEDS for arm in arms
                if not (OUT / f"{arm}_s{s}.json").exists()], a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
