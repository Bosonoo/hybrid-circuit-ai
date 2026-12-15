"""CL2: why the looped circuit learns wording slowly, and a loop that remembers by holding (15 December 2026)
Marks and predictions, written before any run: pass_marks_cl2_quiet_loop.txt.

CL1's looped circuits start as the cups game's K3 starts, and in CL1's pilot they learned the wording of text slowly
(about 0.9 to 1.0 bits a character at update 600, where the GRU and the loop-less cascade had 0.24). Two things in
the build could do that, and each has a remedy that keeps the cell:

  the start      K3's gates are read with a gain so high that at the start they are nearly all fully on or off
                 (their settings spread by 8, selftest 2), and a disturbance of the loop lives on. That was needed
                 for the cups, where only the loop could hold a state. The soft start ('q') turns each layer's gate
                 gain down until its gates' settings spread by about one; a disturbance then dies away.
  the read-out   K3's output cells read the loop through tied links. A tied link always votes: on when its source
                 is high, the other way when it is low. It cannot stay silent. The cascade's output cells use free
                 links (four conductances a link), where a source that is low can simply say nothing. 'f' gives the
                 looped circuit's output cells free links; the loop itself keeps its tied links.

The pilot (seed 7, 600 updates, not marked) tries the four combinations without switches: TL (CL1's own pilot runs),
TLf, TLq, TLqf. The best becomes the marked arm NX, and the same build with a hold switch on every looped cell
becomes HX. HX's switches start mostly shut, each cell with a holding time of its own, spread evenly on a log scale
from 1 beat to T_MAX beats; with CS4's hold switch a cell can remember by keeping its charge, so the loop does not
have to live on the edge.

Everything else is CL1's: the text, the size, the practice, the tests, the scorer (circuit_lang.py, unchanged and
imported). The comparison arms are CL1's own runs of TL, TH, GRU and L2 on the same seeds.

usage (from lane_bench/):
  python -I -B -u circuit_lang2.py check
  python -I -B -u circuit_lang2.py pilot [--jobs 2]      the family, then the winner's switch version
  python -I -B -u circuit_lang2.py all [--jobs 2]        the six marked runs, then the digest
  python -I -B -u circuit_lang2.py run --arm THqf --seed 1 --lr 0.05
  python -I -B -u circuit_lang2.py digest
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import talk_world as tw  # noqa: E402

OUT = HERE / "results" / "circuit_lang2"
CL1_OUT = HERE / "results" / "circuit_lang"
MARKS = "pass_marks_cl2_quiet_loop.txt"
FAMILY = ("TL", "TLf", "TLq", "TLqf")                        # the pilot's four builds without switches
NEW = ("TLf", "TLq", "TLqf", "THf", "THq", "THqf", "THc")    # THc: CL1's build with this file's holding times
SEEDS = cl.SEEDS
SPREAD = 1.0                                                 # the spread of a layer's gate settings at the start
T_MAX = 1024                                                 # the longest holding time at the start, in beats:
#                                                              about a practice session of the longest kind
BISECT, SETTLE = 12, 3
PILOT_SEED, PILOT_STOP = cl.PILOT_SEED, cl.PILOT_STOP
FAMILY_RATES, SWITCH_RATES, TOP_RATE = (0.05, 0.125), (0.05, 0.125, 0.3), 0.3
P = torch.nn.Parameter
V, LN2 = cl.V, cl.LN2


class LoopLM2(cl.LoopLM):
    """circuit_lang.LoopLM with a choice for the output cells' links: tied, as there, or free (layered.py's four
    conductances a link: to the high rail and to the low rail, on the source's rising gate and on its falling gate).
    The loop keeps its tied links. With free_out=False it is circuit_lang.LoopLM number for number (selftest 1)."""

    def __init__(self, V_in, K, n_in, n, seed, hold=False, a_gain=None, free_out=False):
        super().__init__(V_in, K, n_in, n, seed, hold, a_gain)
        self.free_out = free_out
        if free_out:
            del self.o_logit_g, self.o_pair
            g = torch.Generator().manual_seed(seed * 9973 + 12)
            w0 = cl._logit(min(max(1.0 / (0.3 * 2 * n), 1e-5), 0.5))     # layered.py's fan-in rule, as CS1 uses it
            self.o_up = P(w0 + 0.5 * torch.randn(K, 2 * n, generator=g))
            self.o_dn = P(w0 + 0.5 * torch.randn(K, 2 * n, generator=g))

    def forward(self, x, st, probe=None):
        """circuit_lang.LoopLM.forward, stage for stage, with the output cells' links as chosen."""
        Bn, T = x.shape
        S, N, n_in, n, K = cl.S_SUB, T * cl.S_SUB, self.n_in, self.n, self.K
        DT, mid, FAST = cl.DT_SUB, cl._mid, cl.FAST
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.c_in)
        g_in = torch.sigmoid(self.w_leak_in)
        a_in = torch.exp(-g_in * (DT / C_in))
        b_in = (1.0 - a_in) / g_in.clamp_min(1e-12) * (cl.K_MAX * torch.sigmoid(self.in_gain))
        cur = F.one_hot(x, self.V_in).to(b_in.dtype).repeat_interleave(S, 1)
        v_in = cl.ly.parallel_scan(a_in.expand(Bn, N, self.V_in).contiguous(), cur * b_in, st["v_in"])
        r0 = torch.sigmoid(self.g0_a * mid(v_in) + self.g0_b)
        G = r0 @ torch.cat([torch.sigmoid(self.a_up), torch.sigmoid(self.a_dn)], 0).T
        up = G[..., :n_in] + torch.sigmoid(self.a_bias)
        tot = (up + G[..., n_in:] + torch.sigmoid(self.a_leak)).clamp_min(1e-12)
        log_a = -tot * (DT / cl._cap(self.a_c))
        va = cl.ly.parallel_scan(torch.exp(log_a), -torch.expm1(log_a) * up / tot, st["va"])
        ra = self._gate(mid(va), self.a_kgain, self.a_sharp, self.a_centre)
        W2, rest, bl = self._tied(self.c_logit_g, self.c_pair, self.c_bias, self.c_leak)
        base = rest[:, :n_in].sum(1) + bl
        reg_rest = rest[:, n_in:].sum(1)
        GA = (ra @ W2[:, :n_in].T + base).view(Bn, T, S, 2 * n)
        W2r = W2[:, n_in:].T.contiguous()
        kC = DT / cl._cap(self.c_c)
        if self.hold:
            gh, th = torch.sigmoid(self.h_logit_g) / (n_in + n), torch.tanh(self.h_pair)
            Wh, hrest, hr = 2.0 * gh * th, gh * (1.0 - th), 0.25 * torch.exp(self.h_rest)
            UA = (ra @ Wh[:, :n_in].T + hrest[:, :n_in].sum(1) + hr[0]).view(Bn, T, S, n)
            Whr, h_reg_rest = Wh[:, n_in:].T.contiguous(), hrest[:, n_in:].sum(1)
            tot_h = 2.0 * gh.sum(1) + hr[0] + hr[1]
        vc, mids, ends, ms, us = st["vc"], [], [], [], []
        GA = GA.unbind(1)
        if self.hold:
            UA = UA.unbind(1)
        gk = self.c_kgain * self.c_sharp.clamp(-2.0, 2.0).exp()
        gc = self.c_centre
        beat, beat_hold = (FAST["beat"], FAST["hold"]) if FAST["on"] else (cl._beat, cl._beat_hold)
        for t in range(T):
            if not self.hold and not self.cut:
                vc, md = beat(vc, GA[t], W2r, reg_rest, kC, gk, gc)
            elif self.hold and not self.cut and self.force is None:
                vc, md, m, u = beat_hold(vc, GA[t], UA[t], W2r, reg_rest, kC, gk, gc, Whr, h_reg_rest,
                                         1.0 / tot_h, self.h_gain, self.h_centre)
            else:
                G, m, u = GA[t], None, None
                if not self.cut:
                    rr = torch.sigmoid(gk * (vc - gc))
                    G = G + (rr @ W2r + reg_rest)[:, None, :]
                if self.hold:
                    if not self.cut:
                        u = (UA[t] + (rr @ Whr + h_reg_rest)[:, None, :]) / tot_h
                    else:
                        u = UA[t] / (tot_h - 2.0 * gh[:, n_in:].sum(1))
                    m = torch.sigmoid(self.h_gain * (u - self.h_centre)) if self.force is None else \
                        torch.full_like(u, float(self.force))
                vc, md = cl._beat_plain(vc, G, kC, m)
            mids.append(md)
            if probe is not None:
                ends.append(vc)
                if self.hold:
                    ms.append(m.mean(1))
                    us.append(u.mean(1))
        rc = self._gate(torch.stack(mids, 1).view(Bn, N, n), self.c_kgain, self.c_sharp, self.c_centre)
        if self.free_out:                                    # the falling gate is one minus the rising gate
            Wu, Wd = torch.sigmoid(self.o_up), torch.sigmoid(self.o_dn)
            W = torch.cat([Wu[:, :n] - Wu[:, n:], Wd[:, :n] - Wd[:, n:]], 0)
            G = rc @ W.T + torch.cat([Wu[:, n:].sum(1) + torch.sigmoid(self.o_bias),
                                      Wd[:, n:].sum(1) + torch.sigmoid(self.o_leak)])
        else:
            W2o, resto, blo = self._tied(self.o_logit_g, self.o_pair, self.o_bias, self.o_leak)
            G = rc @ W2o.T + (resto.sum(1) + blo)
        up = G[..., :K]
        tot = (up + G[..., K:]).clamp_min(1e-12)
        log_a = -tot * (DT / cl._cap(self.o_c))
        vo = cl.ly.parallel_scan(torch.exp(log_a), -torch.expm1(log_a) * up / tot, st["vo"])
        if probe is not None:
            probe.update(va=va[:, S::S], vc=torch.stack(ends, 1))
            if self.hold:
                probe.update(m=torch.stack(ms, 1), u=torch.stack(us, 1))
        new = dict(v_in=v_in[:, -1].detach(), va=va[:, -1].detach(), vc=vc.detach(), vo=vo[:, -1].detach())
        return self.beta * vo[:, S::S], new


def kind(arm):
    """(switches, soft start, free output links, this file's holding times) for an arm's name."""
    return arm.startswith("TH"), "q" in arm[2:], "f" in arm[2:], arm.startswith("TH") and arm != "TH"


def loop_size(hold, free_out, target=None):
    target = target or cl.TARGET
    count = lambda n: LoopLM2(V, V, cl.N_IN, n, 1, hold, free_out=free_out).trained()  # noqa: E731
    lo, hi = 64, 2048
    while hi - lo > 1:
        md = (lo + hi) // 2
        lo, hi = (md, hi) if count(md) < target else (lo, md)
    return min((lo, hi), key=lambda n: abs(count(n) - target))


def _settle(net, x, passes=SETTLE):
    """With the looped cells' gain as it is and every switch open: start from centres at half the rail, centre every
    gate on its cell's own mean voltage at the ends of beats, `passes` times, and return the spread of the looped
    cells' gate settings on one more pass, with that pass's control voltages. With the switches open a cell follows
    its target within a beat, so these means do not depend on how long the text is."""
    Bn = x.shape[0]
    net.c_centre.fill_(0.5)
    keep, net.force = net.force, 1.0 if net.hold else None
    for _ in range(passes):
        pr = {}
        net(x, net.start(Bn), probe=pr)
        net.c_centre.copy_(pr["vc"][:, cl.CAL_FROM:].mean((0, 1)))
    pr = {}
    net(x, net.start(Bn), probe=pr)
    net.force = keep
    return (net.c_kgain * (pr["vc"][:, cl.CAL_FROM:] - net.c_centre)).std().item(), pr


def hold_settings(net, seed):
    """The mean setting each switch starts at, so that cell i, left to itself, keeps 1/e of its charge for tau_i
    beats: tau spread evenly on a log scale from 1 to T_MAX. A cell with every switch open moves by
    exp(-kappa) a beat, kappa = its total conductance times the beat's length over its capacitance; with the
    switch's gate at m it moves by exp(-m kappa); so m = 1 / (tau kappa)."""
    g = torch.Generator().manual_seed(seed * 131 + 7)
    with torch.no_grad():
        n, m_src = net.c_logit_g.shape
        tot = 2.0 * (torch.sigmoid(net.c_logit_g) / m_src).sum(1) + torch.sigmoid(net.c_bias) + torch.sigmoid(net.c_leak)
        kappa = tot * (cl.S_SUB * cl.DT_SUB) / cl._cap(net.c_c)
        tau = torch.exp(torch.rand(n, generator=g) * math.log(T_MAX)).to(kappa.device)
        m = (1.0 / (tau * kappa)).clamp(1e-5, 0.98)
        return torch.log(m / (1.0 - m)), tau


def soft_start(net, x, seed=1):
    """Starting values only, from text and no answers. The input cells' gate gain is SPREAD over the spread of their
    voltages (they do not depend on their own gates). The looped cells' voltages do depend on their own gates, so
    their gain is found by halving: the gain at which, with every gate centred on its cell's mean voltage, the gate
    settings spread by SPREAD. It lies below CL1's gain. All of that is done with the switches open. The switches are
    set last: their gain one over the spread of the control voltages (as in CS4), and each cell's centre so that
    its mean setting gives it its own holding time (hold_settings)."""
    Bn = x.shape[0]
    with torch.no_grad():
        keep, net.force = net.force, 1.0 if net.hold else None
        pr = {}
        net(x, net.start(Bn), probe=pr)
        net.force = keep
        va = pr["va"][:, cl.CAL_FROM:]
        net.a_centre.copy_(va.mean((0, 1)))
        net.a_kgain.fill_(SPREAD / max((va - net.a_centre).pow(2).mean().sqrt().item(), 1e-6))
        lo, hi = math.log(float(net.c_kgain)) - math.log(1000.0), math.log(float(net.c_kgain))
        for _ in range(BISECT):
            mid = 0.5 * (lo + hi)
            net.c_kgain.fill_(math.exp(mid))
            lo, hi = (mid, hi) if _settle(net, x)[0] < SPREAD else (lo, mid)
        net.c_kgain.fill_(math.exp(0.5 * (lo + hi)))
        _, pr = _settle(net, x)
        if net.hold:
            arg, net.tau = hold_settings(net, seed)
            u = pr["u"][:, cl.CAL_FROM:]
            mean = u.mean((0, 1))
            gain = 1.0 / max((u - mean).pow(2).mean().sqrt().item(), 1e-6)
            net.h_gain.fill_(gain)
            net.h_centre.copy_(mean - arg / gain)
    return net


def look(net, x):
    """What a start looks like on text: the spread of the gates' settings, the switches' mean gate, how far a looped
    cell moves toward its target in a beat, and how much of a small disturbance of the looped cells is left after
    one beat and after eight (same text, everything else the same; a ratio of sizes, averaged over readers)."""
    Bn, T = x.shape
    with torch.no_grad():
        pr = {}
        _, st = net(x[:, :T - 8], net.start(Bn), probe=pr)
        vc = pr["vc"][:, cl.CAL_FROM:]
        gk = net.c_kgain * net.c_sharp.clamp(-2.0, 2.0).exp()
        arg_c = gk * (vc - net.c_centre)
        arg_a = net.a_kgain * net.a_sharp.clamp(-2.0, 2.0).exp() * (pr["va"][:, cl.CAL_FROM:] - net.a_centre)
        out = dict(gate_spread_looped=round(arg_c.std().item(), 2), gate_spread_input=round(arg_a.std().item(), 2),
                   gain_looped=round(float(net.c_kgain), 1), gain_input=round(float(net.a_kgain), 1))
        if net.hold:
            m = pr["m"][:, cl.CAL_FROM:]
            n, m_src = net.c_logit_g.shape
            tot = 2.0 * (torch.sigmoid(net.c_logit_g) / m_src).sum(1) + torch.sigmoid(net.c_bias) + torch.sigmoid(net.c_leak)
            kappa = tot * (cl.S_SUB * cl.DT_SUB) / cl._cap(net.c_c)
            hold = 1.0 / (m.mean((0, 1)) * kappa).clamp_min(1e-9)          # beats to keep 1/e, by cell
            q = torch.quantile(hold, torch.tensor([0.1, 0.5, 0.9]).to(hold.device))
            out.update(switch_open=round(m.mean().item(), 4), switch_gain=round(float(net.h_gain), 1),
                       hold_beats_10_50_90=[round(v, 1) for v in q.tolist()])
        g = torch.Generator().manual_seed(3)
        d = torch.randn(st["vc"].shape, generator=g).to(st["vc"].device)
        d = 1e-3 * (vc - net.c_centre).std() * d / d.norm(dim=1, keepdim=True) * math.sqrt(d.shape[1])
        st2 = dict(st, vc=st["vc"] + d)
        _, a1 = net(x[:, T - 8:T - 7], st)
        _, b1 = net(x[:, T - 8:T - 7], st2)
        _, a8 = net(x[:, T - 8:], st)
        _, b8 = net(x[:, T - 8:], st2)
        size = lambda p, q: (p["vc"] - q["vc"]).norm(dim=1)  # noqa: E731
        out.update(left_after_1=round((size(a1, b1) / d.norm(dim=1)).mean().item(), 3),
                   left_after_8=round((size(a8, b8) / d.norm(dim=1)).mean().item(), 3))
    return out


def hold_start(net, x, seed):
    """CL1's starting pass for the gates, then this file's holding times for the switches (for THc)."""
    cl.calibrate(net, x)
    with torch.no_grad():
        pr, net.force = {}, 1.0
        net(x, net.start(x.shape[0]), probe=pr)
        net.force = None
        arg, net.tau = hold_settings(net, seed)
        net.h_centre.copy_(pr["u"][:, cl.CAL_FROM:].mean((0, 1)) - arg / float(net.h_gain))
    return net


class Arm(cl.Arm):
    """circuit_lang.Arm with this file's arms. A new arm has CL1's looped layer and input cells of the same seed
    (the same numbers at the start), and its own start, output links or holding times as its name says."""

    def __init__(self, arm, seed, dev, target=None, cal=None):
        target = target or cl.TARGET
        if arm not in NEW:
            super().__init__(arm, seed, dev, target, cal)
            return
        hold, soft, free, _ = kind(arm)
        self.name, self.dev, self.arm = arm, dev, "TH" if hold else "TL"   # cl.Arm runs it as its TH or TL
        self.net = LoopLM2(V, V, cl.N_IN, loop_size(hold, free, target), seed, hold=hold, a_gain=cl.A_GAIN,
                           free_out=free).to(dev)
        if cal is not None:
            if soft:
                soft_start(self.net, cal.to(dev), seed)
            elif hold:
                hold_start(self.net, cal.to(dev), seed)
            else:
                cl.calibrate(self.net, cal.to(dev))
        self.size, self.numbers = self.net.n, self.net.trained()
        self.pick = np.random.default_rng(seed + 555)


cl.Arm = Arm                                                 # circuit_lang.practice builds its arm by this name


def net_path(arm, seed):
    return cl.NETS / f"{arm}_s{seed}.pt"


def practice(arm_name, seed, dev, lr0, updates, stop=None, look=500):
    """circuit_lang.practice, line for line, which also hands back the state practice ended in (pass marks, NOTE 1:
    CL1's test starts every arm from rest, and an arm that practised without ever being put to rest need not work
    from rest)."""
    total, updates = updates, min(stop or updates, updates)
    B, L = cl.B, cl.L
    X = tw.readers(seed, B, updates * L + 1)
    arm = cl.Arm(arm_name, seed, dev, cal=torch.from_numpy(X[:cl.CAL_B, :cl.CAL_T].astype(np.int64)))
    opt = torch.optim.Adam([p for p in arm.net.parameters() if p.requires_grad], lr=lr0)
    ids_t, spans_t = cl.test_text(tw.PRACTICE_TURNS)
    print(f"circuit_lang {arm_name} s{seed}: {arm.numbers:,} trained numbers, size {arm.size}; {updates:,} updates "
          f"of {B} readers x {L} characters, lr {lr0}", flush=True)
    st, log, recent, t0 = arm.start(B), [], [], time.perf_counter()
    Xd = torch.from_numpy(X.astype(np.int64))
    for u in range(updates):
        x, y = Xd[:, u * L:(u + 1) * L].to(dev), Xd[:, u * L + 1:(u + 1) * L + 1].to(dev)
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / total)))
        lg, st = arm.run(x, st, train=True)
        loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(arm.net.parameters(), 1.0)
        opt.step()
        recent.append(float(loss.detach()) / cl.LN2)
        if not math.isfinite(recent[-1]):
            print("the loss is not a number: stopped", flush=True)
            break
        if (u + 1) % 100 == 0:
            row = dict(update=u + 1, bits=round(float(np.mean(recent)), 4))
            recent = []
            if (u + 1) % look == 0 or u + 1 == updates:
                row["told"], row["test_bits"] = cl.quick(arm, ids_t, spans_t)
            log.append(row)
            if "told" in row:
                dt = (time.perf_counter() - t0) / (u + 1)
                print(f"{time.strftime('%H:%M:%S')} {arm_name} s{seed} update {u + 1:5d}/{updates}  practice "
                      f"{row['bits']:.4f} bits  told-questions {row['told']}%  {dt:.3f} s/update", flush=True)
    return arm, log, time.perf_counter() - t0, st


def bench_from(arm, turns, st):
    """cl.bench with every reader starting from the state `st` (one row a reader) in place of rest."""
    assert cl.TEST_B == cl.B
    keep = arm.start
    arm.start = lambda Bn: st                                # cl._right_chars asks the arm for its starting state
    try:
        return cl.bench(arm, turns)
    finally:
        arm.start = keep


def state_path(arm, seed):
    return cl.NETS / f"{arm}_s{seed}_state.pt"


def run(arm_name, seed, dev, lr0, tag="", stop=None):
    OUT.mkdir(parents=True, exist_ok=True)
    arm, log, seconds, st = practice(arm_name, seed, dev, lr0, cl.UPDATES, stop=stop)
    res = dict(arm=arm_name, seed=seed, lr=lr0, updates=len(log) * 100, numbers=arm.numbers, size=arm.size, log=log,
               seconds=round(seconds, 1), device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if not tag:
        res["fresh"] = cl.bench(arm, tw.PRACTICE_TURNS)
        res["long"] = cl.bench(arm, tw.LONG_TURNS)
        res["fresh_cut"] = cl.bench(arm, tw.PRACTICE_TURNS, cut=True)
        res["fresh_on"] = bench_from(arm, tw.PRACTICE_TURNS, st)       # carried on from where practice stopped
        res["long_on"] = bench_from(arm, tw.LONG_TURNS, st)
        res["sample"] = cl.say(arm, cl.SAMPLE)
        text = torch.from_numpy(tw.readers(seed, 16, 513)[:, :512].astype(np.int64)).to(dev)
        was, cl.FAST["on"] = cl.FAST["on"], False
        res["look_end"] = look(arm.net, text)
        cl.FAST["on"] = was
        res["beta"] = round(float(arm.net.beta), 3)
        cl.NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), net_path(arm_name, seed))
        torch.save(st, state_path(arm_name, seed))
    name = f"{tag}{arm_name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    tail = (f"fresh {res['fresh']['told']}% long {res['long']['told']}% bits {res['fresh']['bits']}; carried on: fresh "
            f"{res['fresh_on']['told']}% long {res['long_on']['told']}% bits {res['fresh_on']['bits']}") if not tag else \
        f"practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}"
    print(f"[{name}] {tail}", flush=True)


# ------------------------------------------------------------------------------------ the pilot's choices
def pilot_rows():
    """Every pilot run there is, CL1's own TL runs included: (arm, rate, practice bits over updates 501-600 or
    infinity if the run stopped early, updates, seconds)."""
    rows = []
    for folder, arms in ((CL1_OUT, ("TL",)), (OUT, NEW)):
        for a in arms:
            for p in sorted(folder.glob(f"pilot{a}_s{PILOT_SEED}_lr*.json")):
                r = json.loads(p.read_text())
                done = r["updates"] == PILOT_STOP
                rows.append((a, r["lr"], r["log"][-1]["bits"] if done else float("inf"), r["updates"], r["seconds"]))
    return rows


def best(rows, arm):
    got = [(bits, lr) for a, lr, bits, *_ in rows if a == arm and math.isfinite(bits)]
    return min(got) if got else None


def winner(rows):
    """The family's build with the lowest practice loss at its better rate."""
    got = [(best(rows, a)[0], a) for a in FAMILY if best(rows, a)]
    return min(got)[1] if got else None


def switch_name(w):
    return "THc" if w == "TL" else "TH" + w[2:]


def choices():
    """What the marked runs are, from the pilot's files: (NX, its rate, HX, its rate); a rate is None until its
    pilot runs are in."""
    rows = pilot_rows()
    w = winner(rows)
    if w is None:
        return None
    hx = switch_name(w)
    b = best(rows, hx)
    return w, best(rows, w)[1], hx, b[1] if b else None


def launch(specs, jobs):
    import os
    import subprocess
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo, live, bad = list(specs), [], 0
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    while todo or live:
        while todo and len(live) < jobs:
            a, s, lr, tag, stop = todo.pop(0)
            name = f"{tag}{a}_s{s}" + (f"_lr{lr:g}" if tag else "")
            log = open(OUT / "logs" / f"{name}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang2.py"), "run", "--arm", a, "--seed", str(s),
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


def pilot(jobs):
    """The family at FAMILY_RATES; one more rate for the winner if its better rate is the highest it tried; then
    the winner's switch version at SWITCH_RATES."""
    P_ = lambda a, lr: (a, PILOT_SEED, lr, "pilot", PILOT_STOP)  # noqa: E731
    have = {(a, lr) for a, lr, *_ in pilot_rows()}
    launch([P_(a, lr) for lr in FAMILY_RATES for a in ("TLqf", "TLf", "TLq") if (a, lr) not in have], jobs)
    rows = pilot_rows()
    w = winner(rows)
    tried = [lr for a, lr, *_ in rows if a == w]
    if w != "TL" and best(rows, w)[1] == max(tried) and max(tried) < TOP_RATE:
        launch([P_(w, TOP_RATE)], jobs)
    hx = switch_name(winner(pilot_rows()))
    have = {(a, lr) for a, lr, *_ in pilot_rows()}
    launch([P_(hx, lr) for lr in SWITCH_RATES if (hx, lr) not in have], jobs)
    for row in pilot_rows():
        print("  %s lr %g: %.4f bits (%d updates, %.0f s)" % row, flush=True)
    print(f"the marked runs (NX, its rate, HX, its rate): {choices()}", flush=True)


def digest():
    res = {}
    for folder in (CL1_OUT, OUT):
        for p in sorted(folder.glob("*_s?.json")):
            r = json.loads(p.read_text())
            res[(r["arm"], r["seed"])] = r
    ch = choices()
    nx, hx = (ch[0], ch[2]) if ch else ("TLqf", "THqf")
    arms = tuple(dict.fromkeys((hx, nx, "TH", "TL", "GRU", "L2")))
    rows = pilot_rows()
    lines = [f"CL2 (circuit_lang2.py; {MARKS}): why the looped circuit learns wording slowly, and a loop that remembers by "
             "holding.",
             "Builds: 'q' the soft start (gate settings spread by about one), 'f' free links into the output cells, "
             "'c' CL1's build; TH.. has a hold switch on every looped cell, with holding times spread from 1 to "
             f"{T_MAX} beats at the start. NX = {nx} and HX = {hx} are the builds the pilot chose.",
             "TH, TL, GRU and L2 are CL1's own runs (results/circuit_lang/), on the same text, seeds, size and practice.",
             f"A reply is right only if every character of it is the arm's first choice. 'told': questions about things "
             f"the session told; 'not told': questions whose right reply is \"{tw.IDK}\". 'fresh', 'long', 'cut', 'bits': "
             "as in CL1's digest.", ""]
    if rows:
        lines.append(f"The pilot (seed {PILOT_SEED}, not marked): practice bits a character over updates {PILOT_STOP - 99}-"
                     f"{PILOT_STOP} of the full schedule; '*' is an arm's better rate. TL's rows are CL1's pilot runs.")
        for a, lr, bits, upd, sec in rows:
            star = " *" if best(rows, a) and best(rows, a)[1] == lr else "  "
            lines.append(f"  {a:5s} lr {lr:<6g} {bits:.4f}{star}  ({upd} updates, {sec / max(upd, 1):.3f} s/update)")
        lines.append("")
    lines.append("arm   seed    lr  numbers  size   bits | fresh: told not-told  tell change | long: told not-told |   cut "
                 "| s/update")
    for a in arms:
        for s in SEEDS:
            r = res.get((a, s))
            if r is None:
                continue
            f, lg = r["fresh"], r["long"]
            cut = f"{r['fresh_cut']['told']:5.1f}" if "fresh_cut" in r else "    -"
            lines.append(f"{a:5s} {s:4d} {r['lr']:5g} {r['numbers']:8,d} {r['size']:5d} {f['bits']:6.4f} | {f['told']:11.2f} "
                         f"{f['untold']:8.2f} {f['tell']:5.1f} {f['change']:6.1f} | {lg['told']:10.2f} {lg['untold']:8.2f} | "
                         f"{cut} | {r['seconds'] / max(r['updates'], 1):8.3f}")
    on = [(a, s, res[(a, s)]) for a in arms for s in SEEDS if (a, s) in res and "fresh_on" in res[(a, s)]]
    if on:
        lines += ["", "The same two tests carried on from the state practice stopped in, in place of from rest (pass "
                      "marks, NOTE 1; not a mark). Each reader's first test session follows whatever session its "
                      "practice text stopped in.",
                  "arm   seed   bits | fresh: told not-told  tell change | long: told not-told | fresh told, by thread"]
        for a, s, r in on:
            f, lg = r["fresh_on"], r["long_on"]
            lines.append(f"{a:5s} {s:4d} {f['bits']:6.4f} | {f['told']:11.2f} {f['untold']:8.2f} {f['tell']:5.1f} "
                         f"{f['change']:6.1f} | {lg['told']:10.2f} {lg['untold']:8.2f} | "
                         + " ".join(f"{k} {v}" for k, v in f["thread"].items()))
    marks_at = (100, 300, 600, 1000, 2000, 3000, 4000, 5000, 6000)
    lines += ["", "Practice bits a character at each hundred of updates named (seed 1): how fast each arm learns the text",
              "arm   " + " ".join(f"{u:>6d}" for u in marks_at)]
    for a in arms:
        r = res.get((a, 1))
        if r:
            by = {row["update"]: row["bits"] for row in r["log"]}
            lines.append(f"{a:5s} " + " ".join(f"{by[u]:6.3f}" if u in by else "     -" for u in marks_at))
    for title, key in (("by thread", "thread"), ("by the number of changes since the thing was first told", "changes"),
                       ("by the number of turns since it was last told or changed", "gap")):
        for name in ("fresh", "long"):
            got_rows = [(a, s, res[(a, s)][name][key]) for a in arms for s in SEEDS if (a, s) in res]
            if not got_rows:
                continue
            cols = list(got_rows[0][2])
            lines += ["", f"Questions about things told, {name}, {title} (per cent of replies right)",
                      "arm   seed " + " ".join(f"{c:>7s}" for c in cols)]
            for a, s, d in got_rows:
                lines.append(f"{a:5s} {s:4d} " + " ".join("      -" if d[c] is None else f"{d[c]:7.2f}" for c in cols))
    ends = [(a, s, res[(a, s)]) for a in (hx, nx) for s in SEEDS if (a, s) in res and "look_end" in res[(a, s)]]
    if ends:
        lines += ["", "The new arms after practice, on 16 readers x 512 characters of their seed's text (look() in "
                      "circuit_lang2.py), and the gain their output voltages are read with (8 at the start)"]
        lines += [f"  {a} s{s}: {r['look_end']}; output gain {r.get('beta')}" for a, s, r in ends]
    got = lambda a, name="fresh", key="told": [res[(a, s)][name][key] for s in SEEDS if (a, s) in res]  # noqa: E731
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    full = lambda v, ok: None if len(v) < len(SEEDS) else all(ok(x) for x in v)  # noqa: E731
    pair = lambda u, v, ok: None if min(len(u), len(v)) < len(SEEDS) else all(ok(a, b) for a, b in zip(u, v))  # noqa: E731
    h, n_, th, gru = got(hx), got(nx), got("TH"), got("GRU")
    bh, bth = got(hx, key="bits"), got("TH", key="bits")
    q1 = None if min(len(h), len(th)) < len(SEEDS) else \
        all(a - b >= 10.0 for a, b in zip(h, th)) and all(a < b for a, b in zip(bh, bth))
    lines += ["", f"MARKS (each on every one of seeds 1-3; fresh sessions, questions about things told, unless said; "
                  f"HX = {hx}, NX = {nx})",
              f"  Q1  the new build beats CL1's: HX {h} is 10 points or more above TH {th}, and its bits a character "
              f"{bh} are below TH's {bth}: {word(q1)}",
              f"  Q2  it keeps what it is told: HX {h} is 80% or more: {word(full(h, lambda x: x >= 80.0))}",
              f"  Q3  near the GRU: HX {h} is within 10 points of the GRU {gru} or above it: "
              f"{word(pair(h, gru, lambda a, b: a >= b - 10.0))}",
              f"  Q4  holding is what remembers: HX {h} is 10 points or more above NX {n_}: "
              f"{word(pair(h, n_, lambda a, b: a - b >= 10.0))}",
              f"  Q5  long sessions: HX {got(hx, 'long')} is 60% or more: {word(full(got(hx, 'long'), lambda x: x >= 60.0))}"]
    samp = [(a, res[(a, 1)]["sample"]) for a in arms if (a, 1) in res]
    if samp:
        lines += ["", "A session typed to seed 1 of each arm (the line typed; the right reply; each arm's reply)"]
        for i, (q, want) in enumerate(zip(cl.SAMPLE, cl.SAMPLE_WANT)):
            lines.append(f"  {q}")
            lines.append(f"      right: {want}")
            for a, out in samp:
                lines.append(f"      {a:5s}: {out[i]}" + ("" if out[i] == want else "    <- wrong"))
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    global OUT, CL1_OUT
    ok = True

    def tell(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    x = torch.from_numpy(tw.readers(1, cl.B, cl.CAL_T + 1)[:cl.CAL_B, :cl.CAL_T].astype(np.int64))
    xl = torch.from_numpy(tw.readers(1, 16, 513)[:, :512].astype(np.int64))
    same = []
    with torch.no_grad():
        for hold in (False, True):
            a, b = LoopLM2(V, V, 16, 40, 3, hold, cl.A_GAIN), cl.LoopLM(V, V, 16, 40, 3, hold, cl.A_GAIN)
            sa, sb = a.state_dict(), b.state_dict()
            za, zb = a(x[:8, :24], a.start(8))[0], b(x[:8, :24], b.start(8))[0]
            same.append(sorted(sa) == sorted(sb) and all(torch.equal(sa[k], sb[k]) for k in sa) and torch.equal(za, zb))
    tell("1. with tied output links this file's network is circuit_lang.py's, number for number and answer for answer, "
         "with and without switches", all(same))
    arms = {a: Arm(a, 1, "cpu", cal=x) for a in ("TLq", "THq", "THc", "TLf", "TLqf", "THqf", "TL", "TH")}
    keep = {"a_centre", "c_centre", "a_kgain", "c_kgain", "h_centre", "h_gain"}
    twins = all({k for k in arms[new].net.state_dict() if not torch.equal(arms[new].net.state_dict()[k],
                                                                         arms[old].net.state_dict()[k])} <= keep
                for new, old in (("TLq", "TL"), ("THq", "TH"), ("THc", "TH")))
    nums = {a: (arms[a].size, arms[a].numbers) for a in arms}
    tell("2. TLq, THq and THc are CL1's networks of the same seed, number for number, but for the gates' centres and "
         "gains and the switches' centres and gain; every arm trains within 1% of a million numbers (the builds with "
         "free output links have a few looped cells fewer)", twins
         and all(abs(v[1] - cl.TARGET) < 0.01 * cl.TARGET for v in nums.values()), f"(looped cells, numbers) {nums}")
    lk = {a: look(arms[a].net, xl) for a in ("TLq", "THq", "THc", "TL", "TH")}
    tell("3. the soft start does what it says: the looped cells' gate settings spread by about one in TLq (0.7 to "
         "1.4) and somewhat less in THq, whose cells hold (0.4 to 1.2), and by more than three in CL1's; the input "
         "cells' by about one; a small disturbance of TLq's looped cells dies away (under a third is left after eight "
         "beats) and CL1's TL keeps over half", 0.7 < lk["TLq"]["gate_spread_looped"] < 1.4
         and 0.4 < lk["THq"]["gate_spread_looped"] < 1.2 and all(0.7 < lk[a]["gate_spread_input"] < 1.4 for a in ("TLq", "THq"))
         and lk["TL"]["gate_spread_looped"] > 3.0 and lk["TLq"]["left_after_8"] < 0.34 and lk["TL"]["left_after_8"] > 0.5,
         "; ".join(f"{a} {lk[a]}" for a in ("TLq", "TL")))
    q10, q50, q90 = lk["THq"]["hold_beats_10_50_90"]
    c10, c50, c90 = lk["THc"]["hold_beats_10_50_90"]
    tell(f"4. the switches of THq and THc start mostly shut, with holding times spread wide (a tenth of the cells under "
         f"5 beats, a tenth over {T_MAX // 4}); in CL1's TH nine cells in ten start under one beat; a disturbance of THq's "
         "looped cells is held and does not grow", q10 < 5 and q90 > T_MAX / 4 and c10 < 5 and c90 > T_MAX / 4
         and lk["TH"]["hold_beats_10_50_90"][2] < 1.0 and lk["THq"]["left_after_8"] <= lk["THq"]["left_after_1"] <= 1.02,
         "; ".join(f"{a} {lk[a]}" for a in ("THq", "THc", "TH")))
    fine, notes = True, []
    for a in NEW:
        arm = Arm(a, 2, "cpu", target=60_000, cal=x[:8])
        st = arm.start(8)
        lg, st = arm.run(x[:8, :48], st, train=True)
        loss = F.cross_entropy(lg.reshape(-1, V), x[:8, 1:49].reshape(-1))
        loss.backward()
        gr = [p.grad for p in arm.net.parameters() if p.requires_grad]
        fine &= math.isfinite(loss.item()) and all(g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0
                                                   for g in gr)
        notes.append(f"{a} {loss.item() / LN2:.2f}")
    tell("5. every new arm reads text, and one update's learning signal is finite and reaches every trained tensor", fine,
         "bits: " + ", ".join(notes))
    net = LoopLM2(V, 2, 16, 4, 5, free_out=True)
    with torch.no_grad():
        net.o_up.fill_(-30.0), net.o_dn.fill_(-30.0)
        net.o_up[0, 0] = 30.0                                # output cell 0: pulled up when looped cell 0 is high;
        net.o_dn[1, 0] = 30.0                                # output cell 1: pulled down when it is high; nothing
        net.o_bias.fill_(-30.0), net.o_leak.fill_(-30.0)     # is said when it is low
        W = torch.sigmoid(net.o_up), torch.sigmoid(net.o_dn)
        hi_r, lo_r = torch.tensor([1.0, 0.5, 0.5, 0.5]), torch.tensor([0.0, 0.5, 0.5, 0.5])
        pull = lambda r: [float((r @ w[i, :4] + (1 - r) @ w[i, 4:])) for w in W for i in (0, 1)]  # noqa: E731
    tell("6. a free link can stay silent: with one link set by hand, an output cell is pulled when its source is high "
         "and gets no pull at all, up or down, when the source is low", pull(hi_r)[0] > 0.99 and pull(hi_r)[3] > 0.99
         and max(pull(lo_r)) < 1e-9, f"pulls (up 0, up 1, down 0, down 1): source high {['%.2f' % v for v in pull(hi_r)]}, "
         f"source low {['%.0e' % v for v in pull(lo_r)]}")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        keep_out, keep_cl1 = OUT, CL1_OUT
        OUT, CL1_OUT = Path(d) / "two", Path(d) / "one"
        OUT.mkdir(), CL1_OUT.mkdir()

        def put(folder, a, lr, bits, upd=PILOT_STOP):
            (folder / f"pilot{a}_s{PILOT_SEED}_lr{lr:g}.json").write_text(json.dumps(
                dict(arm=a, lr=lr, updates=upd, seconds=9.0, log=[dict(update=upd, bits=bits)])))
        put(CL1_OUT, "TL", 0.05, 0.97), put(CL1_OUT, "TL", 0.125, 1.25), put(CL1_OUT, "TH", 0.125, 0.87)
        c0 = choices()
        put(OUT, "TLf", 0.05, 0.60), put(OUT, "TLf", 0.125, 0.50), put(OUT, "TLq", 0.05, 0.70)
        put(OUT, "TLqf", 0.05, 0.40), put(OUT, "TLqf", 0.125, 0.10, upd=300)
        c1 = choices()
        put(OUT, "THqf", 0.05, 0.45), put(OUT, "THqf", 0.125, 0.42)
        c2 = choices()
        OUT, CL1_OUT = keep_out, keep_cl1
    tell("7. the pilot's choices, on made-up files: with only CL1's runs the family's best is TL and its switch build "
         "is THc; a run that stopped early does not count; the winner's switch build takes its own better rate",
         c0 == ("TL", 0.05, "THc", None) and c1 == ("TLqf", 0.05, "THqf", None) and c2 == ("TLqf", 0.05, "THqf", 0.125),
         f"{c0}; {c1}; {c2}")
    tell("8. circuit_lang.py builds its arms through this file's class, so its practice, tests and scorer are used "
         "as they are", cl.Arm is Arm and isinstance(Arm("GRU", 1, "cpu"), cl.Arm))
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "pilot", "all", "digest"])
    ap.add_argument("--arm", choices=NEW)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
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
        pilot(a.jobs)
    elif a.cmd == "all":
        nx, lr_n, hx, lr_h = choices()
        assert lr_h is not None, "the pilot has not chosen HX's rate"
        todo = [(arm, s, lr, "", None) for s in SEEDS for arm, lr in ((hx, lr_h), (nx, lr_n))
                if arm != "TL" and not (OUT / f"{arm}_s{s}.json").exists()]
        launch(todo, a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
