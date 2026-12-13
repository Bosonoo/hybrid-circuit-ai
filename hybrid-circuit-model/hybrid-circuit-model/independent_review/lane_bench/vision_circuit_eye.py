"""C2b probe: layered.py's two-gate conductance layers reading Y8's PF lanes (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_c2b_probe.txt (3:15 am).
Design: proposal_c2b_layered_pointer.md (3:10 am).

Arm PFC. Y8's PF lanes (periphery events, hand sense, sharp eye on the pointer) become 3,076 non-negative currents
(periphery counts / 4; the hand as x, y, 1 - x, 1 - y; the eye as plain brightness) driving layered.py's input nodes
(RC followers, rising gates only). Then layered.py's L2 layers (ConductanceLayer, two gates a node, log capacitances
0.002-2 s): four layers of 144, each gated by the inputs and every layer below, and six output nodes read in pairs
as differences: move (logit), velocity x and y (VMAX x tanh). Four exact substeps a 20 ms tick. One forward function,
layered.py's exact parallel scan, for one tick or a whole window. The state is each node's distance from rest (0 V on
inputs, 0.5 V elsewhere), so vision_eye.py's practice resets a stream by zeroing it.

usage (from lane_bench/):
  python -I -B -u vision_circuit_eye.py check
  python -I -B -u vision_circuit_eye.py probe --seed 1 [--updates 300]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import layered as ly  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "circuit_eye"
W = 144
S_SUB = 4
DT_SUB = 0.02 / S_SUB
P2 = 2 * ve.P * ve.P                         # periphery lanes (on, off) at the front of PF's inputs
NC = P2 + 4 + ve.FV * ve.FV                  # input currents
N_OUT = 6
STATE = NC + 4 * W + N_OUT
ACTIVE_IN = 700.0                            # input gates on at once, roughly (see _scale_init)
PF_TRAINABLE = 3987075                       # Y8's PF GRU


class CircuitEye(nn.Module):
    def __init__(self, seed, dev):
        super().__init__()
        torch.manual_seed(seed)
        self.arm = "PFC"
        f64 = dict(dtype=torch.float64, device=dev)
        self.in_gain = nn.Parameter(torch.zeros((), **f64))
        self.c_in = nn.Parameter(torch.full((NC,), -8.0, **f64))
        self.w_leak_in = nn.Parameter(torch.full((NC,), _logit(0.9), **f64))
        self.gate_a, self.gate_b = nn.ParameterList(), nn.ParameterList()
        for idx, (sz, ident) in enumerate([(NC, True), (W, False), (W, False), (W, False), (W, False)]):
            a, b = ly._init_node_gates(sz, 2, seed * 31 + 100 + idx, dev, identity=ident)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))
        kw = dict(rise_only_first=NC, log_cap=True, cap_hi=2.0)
        self.L1 = ly.ConductanceLayer(NC, W, 2, seed + 1, dev, **kw)
        self.L2 = ly.ConductanceLayer(NC + W, W, 2, seed + 2, dev, **kw)
        self.L3 = ly.ConductanceLayer(NC + 2 * W, W, 2, seed + 3, dev, **kw)
        self.L4 = ly.ConductanceLayer(NC + 3 * W, W, 2, seed + 4, dev, **kw)
        self.Lout = ly.ConductanceLayer(NC + 4 * W, N_OUT, 2, seed + 5, dev, **kw)
        for k, (layer, nh) in enumerate(((self.L1, 0), (self.L2, W), (self.L3, 2 * W), (self.L4, 3 * W),
                                         (self.Lout, 4 * W))):
            self._scale_init(layer, nh, seed * 53 + 7 + k, dev)
        self.beta = nn.Parameter(torch.tensor(8.0, **f64))

    @staticmethod
    def _scale_init(layer, nh, seed, dev):
        """layered.py starts each rising input link at a conductance of 0.3, which suits one character being on at a
        time. Here about ACTIVE_IN input gates are on at once (the eye's 1,024 lanes sit near 0.66 on plain
        background), so the input links start at 0.3 / ACTIVE_IN each: about 0.3 in all, as one character gives. The
        links from layers below start by layered.py's own fan-in rule, 1 / (0.3 x their gate count), counting only
        those gates, so that the inputs do not drown them."""
        g = torch.Generator(device=dev).manual_seed(seed)
        d_in = NC + nh
        with torch.no_grad():
            w_in = _logit(0.3 / ACTIVE_IN)
            layer.w_up[:, :NC] = w_in + 0.5 * torch.randn(layer.width, NC, generator=g, device=dev)
            layer.w_dn[:, :NC] = w_in + 0.5 * torch.randn(layer.width, NC, generator=g, device=dev)
            if nh:
                w_h = _logit(min(max(1.0 / (0.3 * 2 * nh), 1e-5), 0.5))
                for lo in (NC, d_in + NC):                        # rising and falling links from the layers below
                    layer.w_up[:, lo:lo + nh] = w_h + 0.5 * torch.randn(layer.width, nh, generator=g, device=dev)
                    layer.w_dn[:, lo:lo + nh] = w_h + 0.5 * torch.randn(layer.width, nh, generator=g, device=dev)

    def active_trainable(self):
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        dead = sum(2 * int((layer.mask == 0).sum().item()) for layer in (self.L1, self.L2, self.L3, self.L4, self.Lout))
        return tot - dead

    @staticmethod
    def currents(x):
        """PF lanes (B, T, 3,074) -> non-negative currents (B, T, NC)."""
        per = x[..., :P2] / float(ve.MAX_COUNT)
        hand = (x[..., P2:P2 + 2] + 1.0) / 2.0
        eye = x[..., P2 + 2:P2 + 2 + ve.FV * ve.FV] + ve.BG
        return torch.cat([per, hand, 1.0 - hand, eye], -1).clamp(0.0, 1.0)

    def _gate(self, vms, bids):
        r, f = [], []
        for vm, bid in zip(vms, bids):
            a, b = self.gate_a[bid].float(), self.gate_b[bid].float()
            n = vm.shape[-1]
            r.append(torch.sigmoid(a[:n] * vm + b[:n]))
            f.append(torch.sigmoid(a[n:] * vm + b[n:]))
        return torch.cat(r + f, -1)

    def _layer(self, layer, vms, bids, v0, ckpt):
        def run(*v):
            return layer.forward_scan(self._gate(list(v), bids), v0, DT_SUB)
        return checkpoint(run, *vms, use_reentrant=False) if ckpt else run(*vms)

    @staticmethod
    def unpack(h):
        st = h[0].float()
        v_in = st[:, :NC]
        vs = [st[:, NC + k * W:NC + (k + 1) * W] + 0.5 for k in range(4)]
        v_out = st[:, NC + 4 * W:] + 0.5
        return v_in, vs, v_out

    def forward(self, x, h=None, ckpt=None):
        B, T, _ = x.shape
        S, N = S_SUB, T * S_SUB
        if h is None:
            h = torch.zeros(1, B, STATE, device=x.device)
        v0_in, v0, v0_out = self.unpack(h)
        ckpt = (T > 8) if ckpt is None else ckpt
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).float()
        I_in = (self.currents(x.float()) * k_in)[:, :, None, :].expand(B, T, S, NC).reshape(B, N, NC)
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.c_in.float())
        g_in = torch.sigmoid(self.w_leak_in.float())
        log_a = (-g_in * (DT_SUB / C_in)).expand(B, N, NC)
        a = torch.exp(log_a)
        b = (-torch.expm1(log_a)) * (I_in / g_in.clamp_min(1e-12))
        v_in = ly.parallel_scan(a, b, v0_in)
        m_in = 0.5 * (v_in[:, :-1] + v_in[:, 1:])
        mid = lambda v: 0.5 * (v[:, :-1] + v[:, 1:])  # noqa: E731
        v1 = self._layer(self.L1, [m_in], [0], v0[0], ckpt)
        m1 = mid(v1)
        v2 = self._layer(self.L2, [m_in, m1], [0, 1], v0[1], ckpt)
        m2 = mid(v2)
        v3 = self._layer(self.L3, [m_in, m1, m2], [0, 1, 2], v0[2], ckpt)
        m3 = mid(v3)
        v4 = self._layer(self.L4, [m_in, m1, m2, m3], [0, 1, 2, 3], v0[3], ckpt)
        m4 = mid(v4)
        vo_all = self._layer(self.Lout, [m_in, m1, m2, m3, m4], [0, 1, 2, 3, 4], v0_out, ckpt)
        vo = vo_all[:, S::S]                                            # after each tick's substeps (B, T, 6)
        beta = self.beta.float()
        move = beta * (vo[..., 0] - vo[..., 1])
        vel = ve.VMAX * torch.tanh(beta * (vo[..., 2:4] - vo[..., 4:6]))
        hn = torch.cat([v_in[:, -1], v1[:, -1] - 0.5, v2[:, -1] - 0.5, v3[:, -1] - 0.5, v4[:, -1] - 0.5,
                        vo_all[:, -1] - 0.5], -1)[None]
        return move, vel, None, hn


def make_net(arm, seed):
    """vision_eye.EyeNet's call shape: the circuit for PFC, Y8's GRU otherwise."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return CircuitEye(seed, dev) if arm == "PFC" else _EyeNet(arm, seed)


_EyeNet = ve.EyeNet
ve.EyeNet = make_net
ve.H = STATE                                   # vision_eye's practice and bench make zero states of this size
ve.ARMS = tuple(ve.ARMS) + ("PFC",)
_n_inputs = ve.n_inputs
ve.n_inputs = lambda arm: _n_inputs("PF") if arm == "PFC" else _n_inputs(arm)
_inputs = ve.inputs
ve.inputs = lambda arm, frames, on, off, worlds: _inputs("PF" if arm == "PFC" else arm, frames, on, off, worlds)
ve.OUT = OUT


def probe(seed, dev, updates=300, planned=3000, B=32, T=512, lr0=0.02, reset_p=0.05):
    """The first `updates` of a `planned`-update run of Y8's recipe, with layered.py's learning rate."""
    torch.manual_seed(seed)
    net = CircuitEye(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = ve.Practice(B, seed, "PFC")
    h = torch.zeros(1, B, STATE, device=dev)
    print(f"circuit eye PFC s{seed}: {net.active_trainable():,} active trainable (PF {PF_TRAINABLE:,}); {updates} of "
          f"{planned} planned updates of {B} streams x {T} ticks, DAgger, lr {lr0}", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / planned)))
        loss, l_move, l_vel, l_gaze, lm, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(((lm > 0).float() == mv).float().mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            move_right_pct=round(100 * float(a[2]), 2),
                            s_per_update=round((time.perf_counter() - t0) / (u + 1), 2)))
            print(f"{time.strftime('%H:%M:%S')} PFC s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  {(time.perf_counter() - t0) / (u + 1):.2f} s/update",
                  flush=True)
    secs = round(time.perf_counter() - t0, 1)
    ve.WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), seed=seed, log=log), ve.WORK / f"circuit_eye_probe_s{seed}.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    rec = dict(arm="PFC", seed=seed, active_trainable=net.active_trainable(), updates=updates, planned=planned,
               streams=B, ticks=T, lr=lr0, seconds=secs, log=log)
    (OUT / f"PFC_probe_s{seed}.json").write_text(json.dumps(rec, indent=1))
    digest(seed)


def digest(seed=1):
    rec = json.loads((OUT / f"PFC_probe_s{seed}.json").read_text())
    pf = json.loads((HERE / "results" / "eye" / "train" / f"PF_s{seed}.json").read_text())
    c = {e["update"]: e for e in rec["log"]}
    p = {e["update"]: e for e in pf["log"]}
    last = max(c)
    L = ["C2b PROBE (vision_circuit_eye.py; pass_marks_c2b_probe.txt): the layered two-gate circuit on Y8's PF lanes, "
         f"seed {seed}, the first {last} of {rec['planned']} planned updates of Y8's recipe (lr {rec['lr']}).",
         f"active trainable: circuit {rec['active_trainable']:,}, PF's GRU {PF_TRAINABLE:,}",
         "update | circuit: move loss  right%   velocity loss | PF (Y8, seed 1): move loss  right%   velocity loss"]
    for u in sorted(c):
        q = p.get(u, {})
        L.append(f"{u:6d} | {c[u]['move_loss']:.4f}  {c[u]['move_right_pct']:6.2f}   {c[u]['vel_loss']:.4f}        | "
                 f"{q.get('move_loss')}  {q.get('move_right_pct')}   {q.get('vel_loss')}")
    spu = rec["seconds"] / rec["updates"]
    m_ratio = c[last]["move_loss"] / p[last]["move_loss"] if last in p else None
    v_ratio = c[last]["vel_loss"] / p[last]["vel_loss"] if last in p else None
    L.append(f"P1 (move loss over the last 100 updates <= 1.5 x PF's): {'PASS' if m_ratio is not None and m_ratio <= 1.5 else 'FAIL'}"
             f" (ratio {m_ratio:.2f}; prediction 45%)" if m_ratio is not None else "P1: no PF value to compare")
    L.append(f"P2 (velocity loss over the last 100 updates <= 2 x PF's): {'PASS' if v_ratio is not None and v_ratio <= 2.0 else 'FAIL'}"
             f" (ratio {v_ratio:.2f}; prediction 40%)" if v_ratio is not None else "P2: no PF value to compare")
    L.append(f"P3 (at most 8 s an update): {'PASS' if spu <= 8.0 else 'FAIL'} ({spu:.2f} s an update; prediction 70%)")
    text = "\n".join(L) + "\n"
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    net = CircuitEye(1, dev)
    # 1. a zero state is the resting state
    v_in, vs, v_out = net.unpack(torch.zeros(1, 2, STATE, device=dev))
    say("1. zero state = rest (0 V on inputs, 0.5 V elsewhere)", float(v_in.abs().max()) == 0.0 and
        all(float((v - 0.5).abs().max()) == 0.0 for v in vs) and float((v_out - 0.5).abs().max()) == 0.0)
    # 2. six ticks at once = six single ticks, state carried
    g = torch.Generator(device="cpu").manual_seed(2)
    B, T = 3, 6

    def rand_lanes(B, T):
        x = torch.zeros(B, T, ve.n_inputs("PF"))
        x[..., :P2] = torch.randint(0, 5, (B, T, P2), generator=g).float() * (torch.rand(B, T, P2, generator=g) < 0.05)
        x[..., P2:P2 + 2] = torch.rand(B, T, 2, generator=g) * 2 - 1
        x[..., P2 + 2:] = torch.rand(B, T, ve.FV * ve.FV, generator=g) * 0.9 - 0.45
        return x.to(dev)
    x = rand_lanes(B, T)
    with torch.no_grad():
        m_all, v_all, _, h_all = net(x, None, ckpt=False)
        h = None
        ms, vls = [], []
        for t in range(T):
            m1, v1, _, h = net(x[:, t:t + 1], h, ckpt=False)
            ms.append(m1)
            vls.append(v1)
        d = max(float((m_all - torch.cat(ms, 1)).abs().max()), float((v_all - torch.cat(vls, 1)).abs().max()),
                float((h_all - h).abs().max()))
    say("2. 6 ticks at once = 6 single ticks, state carried", d < 1e-4, f"(largest difference {d:.2e})")
    # 3. layer and output nodes stay within 0..1 V
    lo, hi = 1.0, 0.0
    with torch.no_grad():
        h = None
        for t in range(200):
            _, _, _, h = net(rand_lanes(4, 1), h, ckpt=False)
            st = h[0, :, NC:] + 0.5
            lo, hi = min(lo, float(st.min())), max(hi, float(st.max()))
    say("3. layer and output nodes within 0..1 V over 200 random ticks", lo >= -1e-6 and hi <= 1.0 + 1e-6,
        f"(range {lo:.4f} .. {hi:.4f})")
    # 4. size
    n = net.active_trainable()
    say("4. active trainable within 10% of PF's GRU", abs(n - PF_TRAINABLE) / PF_TRAINABLE <= 0.10,
        f"({n:,} vs {PF_TRAINABLE:,})")
    # 5. two practice updates (finite loss), timed
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    pr = ve.Practice(32, 1, "PFC")
    h = torch.zeros(1, 32, STATE, device=dev)
    losses, times = [], []
    for u in range(2):
        t0 = time.perf_counter()
        X, mv, vel, gz, reset = pr.window(512, 1.0 if u == 0 else 0.05, net, h, 0.3)
        t1 = time.perf_counter()
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        if dev == "cuda":
            torch.cuda.synchronize()
        losses.append(float(loss.detach()))
        times.append((round(t1 - t0, 2), round(time.perf_counter() - t1, 2)))
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None
    say("5. 2 practice updates of 32 x 512 ticks", all(math.isfinite(v) for v in losses),
        f"(losses {[round(v, 3) for v in losses]}; seconds (rollout, learn) {times}; peak {peak} GB)")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "probe", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        digest(o.seed)
        return 0
    print(f"{time.strftime('%H:%M:%S')} probe PFC seed {o.seed} on {dev}", flush=True)
    probe(o.seed, dev, o.updates)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
