"""Circuit Pointer v1: the two-gate conductance circuit on the event-vision bench (11 December 2026).
Pass marks and predictions: pass_marks_circuit_pointer.txt (proposal_circuit_pointer.md).

Uses lane_bench.py's CircuitNet (two gates per node, exp6 starting values, fixed resting start, log-space C
0.002-2.0) on vision.py's 2,048 event lanes with RISING GATES ONLY on the inputs (falling bank masked off).
10 output points are read in pairs as differences: move logit, velocity (x, y), position (x, y).
Hidden size n_hid = 460 matches vision.py's event GRU (2,805,893 trainable) within 0.2%.
Includes exact piecewise CUDA graph Replay (PIECE=64 ticks) verified against eager BPTT in selftest.

Usage (from lane_bench/):
  python -I -B -u vision_circuit.py selftest [--gpu-mem-gb 3.0]
  python -I -B -u vision_circuit.py timing [--gpu-mem-gb 3.0]
  python -I -B -u vision_circuit.py all --seed 1 [--updates 3000] [--gpu-mem-gb 3.0]
  python -I -B -u vision_circuit.py test --seed 1 [--gpu-mem-gb 2.0]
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
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
import vision as vs  # noqa: E402
from exp.exp6_circuit_native_architectures import _TINY  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "circuit_pointer"
WORK = vs.WORK                                # ~/Documents/data/vision (never in repo)
N_IN = vs.MODES["events"]                     # 2,048 event lanes
N_HID = 460                                   # matches event GRU's 2,805,893 active trainable within 0.2%
N_OUT = 10                                    # 5 pairs: move(2), vel_x(2), vel_y(2), pos_x(2), pos_y(2)
LIT_INIT = 16.0                               # typical non-zero event lanes when cursor/target moves


class VisionCircuit(nn.Module):
    """Two-gate CircuitNet on 2,048 rising-only event lanes, with exact split stepping & vision.py head."""

    def __init__(self, seed=1, dev="cuda", n_hid=N_HID, n_in=N_IN, n_out=N_OUT):
        super().__init__()
        self.mode = "events"
        self.n_in, self.n_hid, self.n_out = n_in, n_hid, n_out
        self.N = n_in + n_hid + n_out
        self.cn = lb.CircuitNet(n_in, n_hid, n_out, seed, dev, lit=LIT_INIT)
        gc = self.cn.gc
        N, h0 = self.N, n_in

        # Mask out the falling bank of input lanes (columns N .. N + n_in - 1): rising gates ONLY on inputs!
        mask = gc.mask_up.clone()
        mask[:, N:N + n_in] = 0.0
        gc.mask_up = mask
        gc.mask_dn = mask.clone()

        # Re-adjust starting weights for the updated fan-in (without falling input gates)
        g = torch.Generator(device=dev).manual_seed(seed + 4242)
        with torch.no_grad():
            fan_in = mask.sum(dim=1).clamp_min(1.0)
            target_p = (1.0 / (0.3 * fan_in)).clamp(1e-5, 0.5)
            row_mean = torch.log(target_p / (1.0 - target_p)).unsqueeze(1)
            wu = row_mean + torch.randn(N, 2 * N, generator=g, device=dev, dtype=torch.float32)
            wd = row_mean + torch.randn(N, 2 * N, generator=g, device=dev, dtype=torch.float32)
            in_mean = _logit(min(0.3, 0.3 / LIT_INIT))
            wu[:, :n_in] = in_mean + torch.randn(N, n_in, generator=g, device=dev, dtype=torch.float32)
            wd[:, :n_in] = in_mean + torch.randn(N, n_in, generator=g, device=dev, dtype=torch.float32)
            gc.w_up.copy_(wu)
            gc.w_dn.copy_(wd)
            # Make paired outputs symmetric at rest by starting output bias/leak identical
            gc.w_bias[n_in + n_hid:].fill_(_logit(0.02))
            gc.w_leak[n_in + n_hid:].fill_(_logit(0.02))

        # Index lists for exact split stepping (skips zero rows 0..n_in-1 and zero falling-input cols N..N+n_in-1)
        ho = torch.arange(h0, N, device=dev)
        self.register_buffer("_ho", ho)
        self.register_buffer("_ho_rows", torch.cat([ho, N + ho]))                 # 2 * (n_hid + n_out) rows
        self.register_buffer("_act_cols", torch.cat([
            torch.arange(0, n_in, device=dev),                                    # rising input gates
            ho,                                                                   # rising hid+out gates
            N + ho,                                                               # falling hid+out gates
        ]))                                                                       # n_in + 2*(n_hid + n_out) cols
        self.register_buffer("rest", torch.zeros(1, N, device=dev))
        self.refresh_rest()
        self.cn.rest = self.rest

    def active_trainable_count(self):
        gc = self.cn.gc
        # 2 * unmasked links + w_bias(N) + w_leak(N) + c(N) + a(n_in + 2*(n_hid+n_out)) + b(same) + in_gain + beta
        n_links = 2 * int(gc.mask_up.sum().item())
        n_gates = 2 * len(self._act_cols)
        return n_links + 3 * self.N + n_gates + 2

    def groups(self):
        return self.cn.groups()

    @torch.no_grad()
    def refresh_rest(self):
        self.cn.rest = self.cn.rest_state(1, dt=0.01, n_steps=200)
        self.rest.copy_(self.cn.rest)

    def start(self, B):
        return self.rest.expand(B, -1).contiguous()

    def prepare_split(self):
        """Build split physical tensors mathematically identical to CircuitNet.physical_fast()."""
        P = self.cn.physical_fast(state_dtype=torch.float32)
        h0, N = self.n_in, self.N
        # Input node constants (no incoming links)
        g_in_up = P.g0[:h0]
        g_in_dn = P.g0[N:N + h0]
        g_in_tot = (g_in_up + g_in_dn).clamp_min(_TINY)
        # Active rows/cols for hidden + output nodes
        W_ho = P.W[self._ho_rows][:, self._act_cols]                              # (2*nho, n_in + 2*nho)
        g0_ho = P.g0[self._ho_rows]
        a_in, b_in = P.a[:h0], P.b[:h0]
        a_ho = torch.cat([P.a[h0:N], P.a[N + h0:]])
        b_ho = torch.cat([P.b[h0:N], P.b[N + h0:]])
        k_in = (K_MAX * torch.sigmoid(self.cn.in_gain)).to(torch.float32)
        bt = self.cn.beta.to(torch.float32)
        return dict(
            g_in_up=g_in_up, g_in_tot=g_in_tot, kin_c=P.neg_inv_C[:h0],
            a_in=a_in, b_in=b_in, a_ho=a_ho, b_ho=b_ho,
            W_ho=W_ho, g0_ho=g0_ho, kho_c=P.neg_inv_C[h0:],
            k_in=k_in, bt=bt,
        )

    @staticmethod
    def _step_split(v_in, v_ho, I_in, dt, sp):
        """Exact split midpoint step matching CircuitNet.step_exact() to float32 precision."""
        # 1. Input wires (ungated RC): exact half-step and full-step
        in_inf = (sp["g_in_up"] + I_in) / sp["g_in_tot"]
        v_in_mid = torch.addcmul(v_in, torch.expm1(sp["g_in_tot"] * (sp["kin_c"] * (0.5 * dt))),
                                 in_inf - v_in, value=-1.0)
        v_in_new = torch.addcmul(v_in, torch.expm1(sp["g_in_tot"] * (sp["kin_c"] * dt)),
                                 in_inf - v_in, value=-1.0)
        # 2. Hidden + output nodes: predictor pass (0.5 * dt) then midpoint pass (dt)
        nho = v_ho.shape[1]
        s0 = torch.cat([
            torch.sigmoid(torch.addcmul(sp["b_in"], sp["a_in"], v_in)),
            torch.sigmoid(torch.addcmul(sp["b_ho"], sp["a_ho"], v_ho.repeat(1, 2))),
        ], dim=1)
        G0 = s0 @ sp["W_ho"].T + sp["g0_ho"]
        up0 = G0[:, :nho]
        tot0 = (up0 + G0[:, nho:]).clamp_min(_TINY)
        v_ho_mid = torch.addcmul(v_ho, torch.expm1(tot0 * (sp["kho_c"] * (0.5 * dt))),
                                 up0 / tot0 - v_ho, value=-1.0)

        sm = torch.cat([
            torch.sigmoid(torch.addcmul(sp["b_in"], sp["a_in"], v_in_mid)),
            torch.sigmoid(torch.addcmul(sp["b_ho"], sp["a_ho"], v_ho_mid.repeat(1, 2))),
        ], dim=1)
        Gm = sm @ sp["W_ho"].T + sp["g0_ho"]
        upm = Gm[:, :nho]
        totm = (upm + Gm[:, nho:]).clamp_min(_TINY)
        v_ho_new = torch.addcmul(v_ho, torch.expm1(totm * (sp["kho_c"] * dt)),
                                 upm / totm - v_ho, value=-1.0)
        return v_in_new, v_ho_new

    def tick_split(self, v, x_tick, n_sub, sp, ckpt=False):
        """One 20 ms tick (n_sub exact substeps). v: (B, N), x_tick: (B, n_in)."""
        dt = lb.BEAT_S / n_sub
        I_in = sp["k_in"] * x_tick
        v_in, v_ho = v[:, :self.n_in], v[:, self.n_in:]
        if ckpt:
            def run(a, b, c):
                for _ in range(n_sub):
                    a, b = self._step_split(a, b, c, dt, sp)
                return a, b
            v_in, v_ho = checkpoint(run, v_in, v_ho, I_in, use_reentrant=False)
        else:
            for _ in range(n_sub):
                v_in, v_ho = self._step_split(v_in, v_ho, I_in, dt, sp)
        return torch.cat([v_in, v_ho], dim=1)

    def readout(self, v, bt=None):
        """Read 10 output points in pairs -> (move, v_xy, pos_xy)."""
        bt = self.cn.beta.to(torch.float32) if bt is None else bt
        vo = v[..., -self.n_out:]
        move = bt * (vo[..., 0] - vo[..., 1])
        vel = vs.VMAX * torch.tanh(bt * (vo[..., 2:4] - vo[..., 4:6]))
        pos = (vs.W / 2.0) * (1.0 + torch.tanh(bt * (vo[..., 6:8] - vo[..., 8:10])))
        return move, vel, pos

    def forward(self, x, h=None, n_sub=4, sp=None, ckpt=False):
        """vision.py-compatible interface: x (B, T, 2048) -> (move (B, T), vel (B, T, 2), pos (B, T, 2), v_end)."""
        B, T, _ = x.shape
        sp = self.prepare_split() if sp is None else sp
        v = self.start(B) if h is None else h
        mvs, vels, poss = [], [], []
        for t in range(T):
            v = self.tick_split(v, x[:, t], n_sub, sp, ckpt=ckpt)
            m, vel, pos = self.readout(v, sp["bt"])
            mvs.append(m); vels.append(vel); poss.append(pos)
        return torch.stack(mvs, 1), torch.stack(vels, 1), torch.stack(poss, 1), v


# ------------------------------------------------------------------------------------ CUDA graph Replay (exact!)
class VisionReplay:
    """Piecewise CUDA graph replay for 512-tick VisionCircuit training (PIECE=64 ticks, 8 pieces) + 1-tick rollout."""

    PIECE = 64

    def __init__(self, net):
        self.net = net
        self.params = [p for p in net.parameters() if p.requires_grad]
        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.graphs, self.roll_graphs, self.pool = {}, {}, None

    def zero(self):
        torch._foreach_zero_([p.grad for p in self.params])

    def _capture_roll(self, B, n_sub, dev):
        net = self.net
        g = dict(v_in=net.start(B).clone(), x=torch.zeros(B, net.n_in, device=dev))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                with torch.no_grad():
                    sp = net.prepare_split()
                    vo = net.tick_split(g["v_in"], g["x"], n_sub, sp, ckpt=False)
                    net.readout(vo, sp["bt"])
        torch.cuda.current_stream().wait_stream(side)
        g["graph"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g["graph"], pool=self.pool):
            with torch.no_grad():
                sp = net.prepare_split()
                g["v_out"] = net.tick_split(g["v_in"], g["x"], n_sub, sp, ckpt=False)
                g["mv"], g["vel"], g["pos"] = net.readout(g["v_out"], sp["bt"])
        if self.pool is None:
            self.pool = g["graph"].pool()
        return g

    @torch.no_grad()
    def roll_tick(self, v, x_tick, n_sub):
        B = v.shape[0]
        key = (B, n_sub)
        if key not in self.roll_graphs:
            self.roll_graphs[key] = self._capture_roll(B, n_sub, v.device)
        g = self.roll_graphs[key]
        g["v_in"].copy_(v)
        g["x"].copy_(x_tick)
        g["graph"].replay()
        return g["mv"].clone(), g["vel"].clone(), g["pos"].clone(), g["v_out"].clone()

    def _capture(self, B, n_sub, dev):
        net, L = self.net, self.PIECE
        g = dict(
            v_in=net.start(B).clone(),
            g_out=torch.zeros(B, net.N, device=dev),
            sx=torch.zeros(B, L, net.n_in, device=dev),
            smv=torch.zeros(B, L, device=dev),
            svel=torch.zeros(B, L, 2, device=dev),
            spos=torch.zeros(B, L, 2, device=dev),
            inv_bt=torch.tensor(1.0 / (B * 512), device=dev),
            inv_mv=torch.tensor(1.0, device=dev),
        )

        def fwd():
            with torch.no_grad():
                sp = net.prepare_split()
                v = g["v_in"]
                for t in range(L):
                    v = net.tick_split(v, g["sx"][:, t], n_sub, sp, ckpt=False)
                return v

        def bwd():
            v0 = g["v_in"].detach().requires_grad_(True)
            sp = net.prepare_split()
            v = v0
            lm_list, lv_list, lp_list = [], [], []
            for t in range(L):
                v = net.tick_split(v, g["sx"][:, t], n_sub, sp, ckpt=True)
                lm, lv, lp = net.readout(v, sp["bt"])
                lm_list.append(lm); lv_list.append(lv); lp_list.append(lp)
            lm = torch.stack(lm_list, 1)
            lv = torch.stack(lv_list, 1)
            lp = torch.stack(lp_list, 1)
            # Exact additive decomposition of vision.py loss across pieces!
            l_mv = F.binary_cross_entropy_with_logits(lm, g["smv"], reduction="sum") * g["inv_bt"]
            l_vel = ((((lv - g["svel"]) / vs.VMAX) ** 2).sum(-1) * g["smv"]).sum() * g["inv_mv"]
            l_pos = (((lp - g["spos"]) / (vs.W / 2.0)) ** 2).sum(-1).sum() * g["inv_bt"]
            loss_part = l_mv + 4.0 * l_vel + 4.0 * l_pos
            obj = loss_part + (v * g["g_out"]).sum()
            gs = torch.autograd.grad(obj, [v0] + self.params, allow_unused=True)
            gp = [(p.grad, d) for p, d in zip(self.params, gs[1:]) if d is not None]
            torch._foreach_add_([a for a, _ in gp], [d for _, d in gp])
            right = ((lm > 0).float() == g["smv"]).float().sum()
            perr = (lp - g["spos"]).norm(dim=-1).sum()
            return (l_mv.detach(), l_vel.detach(), l_pos.detach(), right.detach(), perr.detach(),
                    gs[0] if gs[0] is not None else torch.zeros_like(v0))

        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        kept = [p.grad.clone() for p in self.params]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                fwd()
                bwd()
        torch.cuda.current_stream().wait_stream(side)
        g["fwd"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g["fwd"], pool=self.pool):
            g["v_out"] = fwd()
        if self.pool is None:
            self.pool = g["fwd"].pool()
        g["bwd"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g["bwd"], pool=self.pool):
            g["lm"], g["lv"], g["lp"], g["right"], g["perr"], g["g_in"] = bwd()
        for p, k in zip(self.params, kept):
            p.grad.copy_(k)
        print(f"  recorded vision_circuit piece: {B} streams x {L} ticks, {n_sub} substeps/tick", flush=True)
        return g

    def run_window(self, v0, X, mv, vel, pos, n_sub):
        """Run exact forward + backward over (B, T, ...) window (T divisible by PIECE); returns (v_end, metrics)."""
        B, T, _ = X.shape
        L = self.PIECE
        assert T % L == 0
        key = (B, n_sub)
        if key not in self.graphs:
            self.graphs[key] = self._capture(B, n_sub, X.device)
        g = self.graphs[key]
        n = T // L
        g["inv_bt"].fill_(1.0 / (B * T))
        g["inv_mv"].copy_(1.0 / mv.sum().clamp(min=1.0))

        # Forward pieces saving starts
        g["v_in"].copy_(v0)
        starts = []
        for i in range(n):
            starts.append(g["v_in"].clone())
            g["sx"].copy_(X[:, i * L:(i + 1) * L])
            g["fwd"].replay()
            g["v_in"].copy_(g["v_out"])
        v_end = g["v_in"].clone()

        # Backward pieces
        g["g_out"].zero_()
        tot_lm = tot_lv = tot_lp = tot_r = tot_pe = 0.0
        for i in reversed(range(n)):
            g["v_in"].copy_(starts[i])
            g["sx"].copy_(X[:, i * L:(i + 1) * L])
            g["smv"].copy_(mv[:, i * L:(i + 1) * L])
            g["svel"].copy_(vel[:, i * L:(i + 1) * L])
            g["spos"].copy_(pos[:, i * L:(i + 1) * L])
            g["bwd"].replay()
            tot_lm += float(g["lm"]); tot_lv += float(g["lv"]); tot_lp += float(g["lp"])
            tot_r += float(g["right"]); tot_pe += float(g["perr"])
            g["g_out"].copy_(g["g_in"])
        return v_end, (tot_lm, tot_lv, tot_lp, tot_r / (B * T), tot_pe / (B * T))


# ------------------------------------------------------------------------------------ practice & test
def rollout_window(pr, T, reset_p, net, h, p_net, n_sub, rp=None):
    """Same as vision.Practice.window, except power-on resets circuit state to net.rest (not 0) and uses rp.roll_tick."""
    B = len(pr.worlds)
    reset = pr.rng.random(B) < reset_p
    drive = (pr.rng.random(B) < p_net) if (net is not None and p_net > 0.0) else np.zeros(B, dtype=bool)
    reset_t = torch.from_numpy(reset).to(h.device)
    if drive.any():
        hg = torch.where(reset_t[:, None], net.rest.expand(B, -1), h)
        sp = None if rp is not None else net.prepare_split()
    for b in np.nonzero(reset)[0]:
        pr.worlds[b].power_on()
        pr.retina.reset(b, pr.worlds[b].render())
        pr.fresh[b] = 1.0
    X = np.zeros((B, T, vs.MODES["events"]), dtype=np.float32)
    mv = np.zeros((B, T), dtype=np.float32)
    vel = np.zeros((B, T, 2), dtype=np.float32)
    pos = np.zeros((B, T, 2), dtype=np.float32)
    for t in range(T):
        frames = np.stack([w.render() for w in pr.worlds])
        on, off = pr.retina(frames)
        X[:, t] = vs.inputs("events", frames, on, off, pr.fresh)
        pr.fresh[:] = 0.0
        if drive.any():
            xt = torch.from_numpy(X[:, t]).to(h.device)
            if rp is not None:
                lm, vv, _, hg = rp.roll_tick(hg, xt, n_sub)
                nm, nv = (lm > 0).cpu().numpy(), vv.double().cpu().numpy()
            else:
                with torch.no_grad():
                    hg = net.tick_split(hg, xt, n_sub, sp)
                    lm, vv, _ = net.readout(hg, sp["bt"])
                nm, nv = (lm > 0).cpu().numpy(), vv.double().cpu().numpy()
        for b, w in enumerate(pr.worlds):
            m, v = w.teacher()
            mv[b, t], vel[b, t], pos[b, t] = m, v, w.pos
            if drive[b]:
                w.step(bool(nm[b]), nv[b], practice=False)
            else:
                w.step(practice=True)
    return X, mv, vel, pos, reset


def ckpt_path(seed, tag=""):
    return WORK / f"vision_circuit{tag}_s{seed}.pt"


def train(seed, dev, updates=3000, B=32, T=512, reset_p=0.05, use_graph=True, tag=""):
    torch.manual_seed(seed)
    net = VisionCircuit(seed=seed, dev=dev)
    opt = torch.optim.Adam([dict(g, base_lr=g["lr"]) for g in net.groups()])
    pr = vs.Practice(B, seed, "events")
    rp = VisionReplay(net) if (use_graph and dev == "cuda") else None
    h = net.start(B).clone()
    steps_rng = np.random.default_rng(seed + 999)
    pick = steps_rng.integers(0, 2, updates + 1)
    n_act = net.active_trainable_count()
    print(f"vision_circuit{tag} s{seed}: n_hid={net.n_hid}, active={n_act:,} (GRU events=2,805,893); "
          f"{updates} updates of {B} x {T} ticks, graph={rp is not None}", flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000.0)
        n_sub = (2, 4)[int(pick[u])]
        X, mv, vel, pos, reset = rollout_window(pr, T, reset_p if u else 1.0, net, h, p_net, n_sub, rp=rp)
        Xt, mvt, velt, post = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pos))
        reset_t = torch.from_numpy(reset).to(dev)
        h = torch.where(reset_t[:, None], net.rest.expand(B, -1), h)
        scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * scale
        if rp is not None:
            rp.zero()
            hn, met = rp.run_window(h, Xt, mvt, velt, post, n_sub)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            h = hn.detach()
            recent.append(list(met))
        else:
            opt.zero_grad(set_to_none=True)
            lm, lv, lp, hn = net(Xt, h, n_sub=n_sub, ckpt=True)
            l_move = F.binary_cross_entropy_with_logits(lm, mvt)
            l_vel = (((lv - velt) / vs.VMAX) ** 2).sum(-1).mul(mvt).sum() / mvt.sum().clamp(min=1.0)
            l_pos = (((lp - post) / (vs.W / 2.0)) ** 2).sum(-1).mean()
            loss = l_move + 4.0 * l_vel + 4.0 * l_pos
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            h = hn.detach()
            with torch.no_grad():
                recent.append([float(l_move), float(l_vel), float(l_pos),
                               float(((lm > 0).float() == mvt).float().mean()),
                               float(((lp - post).norm(dim=-1)).mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            sec = time.perf_counter() - t0
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            pos_loss=round(float(a[2]), 4), move_right_pct=round(100 * float(a[3]), 2),
                            pos_err_px=round(float(a[4]), 3), sec_per_upd=round(sec / (u + 1), 3)))
            print(f"{time.strftime('%H:%M:%S')} update {u + 1:5d}/{updates}  move {a[0]:.4f} ({100 * a[3]:.2f}% right)  "
                  f"velocity {a[1]:.4f}  position {a[4]:.2f} px  {sec / (u + 1):.2f} s/update", flush=True)
            # Periodic checkpoint every 500 updates
            if (u + 1) % 500 == 0:
                WORK.mkdir(parents=True, exist_ok=True)
                torch.save(dict(model=net.state_dict(), seed=seed, n_hid=net.n_hid, update=u + 1, log=log),
                           ckpt_path(seed, tag))
    secs = round(time.perf_counter() - t0, 1)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), seed=seed, n_hid=net.n_hid, update=updates, log=log), ckpt_path(seed, tag))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"circuit_events{tag}_s{seed}.json").write_text(json.dumps(dict(
        arm="C", tag=tag, seed=seed, n_hid=net.n_hid, active_trainable=n_act, updates=updates, streams=B, ticks=T,
        reset=reset_p, seconds=secs, sec_per_update=round(secs / updates, 3), peak_GB=peak, log=log), indent=1))
    print(f"trained in {secs:.0f}s (peak {peak:.2f} GB)", flush=True)
    return net


@torch.no_grad()
def test(seed, dev, B=200, T=1500, n_sub=4, tag="", net=None):
    if net is None:
        saved = torch.load(ckpt_path(seed, tag), map_location=dev, weights_only=False)
        net = VisionCircuit(seed=seed, dev=dev, n_hid=saved.get("n_hid", N_HID))
        net.load_state_dict(saved["model"])
    net.eval()
    sp = net.prepare_split()
    h = [net.start(B).clone()]
    rp = VisionReplay(net) if dev == "cuda" else None

    def policy(frames, on, off, fresh, worlds):
        x = torch.from_numpy(vs.inputs("events", frames, on, off, fresh)).to(dev)
        if rp is not None:
            lm, v, pos, h[0] = rp.roll_tick(h[0], x, n_sub)
        else:
            h[0] = net.tick_split(h[0], x, n_sub, sp)
            lm, v, pos = net.readout(h[0], sp["bt"])
        return (lm > 0).cpu().numpy(), v.double().cpu().numpy(), pos.double().cpu().numpy()

    t0 = time.perf_counter()
    res = vs.run_bench(policy, B, T)
    res.update(arm="C", tag=tag, seed=seed, n_sub=n_sub, test_streams=B, test_seconds=T * 0.02,
               run_seconds=round(time.perf_counter() - t0, 2))
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"circuit_events{tag}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[vision_circuit{tag} s{seed}] {json.dumps(res)}", flush=True)
    return res


# ------------------------------------------------------------------------------------ selftest & timing
def selftest(dev):
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    # 1. vision.py check still passes
    check("vision.py check passes", vs.check() == 0)

    # 2. stepping 512 ticks in one call equals 512 one-tick calls (small n_hid=32 for speed)
    small = VisionCircuit(seed=1, dev=dev, n_hid=32, n_in=64)
    small.eval()
    x512 = (torch.rand(4, 512, 64, device=dev) < 0.05).float()
    with torch.no_grad():
        m1, v1, p1, h1 = small(x512, n_sub=4)
        sp = small.prepare_split()
        hc = small.start(4)
        ms, vels, poss = [], [], []
        for t in range(512):
            hc = small.tick_split(hc, x512[:, t], 4, sp)
            m, vel, pos = small.readout(hc, sp["bt"])
            ms.append(m); vels.append(vel); poss.append(pos)
        d_512 = max(float((m1 - torch.stack(ms, 1)).abs().max()),
                    float((v1 - torch.stack(vels, 1)).abs().max()),
                    float((p1 - torch.stack(poss, 1)).abs().max()),
                    float((h1 - hc).abs().max()))
    check("512 ticks in one call == 512 one-tick calls", d_512 < 1e-6, f"(max diff {d_512:.2e})")

    # 3. split step equals full CircuitNet.step_exact with falling input bank masked
    with torch.no_grad():
        small.cn.prepare()
        v0 = small.start(4)
        x1 = (torch.rand(4, 64, device=dev) < 0.1).float()
        v_ref = small.cn.beat(v0, x1, 4)
        v_spl = small.tick_split(v0, x1, 4, small.prepare_split())
        d_eq = float((v_ref - v_spl).abs().max())
    check("split step == CircuitNet.step_exact with falling input bank masked", d_eq < 1e-5, f"(max diff {d_eq:.2e})")

    # 4. still screen -> no events -> move stays at resting value
    with torch.no_grad():
        h_s = small.start(4)
        m0, _, _ = small.readout(h_s)
        x0 = torch.zeros(4, 64, device=dev)
        sp = small.prepare_split()
        max_dm = 0.0
        for _ in range(50):
            h_s = small.tick_split(h_s, x0, 4, sp)
            mt, _, _ = small.readout(h_s, sp["bt"])
            max_dm = max(max_dm, float((mt - m0).abs().max()))
    check("no events from rest: move stays at resting value over 50 ticks", max_dm < 1e-3, f"(max drift {max_dm:.2e})")

    # 5. Full-size active trainable count within 2% of event GRU's 2,805,893
    full = VisionCircuit(seed=1, dev=dev)
    n_act = full.active_trainable_count()
    rel = abs(n_act - 2_805_893) / 2_805_893
    check("full-size active trainable within 2% of event GRU (2,805,893)", rel < 0.02,
          f"(n_hid={full.n_hid}, active={n_act:,}, rel={100 * rel:.2f}%)")

    # 6. Piecewise CUDA graph VisionReplay loss & gradients == eager BPTT (128 ticks = 2 pieces)
    if dev == "cuda":
        small2 = VisionCircuit(seed=2, dev=dev, n_hid=32, n_in=64)
        B_t, T_t = 4, 128
        xt = (torch.rand(B_t, T_t, 64, device=dev) < 0.05).float()
        mvt = (torch.rand(B_t, T_t, device=dev) < 0.2).float()
        velt = torch.randn(B_t, T_t, 2, device=dev).clamp(-vs.VMAX, vs.VMAX)
        post = torch.rand(B_t, T_t, 2, device=dev) * vs.W
        v0 = small2.start(B_t)
        # Eager
        small2.zero_grad(set_to_none=True)
        lm, lv, lp, hn_e = small2(xt, v0, n_sub=2, ckpt=True)
        l_e = (F.binary_cross_entropy_with_logits(lm, mvt)
               + 4.0 * (((lv - velt) / vs.VMAX) ** 2).sum(-1).mul(mvt).sum() / mvt.sum().clamp(min=1.0)
               + 4.0 * (((lp - post) / (vs.W / 2.0)) ** 2).sum(-1).mean())
        l_e.backward()
        ge = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in small2.parameters()]
        hn_e_det = hn_e.detach().clone()
        l_e_val = float(l_e.detach())
        del lm, lv, lp, hn_e, l_e
        # Replay
        rp = VisionReplay(small2)
        rp.zero()
        hn_r, met = rp.run_window(v0, xt, mvt, velt, post, n_sub=2)
        l_r = met[0] + 4.0 * met[1] + 4.0 * met[2]
        gr = [p.grad.clone() for p in small2.parameters()]
        d_loss = abs(l_e_val - l_r)
        d_state = float((hn_e_det - hn_r).abs().max())
        max_rel_g = max(float((a - b).abs().max() / (b.abs().max().clamp(min=1e-6))) for a, b in zip(ge, gr))
        check("VisionReplay CUDA graph == eager BPTT (loss, state, grads)",
              d_loss < 1e-5 and d_state < 1e-5 and max_rel_g < 1e-4,
              f"(loss diff {d_loss:.2e}, state {d_state:.2e}, max rel grad {max_rel_g:.2e})")

    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing(dev):
    net = VisionCircuit(seed=1, dev=dev)
    opt = torch.optim.Adam([dict(g) for g in net.groups()])
    rp = VisionReplay(net) if dev == "cuda" else None
    pr = vs.Practice(32, 1, "events")
    h = net.start(32).clone()
    for n_sub in (2, 4):
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        ts = []
        for r in range(3):
            t0 = time.perf_counter()
            X, mv, vel, pos, reset = rollout_window(pr, 512, 0.05, net, h, 0.8, n_sub, rp=rp)
            Xt, mvt, velt, post = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pos))
            rp.zero()
            h, _ = rp.run_window(h, Xt, mvt, velt, post, n_sub)
            opt.step()
            h = h.detach()
            if dev == "cuda":
                torch.cuda.synchronize()
            if r >= 1:
                ts.append(time.perf_counter() - t0)
        peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
        print(f"  VisionCircuit 32x512 n_sub={n_sub} (with 0.8 DAgger rollout): {np.mean(ts):.2f} s/upd, "
              f"peak {peak:.2f} GB (~{np.mean(ts)*3000/3600:.2f} h for 3,000 upd)", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "timing", "train", "test", "all"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gpu-mem-gb", type=float, default=3.5)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        sys.exit(selftest(dev))
    if o.cmd == "timing":
        sys.exit(timing(dev))
    net = None
    if o.cmd in ("train", "all"):
        net = train(o.seed, dev, updates=o.updates, tag=o.tag)
    if o.cmd in ("test", "all"):
        test(o.seed, dev, tag=o.tag, net=net)
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
