"""C4: Seeing things that don't move (12 December 2026; pass_marks_vision_still.txt; proposal_before_v1.md §C4).
Imports vision.py unchanged. Tests three fixes for V2s = 0% (stationary targets present at power-on):
  LK   events + 6th "look" output (1 px microsaccade of retina ref, cap=16 on look ticks)
  LKL  LK + shared retinal front (8 x 5x5 conv + ReLU + 2x2 max-pool -> 2,048 features)
  FL   mode "look" (full frame at power-on, then events) + same 8 x 5x5 local front, no look action

Checkpoints saved strictly outside repo in ~/Documents/data/vision/.

Usage (from lane_bench/):
  python -I -B -u vision_still.py selftest
  python -I -B -u vision_still.py all --arm LKL --seed 1 --gpu-mem-gb 2.0
"""
from __future__ import annotations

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision as vs  # noqa: E402

OUT = HERE / "results" / "vision_still"
WORK = vs.WORK
LOOK_CAP = 16
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


# ------------------------------------------------------------------------------------ retina with microsaccade look
class LookRetina:
    """vision.Retina extended with an optional per-stream 1-px reference shift (microsaccade) & cap=16 on look ticks."""

    def __init__(self, B):
        self.ref = np.zeros((B, vs.W, vs.W), dtype=np.float32)

    def reset(self, b, frame):
        self.ref[b] = np.log(frame + vs.EPS)

    def shift_ref(self, b, dx, dy):
        r = self.ref[b]
        # Replicate-border 1-pixel shift so every real edge fires without artificial border artifacts
        out = np.empty_like(r)
        if dx == 1:
            out[:, 1:] = r[:, :-1]; out[:, 0] = r[:, 0]
        elif dx == -1:
            out[:, :-1] = r[:, 1:]; out[:, -1] = r[:, -1]
        elif dy == 1:
            out[1:, :] = r[:-1, :]; out[0, :] = r[0, :]
        else:
            out[:-1, :] = r[1:, :]; out[-1, :] = r[-1, :]
        self.ref[b] = out

    def step(self, frames, look_mask=None):
        L = np.log(frames + vs.EPS)
        n = np.trunc((L - self.ref) / vs.THETA)
        self.ref += n * vs.THETA
        if look_mask is None:
            cap = vs.MAX_COUNT
            on = np.clip(n, 0, cap)
            off = np.clip(-n, 0, cap)
        else:
            caps = np.where(look_mask, LOOK_CAP, vs.MAX_COUNT).astype(np.float32)[:, None, None]
            on = np.clip(n, 0.0, caps)
            off = np.clip(-n, 0.0, caps)
        return on.astype(np.float32), off.astype(np.float32)


def pack_input(arm, frames, on, off, fresh):
    """Returns input array for one tick:
       LK:  (B, 2*W*W) flat
       LKL: (B, 2, W, W)
       FL:  (B, 3, W, W) with channel 2 = (frame - BG) * fresh
    """
    B = frames.shape[0]
    if arm == "LK":
        return np.concatenate([on.reshape(B, -1), off.reshape(B, -1)], axis=1)
    if arm == "LKL":
        return np.stack([on, off], axis=1)
    f = (frames - vs.BG) * fresh[:, None, None]
    return np.stack([on, off, f], axis=1)


# ------------------------------------------------------------------------------------ networks
class StillVisionNet(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.arm = arm
        self.has_look = arm in ("LK", "LKL")
        if arm == "LK":
            self.conv = None
            d_in = 2 * vs.W * vs.W
        else:
            c_in = 2 if arm == "LKL" else 3
            self.conv = nn.Conv2d(c_in, 8, kernel_size=5, padding=2)
            d_in = 8 * (vs.W // 2) * (vs.W // 2)  # 8 * 16 * 16 = 2048
        self.gru = nn.GRU(d_in, vs.H, batch_first=True)
        self.head = nn.Linear(vs.H, 6 if self.has_look else 5)

    def encode(self, x):
        if self.conv is None:
            return x
        B, T, C, H, W = x.shape
        y = F.relu(self.conv(x.reshape(B * T, C, H, W)))
        y = F.max_pool2d(y, 2, 2)
        return y.reshape(B, T, -1)

    def forward(self, x, h=None):
        feat = self.encode(x)
        o, h = self.gru(feat, h)
        z = self.head(o)
        move = z[..., 0]
        v = vs.VMAX * torch.tanh(z[..., 1:3])
        pos = (vs.W / 2) * (1.0 + torch.tanh(z[..., 3:5]))
        look = z[..., 5] if self.has_look else None
        return move, v, pos, look, h


# ------------------------------------------------------------------------------------ practice & eval
class StillPractice:
    def __init__(self, arm, B, seed):
        self.arm = arm
        self.has_look = arm in ("LK", "LKL")
        self.rng = np.random.default_rng([seed, 41])
        self.worlds = [vs.World(np.random.default_rng([seed, 42, b])) for b in range(B)]
        self.retina = LookRetina(B)
        self.fresh = np.ones(B, dtype=np.float32)
        self.since_on = np.zeros(B, dtype=np.int32)
        self.since_ev = np.zeros(B, dtype=np.int32)
        self.pending_look = np.zeros(B, dtype=bool)
        for b, w in enumerate(self.worlds):
            self.retina.reset(b, w.render())

    def teacher_look(self, b, w):
        if self.since_on[b] < 3:
            return 1.0
        if self.since_ev[b] >= 100 and w.target is None:
            return 1.0
        return 0.0

    def window(self, T, reset_p, net=None, h=None, p_net=0.0):
        B = len(self.worlds)
        reset = self.rng.random(B) < reset_p
        drive = (self.rng.random(B) < p_net) if net is not None else np.zeros(B, dtype=bool)
        if drive.any():
            hg = h * torch.from_numpy(~reset).to(h.device).float()[None, :, None]
        for b in np.nonzero(reset)[0]:
            self.worlds[b].power_on()
            self.retina.reset(b, self.worlds[b].render())
            self.fresh[b] = 1.0
            self.since_on[b] = 0
            self.since_ev[b] = 0
            self.pending_look[b] = False

        if self.arm == "LK":
            X = np.zeros((B, T, 2 * vs.W * vs.W), dtype=np.float32)
        else:
            c_in = 2 if self.arm == "LKL" else 3
            X = np.zeros((B, T, c_in, vs.W, vs.W), dtype=np.float32)
        mv = np.zeros((B, T), dtype=np.float32)
        vel = np.zeros((B, T, 2), dtype=np.float32)
        pos = np.zeros((B, T, 2), dtype=np.float32)
        lk = np.zeros((B, T), dtype=np.float32)

        for t in range(T):
            # Apply microsaccade scheduled on previous tick
            look_now = self.pending_look.copy()
            if self.has_look and look_now.any():
                for b in np.nonzero(look_now)[0]:
                    dx, dy = DIRS[int(self.rng.integers(4))]
                    self.retina.shift_ref(b, dx, dy)
            frames = np.stack([w.render() for w in self.worlds])
            on, off = self.retina.step(frames, look_now if self.has_look else None)
            X[:, t] = pack_input(self.arm, frames, on, off, self.fresh)
            self.fresh[:] = 0.0

            ev_any = (on + off).sum((1, 2)) > 0
            self.since_ev = np.where(ev_any, 0, self.since_ev + 1)

            if drive.any():
                with torch.no_grad():
                    xt = torch.from_numpy(X[:, t]).to(hg.device)[:, None]
                    lm, vv, _, ll, hg = net(xt, hg)
                nm = (lm[:, 0] > 0).cpu().numpy()
                nv = vv[:, 0].double().cpu().numpy()
                nl = (ll[:, 0] > 0).cpu().numpy() if ll is not None else np.zeros(B, dtype=bool)

            next_look = np.zeros(B, dtype=bool)
            for b, w in enumerate(self.worlds):
                m, v = w.teacher()
                mv[b, t], vel[b, t], pos[b, t] = m, v, w.pos
                tl = self.teacher_look(b, w) if self.has_look else 0.0
                lk[b, t] = tl
                if self.has_look:
                    do_look = bool(nl[b]) if drive[b] else (tl > 0.5)
                    next_look[b] = do_look
                    if do_look:
                        self.since_ev[b] = 0
                if drive[b]:
                    w.step(bool(nm[b]), nv[b], practice=False)
                else:
                    w.step(practice=True)
                self.since_on[b] += 1
            self.pending_look = next_look
        return X, mv, vel, pos, lk, reset


def ckpt_path(arm, seed, tag=""):
    return WORK / f"vision_still_{arm}{tag}_s{seed}.pt"


def train(arm, seed, dev, updates=3000, B=32, T=512, lr0=1e-3, reset_p=0.05, tag=""):
    torch.manual_seed(seed)
    net = StillVisionNet(arm, seed).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = StillPractice(arm, B, seed)
    h = torch.zeros(1, B, vs.H, device=dev)
    n_par = vs.trainable(net)
    print(f"vision_still {arm}{tag} s{seed}: {n_par:,} trainable; {updates} updates of {B}x{T}", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, pos, lk, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        Xt = torch.from_numpy(X).to(dev)
        mvt = torch.from_numpy(mv).to(dev)
        velt = torch.from_numpy(vel).to(dev)
        post = torch.from_numpy(pos).to(dev)
        lkt = torch.from_numpy(lk).to(dev)
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        lm, lv, lp, ll, hn = net(Xt, h)
        l_move = F.binary_cross_entropy_with_logits(lm, mvt)
        l_vel = (((lv - velt) / vs.VMAX) ** 2).sum(-1).mul(mvt).sum() / mvt.sum().clamp(min=1.0)
        l_pos = (((lp - post) / (vs.W / 2)) ** 2).sum(-1).mean()
        loss = l_move + 4.0 * l_vel + 4.0 * l_pos
        l_look_val = 0.0
        if ll is not None:
            # Upweight rare positive look ticks slightly (pos_weight=4) so network learns power-on looks crisply
            l_look = F.binary_cross_entropy_with_logits(ll, lkt, pos_weight=torch.tensor(4.0, device=dev))
            loss = loss + 1.0 * l_look
            l_look_val = float(l_look)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            said = (lm > 0).float()
            recent.append([float(l_move), float(l_vel), float(l_pos), l_look_val,
                           float((said == mvt).float().mean()),
                           float(((lp - post).norm(dim=-1)).mean())])
        if (u + 1) % 200 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(a[0], 4), vel_loss=round(a[1], 4),
                            pos_loss=round(a[2], 4), look_loss=round(a[3], 4),
                            move_right_pct=round(100 * a[4], 2), pos_err_px=round(a[5], 3)))
            print(f"{time.strftime('%H:%M:%S')} upd {u + 1:5d}/{updates}  move={a[0]:.4f}({100*a[4]:.1f}%)  "
                  f"vel={a[1]:.4f}  pos={a[5]:.2f}px  look={a[3]:.4f}  {(time.perf_counter()-t0)/(u+1):.2f}s/upd",
                  flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, log=log), ckpt_path(arm, seed, tag))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"{arm}{tag}_s{seed}.json").write_text(json.dumps(dict(
        arm=arm, seed=seed, tag=tag, trainable=n_par, updates=updates, streams=B, ticks=T,
        seconds=round(time.perf_counter() - t0, 1), log=log), indent=1), encoding="utf-8")
    print("trained", flush=True)


def run_bench_still(arm, policy, B=200, T=1500, seed=7):
    """Exact vision.py closed-loop benchmark extended with LookRetina & quiet look-rate measurement (VS3)."""
    has_look = arm in ("LK", "LKL")
    rng = np.random.default_rng([seed, 177])
    worlds = [vs.World(np.random.default_rng([seed, 99, b])) for b in range(B)]
    retina = LookRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    fresh = np.ones(B, dtype=np.float32)
    pending_look = np.zeros(B, dtype=bool)
    err_user, err_rest = [], []
    targets, stretches = [], []
    cur = [None] * B
    stretch = [dict(start=0, quiet=True) if w.target is None else None for w in worlds]
    quiet_ticks = 0
    quiet_looks = 0
    for b, w in enumerate(worlds):
        if w.target is not None:
            cur[b] = dict(t0=0, hit=None, power_on=True, start=w.pos.copy(), length=0.0, began=None)

    for t in range(T):
        look_now = pending_look.copy()
        if has_look and look_now.any():
            for b in np.nonzero(look_now)[0]:
                dx, dy = DIRS[int(rng.integers(4))]
                retina.shift_ref(b, dx, dy)
        frames = np.stack([w.render() for w in worlds])
        on, off = retina.step(frames, look_now if has_look else None)
        mv, v, pos, do_look = policy(frames, on, off, fresh, worlds, t)
        fresh[:] = 0.0
        pending_look = do_look.astype(bool) if has_look else np.zeros(B, dtype=bool)

        for b, w in enumerate(worlds):
            e = float(np.linalg.norm(pos[b] - w.pos))
            if w.phase == "user":
                err_user.append(e)
            elif (w.phase == "idle" and w.user_end is not None and 100 <= w.ticks - w.user_end <= 250
                  and w.target is None):
                err_rest.append(e)
            if stretch[b] is not None:
                quiet_ticks += 1
                if has_look and pending_look[b]:
                    quiet_looks += 1
                if mv[b]:
                    stretch[b]["quiet"] = False
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], practice=False)
            c = cur[b]
            if c is not None:
                c["length"] += float(np.linalg.norm(w.pos - before))
                if c["began"] is None and mv[b]:
                    c["began"] = t
                if w.event == "hit":
                    c["hit"] = t + 1 - c["t0"]
                    c["direct"] = float(np.linalg.norm(w.pos - c["start"])) / max(c["length"], 1e-6)
            if w.event == "target":
                if stretch[b] is not None:
                    stretches.append(stretch[b])
                    stretch[b] = None
                cur[b] = dict(t0=t + 1, hit=None, power_on=False, start=w.pos.copy(), length=0.0, began=None)
            elif w.event in ("target_gone", "target_missed"):
                targets.append(cur[b])
                cur[b] = None
                stretch[b] = dict(start=t + 1, quiet=True)

    for b in range(B):
        if stretch[b] is not None and T - stretch[b]["start"] >= 50:
            stretches.append(stretch[b])
        if cur[b] is not None and (cur[b]["hit"] is not None or T - cur[b]["t0"] >= 100):
            targets.append(cur[b])

    hits = lambda ts: [c for c in ts if c["hit"] is not None and c["hit"] <= 100]  # noqa: E731
    later = [c for c in targets if not c["power_on"]]
    first = [c for c in targets if c["power_on"]]
    times = [c["hit"] * 20 for c in hits(later)]
    times_on = [c["hit"] * 20 for c in hits(first)]
    direct = [c["direct"] for c in hits(later) if "direct" in c]
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    looks_per_2s = round(quiet_looks / max(quiet_ticks / 100.0, 1e-6), 3) if has_look else 0.0
    return dict(
        V1_err_moving_px=mean(err_user),
        V1_err_after_stop_px=mean(err_rest),
        V2_hit_within_2s_pct=pct(len(hits(later)), len(later)),
        V2_targets=len(later),
        V2_median_ms=round(float(np.median(times)), 1) if times else None,
        V2_directness=mean(direct),
        V2s_hit_within_2s_pct=pct(len(hits(first)), len(first)),
        V2s_targets=len(first),
        V2s_median_ms=round(float(np.median(times_on)), 1) if times_on else None,
        V3_quiet_pct=pct(sum(s["quiet"] for s in stretches), len(stretches)),
        V3_stretches=len(stretches),
        VS3_looks_per_2s_quiet=looks_per_2s,
    )


def eval_arm(arm, seed, dev, tag=""):
    sv = torch.load(ckpt_path(arm, seed, tag), map_location=dev, weights_only=False)
    net = StillVisionNet(arm, seed).to(dev)
    net.load_state_dict(sv["model"])
    net.eval()
    h = [None]

    def policy(frames, on, off, fresh, worlds, t):
        B = frames.shape[0]
        if h[0] is None:
            h[0] = torch.zeros(1, B, vs.H, device=dev)
        x = pack_input(arm, frames, on, off, fresh)
        with torch.no_grad():
            lm, lv, lp, ll, h[0] = net(torch.from_numpy(x).to(dev)[:, None], h[0])
        mv = (lm[:, 0] > 0).cpu().numpy()
        v = lv[:, 0].double().cpu().numpy()
        pos = lp[:, 0].double().cpu().numpy()
        lk = (ll[:, 0] > 0).cpu().numpy() if ll is not None else np.zeros(B, dtype=bool)
        return mv, v, pos, lk

    res = run_bench_still(arm, policy)
    res.update(arm=arm, seed=seed, tag=tag)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"{arm}{tag}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[vision_still {arm}{tag} s{seed}] V1m={res['V1_err_moving_px']} V1s={res['V1_err_after_stop_px']} "
          f"V2={res['V2_hit_within_2s_pct']}% V2s={res['V2s_hit_within_2s_pct']}% "
          f"V3={res['V3_quiet_pct']}% looks/2s={res['VS3_looks_per_2s_quiet']}", flush=True)
    return res


# ------------------------------------------------------------------------------------ selftest
def selftest(dev):
    print("=== vision_still selftest ===", flush=True)
    # 1. Still screen with no look -> 0 events
    w = vs.World(np.random.default_rng(1))
    w.wins = [[4, 4, 10, 10, 0.2]]  # dark window
    w.target = np.array([18.0, 18.0])  # black 4x4 target
    w.pos = np.array([2.0, 2.0])
    f = w.render()[None]
    ret = LookRetina(1)
    ret.reset(0, f[0])
    on0, off0 = ret.step(f, np.array([False]))
    assert on0.sum() == 0 and off0.sum() == 0, "still screen emitted events!"
    # 2. Look shift fires target edges > 8, strictly > dark window edges
    ret.shift_ref(0, 1, 0)
    on1, off1 = ret.step(f, np.array([True]))
    tgt_pulses = float(max(on1[0, 18:22, 18:22].max(), off1[0, 18:22, 18:22].max()))
    win_pulses = float(max(on1[0, 4:14, 4:14].max(), off1[0, 4:14, 4:14].max()))
    print(f"  [check 1-2] still=0  look tgt_max={tgt_pulses:.0f} > win_max={win_pulses:.0f}", flush=True)
    assert tgt_pulses > 8 and tgt_pulses > win_pulses

    # 3. Teacher closed-loop on bench (smaller B=40 for quick check)
    since_ev = [None]

    def teacher_pol(frames, on, off, fresh, worlds, t):
        B = len(worlds)
        if since_ev[0] is None:
            since_ev[0] = np.zeros(B, dtype=np.int32)
        ev_any = (on + off).sum((1, 2)) > 0
        since_ev[0] = np.where(ev_any, 0, since_ev[0] + 1)
        mv = np.zeros(B, dtype=bool)
        v = np.zeros((B, 2))
        pos = np.zeros((B, 2))
        lk = np.zeros(B, dtype=bool)
        for b, wb in enumerate(worlds):
            m, vb = wb.teacher()
            mv[b], v[b], pos[b] = bool(m), vb, wb.pos
            if t < 3 or (since_ev[0][b] >= 100 and wb.target is None):
                lk[b] = True
                since_ev[0][b] = 0
        return mv, v, pos, lk

    tr = run_bench_still("LKL", teacher_pol, B=40, T=600, seed=1)
    print(f"  [check 3] teacher: V2={tr['V2_hit_within_2s_pct']}% V2s={tr['V2s_hit_within_2s_pct']}% "
          f"V3={tr['V3_quiet_pct']}% looks/2s={tr['VS3_looks_per_2s_quiet']}", flush=True)
    assert tr["V2_hit_within_2s_pct"] >= 99.0 and tr["V2s_hit_within_2s_pct"] >= 99.0
    assert tr["V3_quiet_pct"] == 100.0 and tr["VS3_looks_per_2s_quiet"] <= 1.0

    # 4. All 3 arms parity + finite 2-step train
    for arm in ("LK", "LKL", "FL"):
        net = StillVisionNet(arm, 1).to(dev)
        pr = StillPractice(arm, 4, 1)
        X, mv, vel, pos, lk, _ = pr.window(16, 1.0)
        Xt = torch.from_numpy(X).to(dev)
        with torch.no_grad():
            lm_w, lv_w, lp_w, ll_w, _ = net(Xt)
            h = None
            lms = []
            for t in range(16):
                lm_t, _, _, _, h = net(Xt[:, t:t + 1], h)
                lms.append(lm_t)
            diff = float((lm_w - torch.cat(lms, 1)).abs().max())
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(2):
            lm, lv, lp, ll, _ = net(Xt)
            loss = F.binary_cross_entropy_with_logits(lm, torch.from_numpy(mv).to(dev))
            loss = loss + ((lv - torch.from_numpy(vel).to(dev)) ** 2).mean() + ((lp - torch.from_numpy(pos).to(dev)) ** 2).mean()
            if ll is not None:
                loss = loss + F.binary_cross_entropy_with_logits(ll, torch.from_numpy(lk).to(dev))
            assert torch.isfinite(loss)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"  [check 4] {arm:3s}: trainable={vs.trainable(net):,}  step_parity={diff:.2e}  loss={float(loss):.4f}", flush=True)
        assert diff < 1e-5
    print("ALL PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "train", "test", "all"])
    ap.add_argument("--arm", choices=["LK", "LKL", "FL"], default="LKL")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gpu-mem-gb", type=float, default=2.0)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        selftest(dev)
    elif o.cmd == "train":
        train(o.arm, o.seed, dev, updates=o.updates, tag=o.tag)
    elif o.cmd == "test":
        eval_arm(o.arm, o.seed, dev, tag=o.tag)
    else:
        train(o.arm, o.seed, dev, updates=o.updates, tag=o.tag)
        eval_arm(o.arm, o.seed, dev, tag=o.tag)


if __name__ == "__main__":
    main()
