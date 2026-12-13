"""V9r: Y8's eye practised at real screen rates (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9r_screen_rates.txt (3:03 am).

PFR = Y8's PF plus one input lane, the age of the frame the pet sees (ticks since it was drawn, / 2). Fine-tuned from
Y8's PF networks (the new lane's weights start at zero): 1,000 updates of Y8's practice with the network driving 80%
of streams from the start, learning rate 3e-4 on Y8's cosine schedule, and in every window each stream draws its own
screen timing (late by 0, 1 or 2 ticks; a new frame every 1, 2 or 4 ticks; a fifth of frames lost or none).
Tests: V9's conditions on V9's fresh streams (vision_eye_eval.py's bench, with the age lane added).

usage (from lane_bench/):
  python -I -B -u vision_eye_rates.py check
  python -I -B -u vision_eye_rates.py train --seed 1 [--updates 1000]
  python -I -B -u vision_eye_rates.py test --seed 1
  python -I -B -u vision_eye_rates.py digest
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402

OUT = HERE / "results" / "eye_rates"
_n_inputs, _inputs = ve.n_inputs, ve.inputs
LATE = ((0, 1, 2), (0.5, 0.35, 0.15))
EVERY = ((1, 2, 4), (0.6, 0.3, 0.1))
DROP = ((0.0, 0.2), (0.7, 0.3))


def n_inputs(arm):
    return _n_inputs("PF") + 1 if arm == "PFR" else _n_inputs(arm)


def inputs(arm, frames, on, off, worlds):
    if arm == "PFR":
        age = np.array([[getattr(w, "frame_age", 0) / 2.0] for w in worlds], dtype=np.float32)
        return np.concatenate([_inputs("PF", frames, on, off, worlds), age], 1).astype(np.float32)
    return _inputs(arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs
ve.ARMS = tuple(ve.ARMS) + ("PFR",)
ve.OUT = OUT


# ------------------------------------------------------------------------------------ mixed screen timing (practice)
class MixedFrames:
    """Per stream: late by d ticks, a new frame every k ticks (with a phase), a share of frames lost."""

    def __init__(self, B, rng):
        self.B, self.rng, self.t = B, rng, 0
        self.d = np.zeros(B, dtype=np.int64)
        self.k = np.ones(B, dtype=np.int64)
        self.ph = np.zeros(B, dtype=np.int64)
        self.drop = np.zeros(B)
        self.hist = [[] for _ in range(B)]
        self.shown = [None] * B
        self.shown_t = np.zeros(B, dtype=np.int64)
        self.draw(np.arange(B))

    def draw(self, idx):
        r = self.rng
        for b in idx:
            self.d[b] = r.choice(LATE[0], p=LATE[1])
            self.k[b] = r.choice(EVERY[0], p=EVERY[1])
            self.ph[b] = r.integers(0, self.k[b])
            self.drop[b] = r.choice(DROP[0], p=DROP[1])

    def reset(self, b):
        self.hist[b], self.shown[b] = [], None

    def __call__(self, now):
        t = self.t
        self.t += 1
        out = np.empty_like(now)
        age = np.zeros(self.B, dtype=np.int64)
        lost = self.rng.random(self.B)
        for b in range(self.B):
            h = (self.hist[b] + [(t, now[b])])[-3:]
            self.hist[b] = h
            ct, cf = h[max(0, len(h) - 1 - int(self.d[b]))]
            if self.shown[b] is None or ((t + self.ph[b]) % self.k[b] == 0 and lost[b] >= self.drop[b]):
                self.shown[b], self.shown_t[b] = cf, ct
            out[b] = self.shown[b]
            age[b] = t - self.shown_t[b]
        return out, age


class PracticeR(ve.Practice):
    """vision_eye.py's practice with each stream's screen timing drawn anew every window."""

    def __init__(self, B, seed, arm="PFR"):
        super().__init__(B, seed, arm)
        self.mix = MixedFrames(B, np.random.default_rng([seed, 41]))

    def window(self, T, reset_p, net=None, h=None, p_net=0.0):
        B = len(self.worlds)
        reset = self.rng.random(B) < reset_p
        drive = (self.rng.random(B) < p_net) if net is not None else np.zeros(B, dtype=bool)
        if drive.any():
            hg = h * torch.from_numpy(~reset).to(h.device).float()[None, :, None]
        for b in np.nonzero(reset)[0]:
            self.worlds[b].power_on()
            self.retina.reset(b, self.worlds[b].render())
            self.mix.reset(b)
        self.mix.draw(np.arange(B))
        X = np.zeros((B, T, ve.n_inputs(self.arm)), dtype=np.float32)
        mv = np.zeros((B, T), dtype=np.float32)
        vel = np.zeros((B, T, 2), dtype=np.float32)
        gz = np.zeros((B, T, 2), dtype=np.float32)
        nm = nv = None
        for t in range(T):
            frames, age = self.mix(np.stack([w.render() for w in self.worlds]))
            for b, w in enumerate(self.worlds):
                w.frame_age = int(age[b])
            on, off = self.retina(frames)
            X[:, t] = ve.inputs(self.arm, frames, on, off, self.worlds)
            if drive.any():
                with torch.no_grad():
                    lm, vv, gg, hg = net(torch.from_numpy(X[:, t]).to(hg.device)[:, None], hg)
                nm, nv = (lm[:, 0] > 0).cpu().numpy(), vv[:, 0].double().cpu().numpy()
            for b, w in enumerate(self.worlds):
                m, v = w.teacher()
                mv[b, t], vel[b, t] = m, v
                if drive[b]:
                    w.step(bool(nm[b]), nv[b], None, practice=False)
                else:
                    w.step(practice=True)
        return X, mv, vel, gz, reset


# ------------------------------------------------------------------------------------ networks
def pfr_from_pf(seed, dev):
    saved = torch.load(ve.ckpt_path("PF", seed), map_location=dev, weights_only=False)
    sd = dict(saved["model"])
    w = sd["gru.weight_ih_l0"]
    sd["gru.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], 1, dtype=w.dtype, device=w.device)], 1)
    net = ve.EyeNet("PFR", seed).to(dev)
    net.load_state_dict(sd)
    return net


def train(seed, dev, updates=1000, B=32, T=512, lr0=3e-4, reset_p=0.05, p_net=0.8):
    torch.manual_seed(seed)
    net = pfr_from_pf(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = PracticeR(B, 100 + seed)
    h = torch.zeros(1, B, ve.H, device=dev)
    print(f"eye PFR s{seed}: from PF s{seed}, {ve.trainable(net):,} trainable, {ve.n_inputs('PFR'):,} lanes in; "
          f"{updates} updates of {B} streams x {T} ticks, the network driving {p_net:.0%}", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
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
                            move_right_pct=round(100 * float(a[2]), 2)))
            print(f"{time.strftime('%H:%M:%S')} PFR s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  {(time.perf_counter() - t0) / (u + 1):.2f} s/update",
                  flush=True)
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFR", seed=seed, log=log), ve.ckpt_path("PFR", seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFR_s{seed}.json").write_text(json.dumps(dict(
        arm="PFR", seed=seed, trainable=ve.trainable(net), lanes_in=ve.n_inputs("PFR"), updates=updates, streams=B,
        ticks=T, lr=lr0, p_net=p_net, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


# ------------------------------------------------------------------------------------ the bench with the age lane
def bench_r(policy, arm, streams, rule="R0", cond="E50", T=ev.T_BENCH, drop_seed=0):
    """vision_eye_eval.bench, with each world told the age of the frame it sees before the policy is asked."""
    B = len(streams)
    worlds = [ve.World(np.random.default_rng([s, 99, b]), arm) for s, b in streams]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    see = ev.Frames(cond, np.random.default_rng([77, drop_seed]))
    see_t = ev.Frames(cond, np.random.default_rng([77, drop_seed]))     # the same draws, on frames holding the tick
    decide = ev.Rule(rule, B)
    targets, cur = [], [None] * B
    stretch = [ev._stretch(0, "power_on") if w.target is None else None for w in worlds]
    stretches = []
    last_ev = [("power_on", 0)] * B
    for b, w in enumerate(worlds):
        if w.target is not None:
            cur[b] = dict(t0=0, hit=None, power_on=True, start=w.pos.copy(), length=0.0, stop=[])
    for t in range(T):
        frames = see(np.stack([w.render() for w in worlds]))
        drawn = see_t(np.full((B, 1, 1), float(t)))[:, 0, 0]
        for b, w in enumerate(worlds):
            w.frame_age = int(round(t - float(drawn[b])))
        on, off = retina(frames)
        logit, v = policy(frames, on, off, worlds)
        mv = decide(logit)
        for b, w in enumerate(worlds):
            st = stretch[b]
            if st is not None:
                if mv[b] and st["quiet"]:
                    st.update(quiet=False, first=t - st["start"], after=last_ev[b][0], after_age=t - last_ev[b][1],
                              logit=float(logit[b]), bout=0, in_bout=True)
                if not st["quiet"] and st["in_bout"]:
                    if mv[b]:
                        st["bout"] += 1
                    else:
                        st["in_bout"] = False
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], None, practice=False)
            if st is not None:
                st["travel"] += float(np.linalg.norm(w.pos - before))
                if w.event == "distract":
                    st["distracts"] += 1
            c = cur[b]
            if c is not None:
                c["length"] += float(np.linalg.norm(w.pos - before))
                if w.event == "hit":
                    c["hit"] = t + 1 - c["t0"]
                    c["direct"] = float(np.linalg.norm(w.pos - c["start"])) / max(c["length"], 1e-6)
                if w.phase == "hold" and w.target is not None:
                    c["stop"].append(float(np.linalg.norm(w.centre() - w.pos)))
            if w.event == "target":
                if stretch[b] is not None:
                    stretches.append(stretch[b])
                    stretch[b] = None
                cur[b] = dict(t0=t + 1, hit=None, power_on=False, start=w.pos.copy(), length=0.0, stop=[])
            elif w.event in ("target_gone", "target_missed"):
                targets.append(cur[b])
                cur[b] = None
                stretch[b] = ev._stretch(t + 1, w.event)
            if w.event is not None:
                last_ev[b] = (w.event, t + 1)
    for b in range(B):
        if stretch[b] is not None and T - stretch[b]["start"] >= 50:
            stretches.append(stretch[b])
        if cur[b] is not None and (cur[b]["hit"] is not None or T - cur[b]["t0"] >= 100):
            targets.append(cur[b])

    def hits(ts):
        return [c for c in ts if c["hit"] is not None and c["hit"] <= 100]

    later = [c for c in targets if not c["power_on"]]
    first = [c for c in targets if c["power_on"]]
    times = [c["hit"] * 20 for c in hits(later)]
    direct = [c["direct"] for c in hits(later) if "direct" in c]
    stops = [float(np.mean(c["stop"])) for c in hits(later) if c["stop"]]
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    return dict(
        V2_hit_within_2s_pct=pct(len(hits(later)), len(later)), V2_targets=len(later),
        V2_median_ms=float(np.median(times)) if times else None, V2_directness=mean(direct),
        stop_err_median_px=round(float(np.median(stops)), 3) if stops else None, stop_err_mean_px=mean(stops),
        V2s_hit_within_2s_pct=pct(len(hits(first)), len(first)), V2s_targets=len(first),
        V3_quiet_pct=pct(sum(s["quiet"] for s in stretches), len(stretches)), V3_stretches=len(stretches),
        broken=sum(not s["quiet"] for s in stretches))


def test(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFR", seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for cond in ev.CONDS:
        t0 = time.perf_counter()
        res = bench_r(ev.logit_policy(net, dev, len(streams)), "PFR", streams, "R0", cond,
                      drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFR", net_seed=seed, rule="R0", cond=cond, bench_seeds=list(ev.TEST_SEEDS),
                   streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFR_s{seed}_R0_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFR s{seed} {cond}] V2 {res['V2_hit_within_2s_pct']}  stop "
              f"{res['stop_err_median_px']}  V3 {res['V3_quiet_pct']}  {res['V2_median_ms']} ms  ({res['run_seconds']} s)",
              flush=True)


def digest():
    L = ["V9r, THE EYE PRACTISED AT REAL SCREEN RATES (vision_eye_rates.py; pass_marks_v9r_screen_rates.txt).",
         "PFR = Y8's PF + the frame's age, fine-tuned 1,000 updates with mixed screen timing. Fresh streams (bench seeds "
         "9-11, 600 a network), move read as trained (R0). PF = the same network before fine-tuning (V9).",
         "cond    net | PFR: V2%   stop px  V3%    ms    | PF: V2%   stop px  V3%"]
    marks = {c: [] for c in ("E50", "LAT1", "LAT2", "E12")}
    for cond in ev.CONDS:
        for s in ev.NETS:
            f = OUT / "test" / f"PFR_s{s}_R0_{cond}.json"
            x = json.loads(f.read_text()) if f.exists() else None
            p = ev.load("test", "PF", s, "R0", cond, ev.OUT)
            if x is None:
                L.append(f"{cond:7s} {s}   | missing")
                if cond in marks:
                    marks[cond].append(False)
                continue
            L.append(f"{cond:7s} {s}   | {x['V2_hit_within_2s_pct']:6.2f}  {x['stop_err_median_px']!s:>6}   "
                     f"{x['V3_quiet_pct']:6.2f} {x['V2_median_ms']!s:>6} | "
                     + (f"{p['V2_hit_within_2s_pct']:6.2f}  {p['stop_err_median_px']!s:>6}   {p['V3_quiet_pct']:6.2f}"
                        if p else "missing"))
            if cond in marks:
                marks[cond].append(x["V2_hit_within_2s_pct"] is not None and x["V2_hit_within_2s_pct"] >= 90.0 and
                                   x["stop_err_median_px"] is not None and x["stop_err_median_px"] <= 1.0)
    for cond, name, p in (("E50", "R1 (no harm on time)", 85), ("LAT1", "R2 (a tick late)", 70),
                          ("LAT2", "R3 (two ticks late)", 45), ("E12", "R4 (12.5 frames a second)", 50)):
        m = marks[cond]
        L.append(f"{name}: V2 >= 90 and stop <= 1.0 px: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} "
                 f"(prediction {p}%)")
    for s in ev.NETS:
        f = OUT / "train" / f"PFR_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = tr["log"]
            L.append(f"seed {s} fine-tune: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {lg[0]['move_loss']} at update 100 -> {lg[-1]['move_loss']} at {lg[-1]['update']}")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. the bench with the age lane gives V9's numbers for PF (which ignores the age)
    pf = ev.load_net("PF", 1, dev)
    for cond in ("DROP20", "LAT1"):
        st = [(9, b) for b in range(20)]
        a = ev.bench(ev.logit_policy(pf, dev, 20), "PF", st, "R0", cond, T=300, drop_seed=5)
        b = bench_r(ev.logit_policy(pf, dev, 20), "PF", st, "R0", cond, T=300, drop_seed=5)
        say(f"1. bench with the age lane = V9's bench for PF, {cond} (20 streams x 300 ticks)",
            all(a[k] == b[k] for k in ev.STD_KEYS), json.dumps({k: (a[k], b[k]) for k in ev.STD_KEYS}))
    # 2. PFR with its new lane's weights at zero gives PF's outputs
    pfr = pfr_from_pf(1, dev).eval()
    x = torch.rand(4, 7, ve.n_inputs("PFR"), device=dev)
    with torch.no_grad():
        o1 = pf(x[..., :-1])
        o2 = pfr(x)
    diff = max(float((o1[0] - o2[0]).abs().max()), float((o1[1] - o2[1]).abs().max()))
    say("2. PFR from PF, new lane at zero: the same outputs", diff < 1e-5, f"(largest difference {diff:.2e})")
    # 3. the mixed timing: each stream sees the frame it should, with the right age
    mix = MixedFrames(6, np.random.default_rng(3))
    mix.d[:] = [0, 1, 2, 0, 0, 1]
    mix.k[:] = [1, 1, 1, 2, 4, 2]
    mix.ph[:] = 0
    mix.drop[:] = 0.0
    seen, ages = [], []
    for t in range(9):
        out, age = mix(np.full((6, 2, 2), float(t), dtype=np.float32))
        seen.append([int(v) for v in out[:, 0, 0]])
        ages.append([int(v) for v in age])
    want_seen = [[t, max(t - 1, 0), max(t - 2, 0), t - t % 2, t - t % 4, max((t - t % 2) - 1, 0)] for t in range(9)]
    want_age = [[t - s for s in row] for t, row in enumerate(want_seen)]
    say("3. mixed timing: late, repeated frames as set, with their ages", seen == want_seen and ages == want_age,
        f"(seen {seen[:5]}..., ages {ages[:5]}...)")
    mix = MixedFrames(400, np.random.default_rng(4))
    mix.d[:] = 0
    mix.k[:] = 1
    mix.drop[:] = 0.2
    stale = n = 0
    for t in range(200):
        out, age = mix(np.full((400, 1, 1), float(t), dtype=np.float32))
        if t:
            stale += int((age > 0).sum())
            n += 400
    say("3. mixed timing: a fifth of frames lost", 0.17 <= stale / n <= 0.23, f"(stale {stale / n:.3f})")
    # 4. a few updates of the fine-tune (finite loss)
    net = pfr_from_pf(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    pr = PracticeR(8, 101)
    h = torch.zeros(1, 8, ve.H, device=dev)
    losses = []
    t0 = time.perf_counter()
    for u in range(4):
        X, mv, vel, gz, reset = pr.window(128, 1.0 if u == 0 else 0.0, net, h, 0.8)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    ages_seen = sorted(set(np.round(X[..., -1].cpu().numpy().ravel() * 2).astype(int).tolist()))
    say("4. 4 updates of 8 x 128 ticks", all(math.isfinite(v) for v in losses),
        f"(losses {[round(v, 3) for v in losses]}, {time.perf_counter() - t0:.1f} s; frame ages seen {ages_seen})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        digest()
        return 0
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFR seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
