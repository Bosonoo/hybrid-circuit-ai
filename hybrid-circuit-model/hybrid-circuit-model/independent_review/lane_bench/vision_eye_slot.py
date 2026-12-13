"""V9f: the eye with a "where" map and a one-slot target memory (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9f_target_slot.txt (1:38 pm; NOTE 2 declares
the revision made after selftest 3 failed, see slot_diag.py and slot_diag2.py).

1. The "where" front end (V9e's convolution, about 750 weights) is trained alone on V9e's labels over V9d's practice
   driven by the teacher (400 updates of 16 streams x 128 ticks, learning rate 3e-3), then frozen. Revision: a target
   tick whose target lies within TRAIL_PX of the pointer's last TRAIL positions is left out of its loss, since its
   pulses may be the pointer's own.
2. The slot, kept by the pet for each stream: each tick the front end gives s (the chance a target is showing) and the
   place it points to; if s > S_ON (0.9) and that place is more than TRAIL_PX from the pointer's last TRAIL positions,
   the slot is set there. It empties when the pointer comes within 4 px of it, after 150 ticks without that, and at
   power-on. Three lanes: full (0/1), and full x (slot - pointer) in x and y, in the hand sense's units.
3. PFRg = V9r's networks with the three lanes added (weights at zero), fine-tuned with V9d's practice for 1,000 updates
   at learning rate 3e-4 on Y8's cosine schedule, the network's share of driving rising to 0.8 over 200 updates.
Tests: V9d's bench (W, W2 at E50; no blink at E50; W at LAT1) on V9's fresh streams.

usage (from lane_bench/):
  python -I -B -u vision_eye_slot.py check
  python -I -B -u vision_eye_slot.py front --seed 1 [--front-updates 400]
  python -I -B -u vision_eye_slot.py train --seed 1 [--updates 1000]
  python -I -B -u vision_eye_slot.py test --seed 1
  python -I -B -u vision_eye_slot.py digest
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402
import vision_eye_rates as vr  # noqa: E402  (adds the PFR arm)
import vision_eye_wakeblink as vw  # noqa: E402  (V9d's practice, blink and bench)
import vision_eye_where as vx  # noqa: E402  (V9e's labels and loss)

OUT = HERE / "results" / "eye_slot"
P, D, TS = ve.P, ve.D, ve.TS
P2 = P * P
N_PFR = ve.n_inputs("PFR")
S_ON = 0.9                                      # revision (NOTE 2); was 0.5
TRAIL, TRAIL_PX = 8, 10.0                       # the pointer's last 8 positions; no slot setting within 10 px of them
NEAR_PX = 6.0                                   # a slot setting "on a target": within 6 px of its centre
LATE = 8                                        # slot_quality() looks at the slot 8 ticks after a blink or new target
CLEAR_PX = 4.0
TIMEOUT = 150
UNIT = 2.0 / ve.S                               # one pixel in the hand sense's units
RAMP = 200
LR = 3e-4
TESTS = vw.TESTS
FRONT = None                                    # the frozen front end in use
STATS = None                                    # filled by slot_lanes() when the selftest asks
HOOK = None                                     # called by inputs() every tick when slot_quality() measures
LAST_BLINK = {"mask": None}                     # which streams blinked this tick (for slot_quality())
_n_inputs, _inputs = ve.n_inputs, ve.inputs
_label, _blink = vx.target_label, vw.blink


def keep_trail(worlds):
    """The pet's memory of where its own pointer has been: its last TRAIL positions, emptied at power-on."""
    for w in worlds:
        if w.ticks == 0 or not hasattr(w, "trail"):
            w.trail = []
        w.trail.append(w.pos.copy())
        if len(w.trail) > TRAIL:
            del w.trail[0]


def trail_px(w, pt):
    """Distance in pixels from pt (pixels) to the nearest of the pointer's last TRAIL positions."""
    return min(float(np.linalg.norm(np.asarray(pt) - p)) for p in w.trail)


def label_trail(w, tot_b):
    """V9e's answer for the front end, except that a target tick whose target lies within TRAIL_PX of the pointer's last
    TRAIL positions is left out of the loss (-100): its pulses may be the pointer's own (revision, NOTE 2)."""
    y = _label(w, tot_b)
    if 0 <= y < P2 and trail_px(w, w.centre()) <= TRAIL_PX:
        return -100
    return y


def blink_rec(retina, frames, which):
    LAST_BLINK["mask"] = np.array(which, dtype=bool).copy()
    return _blink(retina, frames, which)


vx.target_label = label_trail
vw.blink = blink_rec


def spot_px(x, y):
    """The front end's place (hand sense units) in pixels."""
    return (np.array([x, y], dtype=np.float64) + 1.0) * (ve.S / 2.0)


def sets_slot(s, spot, w):
    """The slot's rule: a confident call (s > S_ON) at a place more than TRAIL_PX from the pointer's recent trail."""
    return s > S_ON and trail_px(w, spot) > TRAIL_PX


class Front(nn.Module):
    """V9e's front end alone: a score for every periphery block, plus one for 'no target here'."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(1000 + seed)
        self.conv = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(8, 1, 1))
        self.nothing = nn.Parameter(torch.zeros(()))
        g = (torch.arange(P, dtype=torch.float32) + 0.5) / P * 2.0 - 1.0
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("gx", gx.reshape(-1), persistent=False)
        self.register_buffer("gy", gy.reshape(-1), persistent=False)

    def logits(self, maps):
        """maps (N, 2, P, P) -> (N, P2 + 1)."""
        bl = self.conv(maps).reshape(maps.shape[0], P2)
        return torch.cat([bl, self.nothing.expand(maps.shape[0], 1)], -1)

    @torch.no_grad()
    def read(self, maps):
        p = torch.softmax(self.logits(maps), -1)[:, :P2]
        s = p.sum(-1)
        x = (p * self.gx).sum(-1) / s.clamp(min=1e-9)
        y = (p * self.gy).sum(-1) / s.clamp(min=1e-9)
        return s.cpu().numpy(), x.cpu().numpy(), y.cpu().numpy()


def front_path(seed):
    return ve.WORK / f"slot_front_s{seed}.pt"


def slot_lanes(on, off, worlds):
    """Update each stream's slot from the front end and give its three lanes."""
    B = len(worlds)
    dev = FRONT.nothing.device
    maps = torch.from_numpy(np.stack([on, off], 1).astype(np.float32)).to(dev)
    s, x, y = FRONT.read(maps)
    s = np.where((on + off).reshape(B, -1).sum(1) > 0, s, 0.0)    # no pulses: nothing new to see
    out = np.zeros((B, 3), dtype=np.float32)
    for b, w in enumerate(worlds):
        if w.ticks == 0 or not hasattr(w, "slot"):
            w.slot, w.slot_age = None, 0
        hand = w.pos / (ve.S / 2.0) - 1.0
        if sets_slot(float(s[b]), spot_px(x[b], y[b]), w):
            w.slot, w.slot_age = np.array([x[b], y[b]], dtype=np.float64), 0
        if w.slot is not None:
            w.slot_age += 1
            if float(np.linalg.norm(hand - w.slot)) / UNIT <= CLEAR_PX or w.slot_age > TIMEOUT:
                w.slot = None
        if w.slot is not None:
            out[b] = [1.0, w.slot[0] - hand[0], w.slot[1] - hand[1]]
        if STATS is not None:
            STATS["lanes"].append((out[b].copy(), None if w.slot is None else w.slot.copy(), hand.copy()))
    return out


def slot_quality(front, dev, windows=4, T=256, practice_seed=703):
    """The slot's rule (sets_slot, emptied as in slot_lanes) with this front end, in V9d's practice driven by the teacher
    (32 streams, every window starting at power-on): how many settings land within NEAR_PX of the target on screen
    (precision), how many of the targets that showed themselves more than TRAIL_PX from the pointer's trail set it so
    (recall), and what the slot holds LATE ticks after each wake-up blink with a power-on target, random blink with a
    target, and new target (near it / something else / empty)."""
    global HOOK
    B = 32
    pr = vx.PracticeW(B, practice_seed, arm="PFR")
    slot = [None] * B
    q = dict(sets=0, good=0, found=set(), findable=set(), useful=0, far=0, wrong=0, ticks=0)
    cases = {k: dict(near=0, wrong=0, empty=0) for k in ("wake", "blink", "onset")}
    pending = [[] for _ in range(B)]
    seen = [set() for _ in range(B)]

    def hook(on, off, worlds):
        maps = torch.from_numpy(np.stack([on, off], 1).astype(np.float32)).to(front.nothing.device)
        s, x, y = front.read(maps)
        pulses = (on + off).reshape(B, -1).sum(1) > 0
        mask = LAST_BLINK["mask"] if LAST_BLINK["mask"] is not None else np.zeros(B, dtype=bool)
        for b, w in enumerate(worlds):
            q["ticks"] += 1
            if w.ticks == 0:
                slot[b], pending[b], seen[b] = None, [], set()
            key = tc = None
            if w.target is not None:
                key, tc = (b, int(w.target[0]), int(w.target[1])), w.centre()
                ax, ay = int(w.target[0]), int(w.target[1])
                lit = (on + off)[b][ay // D:(ay + TS - 1) // D + 1, ax // D:(ax + TS - 1) // D + 1].sum() > 0
                far_t = trail_px(w, tc) > TRAIL_PX
                if lit and far_t:
                    q["findable"].add(key)
                rt = pr.reset_targets.get(int(b))
                pon = rt is not None and rt[0] is not None and np.array_equal(np.asarray(rt[0]), w.target)
                if mask[b] and far_t:
                    pending[b].append(("wake" if (pon and pr.wake[b] == w.ticks) else "blink", w.ticks + LATE, key))
                if key not in seen[b]:
                    seen[b].add(key)
                    if not pon and far_t:
                        pending[b].append(("onset", w.ticks + LATE, key))
            sp = spot_px(x[b], y[b])
            if pulses[b] and sets_slot(float(s[b]), sp, w):
                q["sets"] += 1
                if tc is not None and float(np.linalg.norm(sp - tc)) <= NEAR_PX:
                    q["good"] += 1
                    q["found"].add(key)
                slot[b] = [sp, 0]
            if slot[b] is not None:
                slot[b][1] += 1
                if float(np.linalg.norm(w.pos - slot[b][0])) <= CLEAR_PX or slot[b][1] > TIMEOUT:
                    slot[b] = None
            near = slot[b] is not None and tc is not None and float(np.linalg.norm(slot[b][0] - tc)) <= NEAR_PX
            if tc is not None and float(np.linalg.norm(tc - w.pos)) > TRAIL_PX:
                q["far"] += 1
                q["useful"] += int(near)
            q["wrong"] += int(slot[b] is not None and not near)
            keep = []
            for kind, due, k in pending[b]:
                if w.ticks < due:
                    keep.append((kind, due, k))
                elif slot[b] is None:
                    cases[kind]["empty"] += 1
                elif key == k and near:
                    cases[kind]["near"] += 1
                else:
                    cases[kind]["wrong"] += 1
            pending[b] = keep

    HOOK = hook
    try:
        for _ in range(windows):
            pr.window(T, 1.0)
    finally:
        HOOK = None
    res = dict(settings=q["sets"], precision_pct=round(100 * q["good"] / max(q["sets"], 1), 1),
               findable=len(q["findable"]),
               recall_pct=round(100 * len(q["found"] & q["findable"]) / max(len(q["findable"]), 1), 1),
               useful_pct=round(100 * q["useful"] / max(q["far"], 1), 1),
               wrong_pct=round(100 * q["wrong"] / max(q["ticks"], 1), 2), cases=cases)
    for k, c in cases.items():
        res[f"{k}_near"], res[f"{k}_cases"] = c["near"], c["near"] + c["wrong"] + c["empty"]
    return res


def say_quality(q):
    return (f"settings {q['settings']}, {q['precision_pct']}% on a target; {q['recall_pct']}% of {q['findable']} targets "
            f"found; 8 ticks after a wake-up blink the slot holds the power-on target in {q['wake_near']} of "
            f"{q['wake_cases']}, after a random blink {q['blink_near']} of {q['blink_cases']}, after a new target "
            f"{q['onset_near']} of {q['onset_cases']}; slot wrong on {q['wrong_pct']}% of stream-ticks")


def n_inputs(arm):
    return _n_inputs("PFR") + 3 if arm == "PFRg" else _n_inputs(arm)


def inputs(arm, frames, on, off, worlds):
    keep_trail(worlds)
    if HOOK is not None:
        HOOK(on, off, worlds)
    if arm == "PFRg":
        return np.concatenate([_inputs("PFR", frames, on, off, worlds), slot_lanes(on, off, worlds)], 1).astype(
            np.float32)
    return _inputs(arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs
ve.ARMS = tuple(ve.ARMS) + ("PFRg",)


# ------------------------------------------------------------------------------------ step 1: the front end
def train_front(seed, dev, updates=400, B=16, T=128, lr=3e-3, practice_seed=None):
    front = Front(seed).to(dev)
    opt = torch.optim.Adam(front.parameters(), lr=lr)
    pr = vx.PracticeW(B, practice_seed if practice_seed is not None else 700 + seed, arm="PFR")
    t0 = time.perf_counter()
    for u in range(updates):
        X, mv, vel, gz, reset, Y = pr.window(T, vw.POWER_P if u else 1.0)
        maps = torch.from_numpy(X[..., :2 * P2].reshape(-1, 2, P, P)).to(dev)
        aux, acc, n_t = vx.aux_loss(front.logits(maps), torch.from_numpy(Y).to(dev))
        opt.zero_grad(set_to_none=True)
        aux.backward()
        opt.step()
    accs, ns = 0.0, 0
    with torch.no_grad():
        for _ in range(4):
            X, mv, vel, gz, reset, Y = pr.window(T, vw.POWER_P)
            maps = torch.from_numpy(X[..., :2 * P2].reshape(-1, 2, P, P)).to(dev)
            aux, acc, n_t = vx.aux_loss(front.logits(maps), torch.from_numpy(Y).to(dev))
            if n_t:
                accs += acc * n_t
                ns += n_t
    return front, accs / max(ns, 1), ns, round(time.perf_counter() - t0, 1)


def front(seed, dev, updates=400):
    f, acc, ns, secs = train_front(seed, dev, updates=updates)
    q = slot_quality(f.eval(), dev)
    torch.save(dict(model=f.state_dict(), seed=seed, near_pct=round(100 * acc, 2), target_ticks=ns, slot=q),
               front_path(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"front_s{seed}.json").write_text(json.dumps(dict(
        seed=seed, updates=updates, streams=16, ticks=128, lr=3e-3, labels="V9e's, less target ticks near the pointer's trail",
        trail=TRAIL, trail_px=TRAIL_PX, s_on=S_ON, near_pct=round(100 * acc, 2), target_ticks=ns, seconds=secs, slot=q),
        indent=1))
    print(f"{time.strftime('%H:%M:%S')} front end s{seed}: best block within one block of the target on "
          f"{100 * acc:.1f}% of {ns} target ticks of 4 fresh windows ({secs:.0f} s); the slot with it: {say_quality(q)}",
          flush=True)


def load_front(seed, dev):
    global FRONT
    f = Front(seed).to(dev)
    f.load_state_dict(torch.load(front_path(seed), map_location=dev, weights_only=False)["model"])
    FRONT = f.eval()
    return FRONT


# ------------------------------------------------------------------------------------ step 3: the network
def from_pfr(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    sd = dict(saved["model"])
    w = sd["gru.weight_ih_l0"]
    sd["gru.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], 3, dtype=w.dtype, device=w.device)], 1)
    net = ve.EyeNet("PFRg", seed).to(dev)
    net.load_state_dict(sd)
    return net


def train(seed, dev, updates=1000, B=32, T=512, p_net_max=0.8):
    load_front(seed, dev)
    torch.manual_seed(seed)
    net = from_pfr(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    pr = vw.PracticeD(B, 800 + seed, arm="PFRg")
    h = torch.zeros(1, B, ve.H, device=dev)
    print(f"eye PFRg s{seed}: from PFR s{seed}, {ve.trainable(net):,} trainable, {ve.n_inputs('PFRg'):,} lanes in "
          f"(3 from the slot); {updates} updates of {B} streams x {T} ticks, the network driving up to {p_net_max:.0%} by "
          f"update {RAMP}; V9d's practice", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(p_net_max, p_net_max * u / RAMP)
        X, mv, vel, gz, reset = pr.window(T, vw.POWER_P if u else 1.0, net, h, p_net)
        full = float(X[..., -3].mean())
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = LR * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_gaze, lm, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(((lm > 0).float() == mv).float().mean()), full])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            move_right_pct=round(100 * float(a[2]), 2), slot_full_share=round(float(a[3]), 4)))
            print(f"{time.strftime('%H:%M:%S')} PFRg s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  slot full on {100 * a[3]:.1f}% of ticks  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFRg", seed=seed, log=log), ve.ckpt_path("PFRg", seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFRg_s{seed}.json").write_text(json.dumps(dict(
        arm="PFRg", init="PFR", seed=seed, updates=updates, streams=B, ticks=T, lr=LR, ramp=RAMP, s_on=S_ON,
        clear_px=CLEAR_PX, timeout=TIMEOUT, powerons=pr.powerons, poweron_targets=pr.poweron_targets,
        random_blinks=pr.blinks, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


def load(seed, dev):
    load_front(seed, dev)
    saved = torch.load(ve.ckpt_path("PFRg", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFRg", seed).to(dev)
    net.load_state_dict(saved["model"])
    return net.eval()


def test(seed, dev):
    net = load(seed, dev)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for mode, cond in TESTS:
        t0 = time.perf_counter()
        res = vw.run_bench(ev.logit_policy(net, dev, len(streams)), "PFRg", streams, mode, cond,
                           drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFRg", init="PFR", net_seed=seed, blink=mode, rule="R0", cond=cond,
                   bench_seeds=list(ev.TEST_SEEDS), streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFRg_s{seed}_{mode}_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFRg s{seed} {mode} {cond}] V2s(wake) {res['V2s_wake_pct']} "
              f"({res['V2s_wake_targets']})  V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  V3 "
              f"{res['V3_quiet_pct']}  ({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9f, THE EYE WITH A 'WHERE' MAP AND A ONE-SLOT TARGET MEMORY (vision_eye_slot.py; pass_marks_v9f_target_slot.txt).",
         "PFRg = V9r's networks with three lanes from a one-slot target memory fed by a frozen 'where' front end, "
         "fine-tuned 1,000 updates with V9d's practice. V9's fresh streams (bench seeds 9-11, 600 a network), R0. W = "
         "wake-up blink at tick 25; W2 = and every 100 ticks; N = no blink. V2s(wake) = targets on screen at power-on "
         "hit within 2 s of the wake-up blink.",
         "net  blink cond | V2s(wake)% (targets) | V2%     stop px  ms     | V3%    (stretches)"]
    marks = dict(G1=[], G2=[], G3=[], G4=[])
    for s in ev.NETS:
        for mode, cond in TESTS:
            f = OUT / "test" / f"PFRg_s{s}_{mode}_{cond}.json"
            x = json.loads(f.read_text()) if f.exists() else None
            if x is None:
                L.append(f"{s}    {mode:5s} {cond:5s}| missing")
            else:
                L.append(f"{s}    {mode:5s} {cond:5s}| {x['V2s_wake_pct']!s:>8}   ({x['V2s_wake_targets']:3d})     | "
                         f"{x['V2_hit_within_2s_pct']!s:>6}  {x['stop_err_median_px']!s:>6}   {x['V2_median_ms']!s:>6} | "
                         f"{x['V3_quiet_pct']!s:>6} ({x['V3_stretches']})")
            g = lambda k: (x or {}).get(k)  # noqa: E731
            if (mode, cond) == ("W", "E50"):
                marks["G1"].append(g("V2s_wake_pct") is not None and g("V2s_wake_pct") >= 80.0)
                marks["G2"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("stop_err_median_px") is not None and g("stop_err_median_px") <= 1.0)
                marks["G3"].append(g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
            if (mode, cond) == ("W2", "E50"):
                marks["G4"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
    for k, name, pred in (("G1", "G1 (finds what is already there): W E50 V2s(wake) >= 80%", 60),
                          ("G2", "G2 (new targets unharmed): W E50 V2 >= 90% and stop <= 1.0 px", 80),
                          ("G3", "G3 (keeps still): W E50 V3 >= 85%", 65),
                          ("G4", "G4 (blinks while busy do no harm): W2 E50 V2 >= 90% and V3 >= 85%", 50)):
        m = marks[k]
        L.append(f"{name}: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {pred}%)")
    for s in ev.NETS:
        f = OUT / "train" / f"front_s{s}.json"
        if f.exists():
            fr = json.loads(f.read_text())
            L.append(f"seed {s} front end: within one block of the target on {fr['near_pct']}% of {fr['target_ticks']} "
                     f"target ticks of fresh windows ({fr['seconds']:.0f} s); the slot with it (teacher driving, "
                     f"s > {fr['s_on']}): {say_quality(fr['slot'])}")
        f = OUT / "train" / f"PFRg_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = tr["log"]
            L.append(f"seed {s} fine-tune: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {lg[0]['move_loss']} at update 100 -> {lg[-1]['move_loss']} at {lg[-1]['update']}; slot full "
                     f"on {100 * lg[-1]['slot_full_share']:.1f}% of ticks (last 100 updates)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    global STATS
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. slot lanes at zero = V9r's network
    pfr = ev.load_net("PFR", 1, dev).double()
    net = from_pfr(1, dev).double().eval()
    x = torch.rand(2, 5, N_PFR + 3, device=dev, dtype=torch.float64) * 2 - 0.5
    with torch.no_grad():
        m1, v1, _, _ = pfr(x[..., :N_PFR])
        m2, v2, _, _ = net(x)
    diff = max(float((m1 - m2).abs().max()), float((v1 - v2).abs().max()))
    say("1. with the slot lanes' weights at zero: V9r's outputs (float64)", diff < 1e-9, f"(largest difference {diff:.2e})")
    # 2. the real run's front end of seed 1 (trained in the first step)
    saved = torch.load(front_path(1), map_location=dev, weights_only=False)
    say("2. the run's front end s1 (400 updates): within one block of the target on half the target ticks",
        saved["near_pct"] >= 50.0, f"({saved['near_pct']}% of {saved['target_ticks']} target ticks of 4 fresh windows)")
    # 3. the slot in teacher-driven practice, with that front end
    f = load_front(1, dev)
    q = slot_quality(f, dev)
    say("3. the slot: its settings land on targets, and targets set it", q["precision_pct"] >= 80.0 and
        q["recall_pct"] >= 80.0, f"({say_quality(q)})")
    # 4. power-on empties the slot; the lanes are full x (slot - pointer); no setting next to the pointer's trail
    STATS = dict(lanes=[])
    pr = vx.PracticeW(8, 705, arm="PFRg")
    pr.window(128, 1.0)
    lanes_ok, n_full = True, 0
    for lane, slot, hand in STATS["lanes"]:
        want = np.zeros(3, dtype=np.float32) if slot is None else np.array([1.0, slot[0] - hand[0], slot[1] - hand[1]],
                                                                           dtype=np.float32)
        lanes_ok = lanes_ok and bool(np.allclose(lane, want, atol=1e-6))
        n_full += int(slot is not None)
    n_lanes = len(STATS["lanes"])
    STATS = None
    w = pr.worlds[0]
    w.slot, w.slot_age = np.array([0.1, 0.2]), 5
    w.power_on()
    keep_trail([w])
    lane = slot_lanes(np.zeros((1, P, P), np.float32), np.zeros((1, P, P), np.float32), [w])
    empty_ok = w.slot is None and not lane.any()
    read = FRONT.read
    one = np.zeros((1, P, P), np.float32)
    one[0, 0, 0] = 1.0
    hand = w.pos / (ve.S / 2.0) - 1.0
    away = np.clip(hand + np.where(hand > 0, -1.0, 1.0) * 40 * UNIT, -0.95, 0.95)
    try:
        FRONT.read = lambda maps: (np.array([1.0]), np.array([hand[0] + 3 * UNIT]), np.array([hand[1]]))
        keep_trail([w])
        slot_lanes(one, one * 0, [w])
        near_ok = w.slot is None
        FRONT.read = lambda maps: (np.array([1.0]), np.array([away[0]]), np.array([away[1]]))
        keep_trail([w])
        lane2 = slot_lanes(one, one * 0, [w])
        far_ok = w.slot is not None and np.allclose(lane2[0], [1.0, away[0] - hand[0], away[1] - hand[1]], atol=1e-5)
    finally:
        FRONT.read = read
    say("4. power-on empties the slot; the lanes are full x (slot - pointer); a confident call 3 px from the pointer "
        "leaves the slot empty, one 40 px away sets it", empty_ok and lanes_ok and near_ok and far_ok,
        f"(power-on emptied it: {empty_ok}; {n_lanes} lanes checked: {lanes_ok}, {n_full} of them full; the call "
        f"3 px from the pointer ignored: {near_ok}; the call 40 px away set it: {far_ok})")
    # 5. a few updates, and V9d's bench
    net = from_pfr(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    pr = vw.PracticeD(8, 704, arm="PFRg")
    h = torch.zeros(1, 8, ve.H, device=dev)
    losses = []
    for u in range(4):
        X, mv, vel, gz, reset = pr.window(128, 1.0 if u == 0 else vw.POWER_P, net, h, 0.5)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    res = vw.run_bench(ev.logit_policy(net.eval(), dev, 8), "PFRg", [(9, b) for b in range(8)], "W", T=200, drop_seed=5)
    say("5. 4 updates with a finite loss; V9d's bench runs with the new network", all(math.isfinite(v) for v in losses),
        f"(losses {[round(v, 3) for v in losses]}; 8 x 200 ticks: V2 {res['V2_hit_within_2s_pct']}, V2s(wake) "
        f"{res['V2s_wake_pct']} of {res['V2s_wake_targets']})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "front", "train", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--front-updates", type=int, default=400)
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFRg seed {o.seed} on {dev}", flush=True)
    if o.cmd == "front":
        front(o.seed, dev, o.front_updates)
    elif o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
