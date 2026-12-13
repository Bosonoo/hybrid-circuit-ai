"""V10d: drawing with a 'which way' front end and practice at turns (13-14 December 2026).
Marks and predictions, written before this script existed: pass_marks_v10d_which_way.txt.

V10c (vision_draw_c.py) starts strokes (94-98%) but hardly follows the path once the pen is down: its velocity points
along the path with a median cosine of only 0.15-0.25, so lines get drawn and curves and closed shapes do not. Like the
'where' map of V9f, a small front end makes the needed signal explicit:
1. WhichWay: a small convolution over the sharp eye (the 32 x 32 pixels around the pointer, about 7,700 weights) that
   says which way the path goes on from here (a direction), whether there is a path to follow here, and whether its end
   is near. Trained alone on the teacher's own strokes (600 updates of 16 streams x 64 ticks, learning rate 3e-3), then
   frozen. Labels: on ticks where the teacher traces with the pen down, the direction of its velocity; 'path here' on
   those ticks; 'end near' where 3 px or less of the path remain.
2. Four lanes for the drawing network: p, p x direction (x, y) and the end's chance, with p the chance of a path here.
3. V10c's networks with the four lanes added (weights at zero, so they start as V10c's), fine-tuned 1,000 updates at
   learning rate 3e-4 on Y8's cosine schedule, the network driving 80%, with practice at turns: lines are drawn as
   guides 4% of the time and each of the other six shapes 16%.
Tests: V10's bench on the staged display (200 streams of 30 s, bench seed 7, every shape equally often, as V10c) and
draw_diag.py's diagnosis.

usage (from lane_bench/):
  python -I -B -u vision_draw_d.py check
  python -I -B -u vision_draw_d.py front --seed 1
  python -I -B -u vision_draw_d.py train --seed 1 [--updates 1000]
  python -I -B -u vision_draw_d.py test --seed 1
  python -I -B -u vision_draw_d.py digest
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_draw as vd  # noqa: E402
import vision_draw_c as vc  # noqa: E402  (the staged display; press within 1.5 px)
import vision_eye as ve  # noqa: E402
import draw_diag as dd  # noqa: E402

OUT = HERE / "results" / "draw_d"
FV, P = ve.FV, ve.P
N_BASE = vd.N_IN
N_DIR = 4
EYE = slice(2 * P * P + 2, 2 * P * P + 2 + FV * FV)
SHAPE_P = np.array([0.04 if k == "line" else 0.16 for k in vd.SHAPES])
END_PX = 3.0
LR = 3e-4
DIR = None                                     # the frozen front end in use
_inputs = vd.inputs
_DrawNet = vd.DrawNet


class WhichWay(nn.Module):
    """A small convolution over the sharp eye: which way the path goes on (a unit vector), is there a path here, is its
    end near."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(2000 + seed)
        self.conv = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU())
        self.fc = nn.Linear(16 * (FV // 4) * (FV // 4), 4)

    def forward(self, eye):
        z = self.fc(self.conv(eye.reshape(-1, 1, FV, FV)).flatten(1))
        return F.normalize(z[:, :2], dim=1, eps=1e-6), z[:, 2], z[:, 3]

    @torch.no_grad()
    def lanes(self, eye):
        d, c, e = self.forward(eye)
        pc, pe = torch.sigmoid(c)[:, None], torch.sigmoid(e)[:, None]
        return torch.cat([pc, pc * d, pe], 1)


def front_path(seed):
    return ve.WORK / f"draw_d_front_s{seed}.pt"


def ckpt(seed):
    return ve.WORK / f"draw_d_s{seed}.pt"


class CurvyWorld(vc.StagedWorld):
    """The staged display with guides drawn more often as curves: lines 4%, each other shape 16%."""

    def _new_guide(self):
        r = self.rng
        self.kind = vd.SHAPES[int(r.choice(len(vd.SHAPES), p=SHAPE_P))]
        self.guide = vd.place(r, self.kind)
        self.phase, self.react, self.since, self.s_prog = "approach", int(r.integers(10, 16)), 0, 0.0


def inputs(frames, on, off, worlds):
    base = _inputs(frames, on, off, worlds)
    eye = torch.from_numpy(np.ascontiguousarray(base[:, EYE])).to(DIR.fc.weight.device)
    return np.concatenate([base, DIR.lanes(eye).cpu().numpy()], 1).astype(np.float32)


vd.inputs = inputs
vd.N_IN = N_BASE + N_DIR


# ------------------------------------------------------------------------------------ step 1: the front end
def labels(worlds):
    """Per stream: direction label (2), direction mask, 'path here', 'end near', from the teacher's own stroke."""
    B = len(worlds)
    d = np.zeros((B, 2), dtype=np.float32)
    dm = np.zeros(B, dtype=np.float32)
    here = np.zeros(B, dtype=np.float32)
    end = np.zeros(B, dtype=np.float32)
    for b, w in enumerate(worlds):
        if w.guide is not None and w.phase == "trace" and w.pen:
            here[b] = 1.0
            m, v, p = w.teacher()
            n = float(np.linalg.norm(v))
            if m and n > 1e-6:
                d[b], dm[b] = v / n, 1.0
            if w.guide.L - w.s_prog <= END_PX:
                end[b] = 1.0
    return d, dm, here, end


def front_batch(worlds, T):
    eyes, ds, dms, heres, ends = [], [], [], [], []
    for _ in range(T):
        frames = np.stack([w.render() for w in worlds])
        eyes.append(ve.fovea(frames, [w.pos for w in worlds]))
        d, dm, here, end = labels(worlds)
        ds.append(d), dms.append(dm), heres.append(here), ends.append(end)
        for w in worlds:
            w.step(practice=True)
    cat = lambda xs: np.concatenate(xs, 0)  # noqa: E731
    return cat(eyes), cat(ds), cat(dms), cat(heres), cat(ends)


def front_loss(front, batch, dev):
    eye, d, dm, here, end = (torch.from_numpy(a).to(dev) for a in batch)
    pd, pc, pe = front(eye)
    cos = (pd * d).sum(1)
    l_dir = ((1.0 - cos) * dm).sum() / dm.sum().clamp(min=1.0)
    l_here = F.binary_cross_entropy_with_logits(pc, here)
    m = here > 0
    l_end = F.binary_cross_entropy_with_logits(pe[m], end[m]) if m.any() else pc.sum() * 0.0
    return l_dir + l_here + l_end, cos, dm


def train_front(seed, dev, updates=600, B=16, T=64, lr=3e-3, world_seed=None):
    front = WhichWay(seed).to(dev)
    opt = torch.optim.Adam(front.parameters(), lr=lr)
    ws = world_seed if world_seed is not None else 500 + seed
    worlds = [CurvyWorld(np.random.default_rng([ws, b])) for b in range(B)]
    t0 = time.perf_counter()
    for u in range(updates):
        loss, _, _ = front_loss(front, front_batch(worlds, T), dev)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    cs = []
    with torch.no_grad():
        for _ in range(4):
            _, cos, dm = front_loss(front, front_batch(worlds, T), dev)
            cs += cos[dm > 0].cpu().tolist()
    return front.eval(), (float(np.median(cs)) if cs else float("nan")), len(cs), round(time.perf_counter() - t0, 1)


def front(seed, dev):
    f, med, n, secs = train_front(seed, dev)
    torch.save(dict(model=f.state_dict(), seed=seed, median_cos=round(med, 4), ticks=n), front_path(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"front_s{seed}.json").write_text(json.dumps(dict(seed=seed, updates=600, streams=16, ticks=64,
                                                                       lr=3e-3, median_cos=round(med, 4), trace_ticks=n,
                                                                       seconds=secs), indent=1))
    print(f"{time.strftime('%H:%M:%S')} WhichWay s{seed}: median cosine to the teacher's direction {med:.3f} on {n} trace "
          f"ticks of 4 fresh windows ({secs:.0f} s)", flush=True)


def load_front(seed, dev):
    global DIR
    f = WhichWay(seed).to(dev)
    f.load_state_dict(torch.load(front_path(seed), map_location=dev, weights_only=False)["model"])
    DIR = f.eval()
    return DIR


# ------------------------------------------------------------------------------------ step 3: the drawing network
def from_c(seed, dev):
    saved = torch.load(vc.ckpt(seed), map_location=dev, weights_only=False)
    sd = dict(saved["model"])
    w = sd["gru.weight_ih_l0"]
    sd["gru.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], N_DIR, dtype=w.dtype, device=w.device)], 1)
    net = vd.DrawNet(seed).to(dev)
    net.load_state_dict(sd)
    return net


def train(seed, dev, updates=1000, B=32, T=512, reset_p=0.05, p_net=0.8):
    load_front(seed, dev)
    torch.manual_seed(seed)
    net = from_c(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    vd.DrawWorld = CurvyWorld
    try:
        pr = vd.Practice(B, 70 + seed)
    finally:
        vd.DrawWorld = vc.StagedWorld
    h = torch.zeros(1, B, vd.H, device=dev)
    print(f"draw(d) s{seed}: from V10c s{seed}, {vd.trainable(net):,} trainable, {vd.N_IN:,} lanes in ({N_DIR} from "
          f"WhichWay); {updates} updates of {B} streams x {T} ticks, the network driving {p_net:.0%}, lr {LR}; lines "
          f"4% of guides", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        X, mv, vel, pn, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, pn = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pn))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = LR * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_pen, lm, lp, hn = vd.loss_of(net, X, mv, vel, pn, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(l_pen), float(((lm > 0).float() == mv).float().mean()),
                           float(((lp > 0).float() == pn).float().mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            pen_loss=round(float(a[2]), 4), move_right_pct=round(100 * float(a[3]), 2),
                            pen_right_pct=round(100 * float(a[4]), 2)))
            print(f"{time.strftime('%H:%M:%S')} draw(d) s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[3]:.2f}% right)  velocity {a[1]:.4f}  pen {a[2]:.4f} ({100 * a[4]:.2f}% right)  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), seed=seed, init="V10c", log=log), ckpt(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"draw_d_s{seed}.json").write_text(json.dumps(dict(
        seed=seed, init="V10c", trainable=vd.trainable(net), lanes_in=vd.N_IN, updates=updates, streams=B, ticks=T,
        lr=LR, p_net=p_net, shape_p=dict(zip(vd.SHAPES, SHAPE_P.tolist())), seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)


def test(seed, dev, B=200, T=1500):
    load_front(seed, dev)
    net = vd.DrawNet(seed).to(dev)
    net.load_state_dict(torch.load(ckpt(seed), map_location=dev, weights_only=False)["model"])
    net.eval()
    t0 = time.perf_counter()
    res = vd.run_bench(vd.net_policy(net, dev, B), B, T)
    res.update(seed=seed, trainable=vd.trainable(net), test_streams=B, test_seconds=T * 0.02,
               run_seconds=round(time.perf_counter() - t0, 1))
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"draw_d_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[draw(d) s{seed}] {json.dumps({k: v for k, v in res.items() if k != 'by_shape'})}", flush=True)
    vd.ckpt_path = ckpt
    d = dd.diag(seed, dev)
    (OUT / "test" / f"diag_s{seed}.json").write_text(json.dumps(d, indent=1))
    print(f"[draw(d) s{seed} diag] trace aim cosine {d.get('trace_cos_median')}, {d.get('trace_dist_median')} px off the "
          f"path", flush=True)


def digest():
    L = ["V10d, DRAWING WITH A 'WHICH WAY' FRONT END AND PRACTICE AT TURNS (vision_draw_d.py; "
         "pass_marks_v10d_which_way.txt). V10's bench on the staged display: 200 test streams of 30 s, bench seed 7, "
         "every shape equally often. V10c's numbers beside them.",
         "who        | strokes  started%  coverage  accuracy px  stray   start+finish%  quiet pen%  trace cos  curves cov"]
    curved = [k for k in vd.SHAPES if k != "line"]
    marks = {k: [] for k in ("D0", "D1", "D2", "D3", "T1", "T2")}
    for s in (1, 2, 3):
        for tag, base in (("V10c", HERE / "results" / "draw_c" / "test" / f"draw_c_s{s}.json"),
                          ("V10d", OUT / "test" / f"draw_d_s{s}.json")):
            dg = base.parent / f"diag_s{s}.json"
            if not base.exists():
                L.append(f"{tag} s{s}   | missing")
                if tag == "V10d":
                    for k in marks:
                        marks[k].append(False)
                continue
            r = json.loads(base.read_text())
            d = json.loads(dg.read_text()) if dg.exists() else {}
            cc = float(np.mean([r["by_shape"][k]["coverage"] or 0.0 for k in curved]))
            L.append(f"{tag} s{s}   | {r['strokes']:6d}   {r['started_pct']!s:>6}   {r['coverage_median']!s:>6}   "
                     f"{r['accuracy_median_px']!s:>7}      {r['stray_median']!s:>6}  {r['start_and_finish_pct']!s:>6}         "
                     f"{r['quiet_pen_pct']!s:>6}     {d.get('trace_cos_median')!s:>6}     {cc:.3f}")
            if tag == "V10d":
                g = lambda k: r.get(k)  # noqa: E731
                marks["D0"].append(g("started_pct") is not None and g("started_pct") >= 90.0)
                marks["D1"].append(g("coverage_median") is not None and g("coverage_median") >= 0.90 and
                                   g("accuracy_median_px") is not None and g("accuracy_median_px") <= 1.0)
                marks["D2"].append(g("stray_median") is not None and g("stray_median") <= 0.05 and
                                   g("quiet_pen_pct") is not None and g("quiet_pen_pct") >= 95.0)
                marks["D3"].append(g("start_and_finish_pct") is not None and g("start_and_finish_pct") >= 90.0)
                marks["T1"].append(d.get("trace_cos_median") is not None and d["trace_cos_median"] >= 0.70)
                marks["T2"].append(cc >= 0.70)
    names = {"D0": ("starts: first press within 2 px of the start on >= 90% of strokes", 85),
             "D1": ("traces: median coverage >= 90%, median accuracy <= 1.0 px", 20),
             "D2": ("clean: median stray <= 5%, pen never down in >= 95% of stretches with no stroke", 30),
             "D3": ("starts within 2 px and finishes within 3 px on >= 90% of strokes", 15),
             "T1": ("follows the path: draw_diag's median aim cosine while tracing >= 0.70", 50),
             "T2": ("curves: mean coverage over the six shapes other than lines >= 0.70", 35)}
    for k, (txt, pred) in names.items():
        L.append(f"{k} ({txt}): {'PASS' if marks[k] and all(marks[k]) else 'FAIL'} {marks[k]} (prediction {pred}%)")
    L += ["", "By shape, V10d (coverage / accuracy px / start+finish %), seeds 1-3:"]
    rows = []
    for s in (1, 2, 3):
        f = OUT / "test" / f"draw_d_s{s}.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    for k in vd.SHAPES:
        L.append(f"  {k:9s} " + " | ".join(f"{r['by_shape'][k]['coverage']} / {r['by_shape'][k]['accuracy']} / "
                                          f"{r['by_shape'][k]['start_finish_pct']}" for r in rows))
    for s in (1, 2, 3):
        f = OUT / "train" / f"front_s{s}.json"
        if f.exists():
            fr = json.loads(f.read_text())
            L.append(f"seed {s} WhichWay: median cosine {fr['median_cos']} on {fr['trace_ticks']} trace ticks ({fr['seconds']:.0f} s)")
        f = OUT / "train" / f"draw_d_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = tr["log"]
            L.append(f"seed {s} fine-tune: {tr['seconds']:.0f} s; move right {lg[0]['move_right_pct']}% -> "
                     f"{lg[-1]['move_right_pct']}%, pen right {lg[0]['pen_right_pct']}% -> {lg[-1]['pen_right_pct']}%, "
                     f"velocity loss {lg[0]['vel_loss']} -> {lg[-1]['vel_loss']}")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    global DIR
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. the four new lanes at zero = V10c's network
    saved = torch.load(vc.ckpt(1), map_location=dev, weights_only=False)
    vd.N_IN = N_BASE
    old = vd.DrawNet(1).to(dev)
    old.load_state_dict(saved["model"])
    vd.N_IN = N_BASE + N_DIR
    new = from_c(1, dev)
    old, new = old.double().eval(), new.double().eval()
    x = torch.rand(2, 5, N_BASE + N_DIR, device=dev, dtype=torch.float64)
    with torch.no_grad():
        a, b = old(x[..., :N_BASE]), new(x)
    diff = max(float((a[i] - b[i]).abs().max()) for i in range(3))
    say("1. with the four new lanes' weights at zero: V10c's outputs (float64)", diff < 1e-9, f"(largest difference "
        f"{diff:.2e})")
    # 2. the front end learns alone
    f, med, n, secs = train_front(1, dev, updates=80, world_seed=901)
    say("2. WhichWay alone (80 updates): median cosine >= 0.5 to the teacher's direction on trace ticks", med >= 0.5,
        f"({med:.3f} on {n} trace ticks, {secs:.0f} s)")
    # 3. labels and the mix of shapes
    worlds = [CurvyWorld(np.random.default_rng([902, b])) for b in range(16)]
    eye, d, dm, here, end = front_batch(worlds, 300)
    unit = bool(np.allclose(np.linalg.norm(d[dm > 0], axis=1), 1.0, atol=1e-5)) if (dm > 0).any() else False
    end_ok = bool(((end > 0) <= (here > 0)).all())
    rng = np.random.default_rng(903)
    kinds = [vd.SHAPES[int(rng.choice(len(vd.SHAPES), p=SHAPE_P))] for _ in range(2000)]
    share = {k: kinds.count(k) / 2000 for k in vd.SHAPES}
    mix_ok = share["line"] <= 0.08 and all(0.12 <= share[k] <= 0.20 for k in vd.SHAPES if k != "line")
    say("3. direction labels are unit vectors on trace ticks; 'end near' only on trace ticks; practice draws lines on "
        "<= 8% of guides and each other shape on 12-20%", unit and end_ok and mix_ok and (here > 0).any(),
        f"({int((dm > 0).sum())} labelled ticks of {len(dm)}; end near on {int(end.sum())}; shares "
        f"{ {k: round(v, 3) for k, v in share.items()} })")
    # 4. tests see the staged display with every shape equally often
    say("4. the bench builds V10c's staged worlds (shapes uniform)", vd.DrawWorld is vc.StagedWorld)
    # 5. a few updates and the bench
    DIR = f
    net = from_c(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    vd.DrawWorld = CurvyWorld
    try:
        pr = vd.Practice(8, 904)
    finally:
        vd.DrawWorld = vc.StagedWorld
    h = torch.zeros(1, 8, vd.H, device=dev)
    losses = []
    for u in range(3):
        X, mv, vel, pn, reset = pr.window(128, 1.0 if u == 0 else 0.05, net, h, 0.5)
        X, mv, vel, pn = (torch.from_numpy(a_).to(dev) for a_ in (X, mv, vel, pn))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        loss, _, _, _, _, _, hn = vd.loss_of(net, X, mv, vel, pn, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(round(float(loss.detach()), 3))
    res = vd.run_bench(vd.net_policy(net.eval(), dev, 8), 8, 200)
    say("5. 3 updates with a finite loss; V10's bench runs", all(math.isfinite(v) for v in losses),
        f"(losses {losses}; 8 x 200 ticks: {res['strokes']} strokes, started {res['started_pct']}%)")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "front", "train", "test", "digest"))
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} draw(d) seed {o.seed} on {dev}", flush=True)
    if o.cmd == "front":
        front(o.seed, dev)
    elif o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
