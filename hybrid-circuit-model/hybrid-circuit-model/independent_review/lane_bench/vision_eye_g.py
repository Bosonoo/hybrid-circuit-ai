#!/usr/bin/env python3
"""Y8g: the moving eye with an eye-first gaze teacher (12 December 2026). Pass marks: pass_marks_eye_y8g.txt.

vision_eye.py's arm PG (the periphery, plus a sharp 32 x 32 eye at a point the network moves itself), unchanged, with
one change: the gaze teacher looks at a target from the tick the target appears, instead of only once the hand's
teacher has reacted (10-15 ticks later). In Y8, PG did not learn (0, 0 and 17% hits); its README guessed that the eye
seldom saw the target first. Here the eye goes first, as a person's eyes lead the hand. The hand's teacher, the
recipe (vision.py's DAgger, 3,000 updates of 32 streams x 512 ticks) and the bench are vision_eye.py's.

usage (from lane_bench/):
  python -I -B -u vision_eye_g.py check
  python -I -B -u vision_eye_g.py all --seed 1 [--updates 3000]
  python -I -B -u vision_eye_g.py digest
Networks: eye_g_PG_s<seed>.pt beside vision_eye.py's; results: results/eye_g/ (PF's for comparison: results/eye/).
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

EYE_OUT = ve.OUT                                     # Y8's results (PF and PG with the old teacher)
ve.OUT = HERE / "results" / "eye_g"
ve.ckpt_path = lambda arm, seed: ve.WORK / f"eye_g_{arm}_s{seed}.pt"
_OLD_TEACHER = ve.World.gaze_teacher
NEAR = 4.0                                           # the eye is on the target: within 4 px of its centre


def gaze_teacher_eye_first(self):
    """The gaze's velocity the teacher wants: to the target from the tick it appears, otherwise to the pointer."""
    aim = self.centre() if self.target is not None else self.pos
    g = aim - self.gaze
    sp = float(np.linalg.norm(g))
    if sp > ve.GMAX:
        g = g * (ve.GMAX / sp)
    return g


ve.World.gaze_teacher = gaze_teacher_eye_first


@torch.no_grad()
def gaze_lead(policy, B=100, T=1500, seed=11):
    """Closed loop from blank: for each target that appears, the ticks until the eye is on it and until the pointer
    first moves. Returns the share of targets where the eye got there first, and the median lead in ms."""
    worlds = [ve.World(np.random.default_rng([seed, 77, b]), "PG") for b in range(B)]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    cur, done = [None] * B, []
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        on, off = retina(frames)
        mv, v, g = policy(frames, on, off, worlds)
        for b, w in enumerate(worlds):
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], None if g is None else g[b], practice=False)
            c = cur[b]
            if c is not None and w.target is not None:
                if c["eye"] is None and float(np.linalg.norm(w.gaze - w.centre())) <= NEAR:
                    c["eye"] = t + 1 - c["t0"]
                if c["hand"] is None and float(np.linalg.norm(w.pos - before)) > 0.0:
                    c["hand"] = t + 1 - c["t0"]
            if w.event == "target":
                cur[b] = dict(t0=t + 1, eye=None, hand=None)
            elif w.event in ("target_gone", "target_missed"):
                if cur[b] is not None:
                    done.append(cur[b])
                cur[b] = None
    seen = [c for c in done if c["eye"] is not None and c["hand"] is not None]
    first = [c for c in seen if c["eye"] <= c["hand"]]
    lead = [20 * (c["hand"] - c["eye"]) for c in seen]
    return dict(targets=len(done), eye_reached_pct=round(100.0 * sum(c["eye"] is not None for c in done)
                                                         / max(1, len(done)), 2),
                eye_first_pct=round(100.0 * len(first) / max(1, len(seen)), 2),
                median_lead_ms=float(np.median(lead)) if lead else None,
                median_eye_ms=float(np.median([20 * c["eye"] for c in seen])) if seen else None)


def run_all(seed, dev, updates):
    net = ve.train("PG", seed, dev, updates)
    res = ve.test("PG", seed, dev, net=net)
    lead = gaze_lead(ve.net_policy(net, dev, 100))
    print(f"[eye_g PG s{seed}] gaze lead: {json.dumps(lead)}", flush=True)
    (ve.OUT / "test").mkdir(parents=True, exist_ok=True)
    (ve.OUT / "test" / f"PG_s{seed}_lead.json").write_text(json.dumps(lead, indent=1))
    return res


def digest():
    lines = ["Y8g: THE MOVING EYE WITH AN EYE-FIRST GAZE TEACHER (vision_eye_g.py; pass_marks_eye_y8g.txt).",
             "arm        seed | hits in 2 s  stop error (median px)  keeps still (V3)  median time to hit | eye first, "
             "lead | marks a b c"]
    verdict = []
    for seed in (1, 2, 3):
        rows = []
        for name, path in (("PF", EYE_OUT / "test" / f"PF_s{seed}.json"),
                           ("PG (Y8)", EYE_OUT / "test" / f"PG_s{seed}.json"),
                           ("PG eye-1st", ve.OUT / "test" / f"PG_s{seed}.json")):
            if path.exists():
                rows.append((name, json.loads(path.read_text())))
            else:
                lines.append(f"{name:10s} {seed}    | missing")
        got = dict(rows)
        for name, r in rows:
            extra = ""
            if name == "PG eye-1st":
                lp = ve.OUT / "test" / f"PG_s{seed}_lead.json"
                if lp.exists():
                    ld = json.loads(lp.read_text())
                    extra = f" | {ld['eye_first_pct']:5.1f}%, {ld['median_lead_ms']} ms"
                a = (r["V2_hit_within_2s_pct"] or 0) >= 90.0
                b = r["stop_err_median_px"] is not None and r["stop_err_median_px"] <= 1.0
                c = "PF" in got and (r["V3_quiet_pct"] or 0) >= got["PF"]["V3_quiet_pct"] - 2.0
                verdict.append(a and b and c)
                extra += f" | {'ok' if a else 'x'} {'ok' if b else 'x'} {'ok' if c else 'x'}"
            lines.append(f"{name:10s} {seed}    | {r['V2_hit_within_2s_pct']:6.2f}%     {r['stop_err_median_px']}"
                         f"                  {r['V3_quiet_pct']:6.2f}%          {r['V2_median_ms']} ms{extra}")
    lines.append("")
    lines.append(f"Y8g: {'PASS' if len(verdict) == 3 and all(verdict) else ('FAIL' if len(verdict) == 3 else 'not judged yet')}"
                 " (prediction 45%)")
    text = "\n".join(lines) + "\n"
    ve.OUT.mkdir(parents=True, exist_ok=True)
    (ve.OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. the one change: a target that has just appeared (the hand has not reacted) draws the eye at once
    w = ve.World(np.random.default_rng(5), "PG")
    w.wins, w.pos = [], np.array([20.0, 20.0])
    w.gaze = w.pos.copy()
    w._new_target()
    old, new = _OLD_TEACHER(w), w.gaze_teacher()
    aim = w.centre() - w.gaze
    say("1. a new target (hand not yet reacting): the old teacher keeps the eye on the pointer, the new one sends it "
        "to the target", w.react > 0 and float(np.linalg.norm(old)) == 0.0
        and float(np.dot(new, aim)) > 0.99 * float(np.linalg.norm(new)) * float(np.linalg.norm(aim)),
        f"(old {old.round(2)}, new {new.round(2)})")
    # 2. the teachers in the loop: hit everything, stop on it, never move without a target (Y8's check 4, PG)
    res = ve.run_bench(ve.oracle, "PG", B=60, T=1500)
    say("2. PG: teachers in the loop", res["V2_hit_within_2s_pct"] == 100.0 and res["V3_quiet_pct"] == 100.0
        and res["stop_err_median_px"] is not None and res["stop_err_median_px"] <= 1.0, json.dumps(res))
    # 3. with the teachers, the eye is on the target before the hand moves
    ld = gaze_lead(ve.oracle, B=60, T=1500)
    say("3. teachers in the loop: the eye reaches the target no later than the hand starts on at least 90% of targets",
        ld["eye_first_pct"] >= 90.0 and ld["eye_reached_pct"] >= 99.0, json.dumps(ld))
    # 4. six practice updates of PG train with a finite loss (Y8's check 6, PG)
    torch.manual_seed(1)
    net = ve.EyeNet("PG", 1).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    pr = ve.Practice(8, 1, "PG")
    h = torch.zeros(1, 8, ve.H, device=dev)
    losses = []
    for u in range(6):
        X, mv, vel, gz, reset = pr.window(128, 0.0, net, h, 0.5 if u >= 3 else 0.0)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss))
    say("4. PG: 6 updates of 8 x 128 ticks", all(math.isfinite(x) for x in losses),
        f"(losses {[round(x, 3) for x in losses]})")
    say("5. networks eye_g_PG_s<seed>.pt and results in results/eye_g, apart from Y8's",
        ve.ckpt_path("PG", 1).name == "eye_g_PG_s1.pt" and ve.OUT.name == "eye_g" and EYE_OUT.name == "eye")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "all", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        digest()
    else:
        print(f"{time.strftime('%H:%M:%S')} eye_g PG seed {o.seed} on {dev}", flush=True)
        run_all(o.seed, dev, o.updates)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
