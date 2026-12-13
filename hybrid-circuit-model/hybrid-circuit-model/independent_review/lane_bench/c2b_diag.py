"""Why does the circuit pointer (C2b) miss? A diagnosis after its tests (13 December 2026).
C2b's network (vision_circuit_eye.py's PFC, seed 1, 3,000 updates) and Y8's GRU (PF, seed 1) each drive the pointer on
the same 200 fresh streams (bench seed 9, streams 0-199) for 1,000 ticks on time (E50), move read as trained (logit
> 0). For every target that appears during a stream (not those there at power-on) it records the distance from the
pointer when the target appeared, whether it was hit within 2 s, and, in four windows after it appeared (ticks 0-9,
10-29, 30-59, 60-99, while it is still there), how often the network moved, how well its velocity pointed at the
target (cosine) and how fast it went. Run each network in its own process (the circuit's module changes
vision_eye's network and state size), then summarise.

usage (from lane_bench/):
  python -I -B -u c2b_diag.py run --net circuit
  python -I -B -u c2b_diag.py run --net gru
  python -I -B -u c2b_diag.py summary
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OUT = HERE / "results" / "circuit_pointer_l2" / "diag"
WINDOWS = ((0, 10), (10, 30), (30, 60), (60, 100))
DIST_BINS = ((0, 16), (16, 32), (32, 64), (64, 1000))
EYE_HALF = 16.0


def run(which, B=200, T=1000):
    import vision_eye as ve
    if which == "circuit":
        import vision_circuit_pointer as vp
        ce = vp.ce
        dev = "cuda"
        net = ce.CircuitEye(1, dev)
        net.load_state_dict(torch.load(vp.ckpt_path(1), map_location=dev, weights_only=False)["model"])
        net.eval()
        policy = vp.graph_policy(vp.GraphStep(net, B, dev), dev)
        arm = "PFC"
    else:
        import vision_eye_eval as ev
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = ev.load_net("PF", 1, dev)
        policy = ev.logit_policy(net, dev, B)
        arm = "PF"
    import vision_eye_eval as ev
    streams = [(9, b) for b in range(B)]
    worlds = [ve.World(np.random.default_rng([s, 99, b]), arm) for s, b in streams]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    see = ev.Frames("E50", np.random.default_rng([77, 1009]))
    cur, recs = [None] * B, []
    t0 = time.perf_counter()
    for t in range(T):
        frames = see(np.stack([w.render() for w in worlds]))
        on, off = retina(frames)
        logit, v = policy(frames, on, off, worlds)
        mv = logit > 0
        for b, w in enumerate(worlds):
            c = cur[b]
            if c is not None and c["hit"] is None and w.target is not None:
                age = t - c["t0"]
                for wi, (a0, a1) in enumerate(WINDOWS):
                    if a0 <= age < a1:
                        d = w.centre() - w.pos
                        c["ticks"][wi] += 1
                        if mv[b]:
                            c["moves"][wi] += 1
                            sp = float(np.linalg.norm(v[b]))
                            c["speed"][wi] += sp
                            dn = float(np.linalg.norm(d))
                            if sp > 1e-9 and dn > 1e-9:
                                c["cos"][wi] += float(np.dot(v[b], d)) / (sp * dn)
                                c["ncos"][wi] += 1
                c["min_d"] = min(c["min_d"], float(np.linalg.norm(w.centre() - w.pos)))
            w.step(bool(mv[b]), v[b], None, practice=False)
            if c is not None and w.event == "hit" and c["hit"] is None:
                c["hit"] = t + 1 - c["t0"]
            if w.event == "target":
                d0 = w.centre() - w.pos
                cur[b] = dict(t0=t + 1, hit=None, d0=float(np.linalg.norm(d0)),
                              in_eye=bool(abs(d0[0]) <= EYE_HALF and abs(d0[1]) <= EYE_HALF),
                              ticks=[0] * 4, moves=[0] * 4, speed=[0.0] * 4, cos=[0.0] * 4, ncos=[0] * 4,
                              min_d=float(np.linalg.norm(d0)))
            elif w.event in ("target_gone", "target_missed"):
                if c is not None:
                    recs.append(c)
                cur[b] = None
    for c in cur:
        if c is not None and (c["hit"] is not None or T - c["t0"] >= 100):
            recs.append(c)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"c2b_diag_{which}.json").write_text(json.dumps(dict(net=which, arm=arm, streams=B, ticks=T,
                                                                 seconds=round(time.perf_counter() - t0, 1),
                                                                 targets=recs)))
    print(f"{time.strftime('%H:%M:%S')} {which}: {len(recs)} targets recorded in {time.perf_counter() - t0:.0f} s",
          flush=True)


def summary():
    L = ["C2b DIAGNOSIS (c2b_diag.py): the circuit pointer (PFC s1) against Y8's GRU (PF s1) on the same 200 fresh "
         "streams (bench seed 9), 1,000 ticks on time, targets that appear during the stream."]
    for which in ("gru", "circuit"):
        f = OUT / f"c2b_diag_{which}.json"
        if not f.exists():
            L.append(f"{which}: missing")
            continue
        recs = json.loads(f.read_text())["targets"]
        hit = [c for c in recs if c["hit"] is not None and c["hit"] <= 100]
        L.append(f"{which}: {len(recs)} targets; hit within 2 s {100 * len(hit) / max(len(recs), 1):.1f}%; median "
                 f"closest approach {np.median([c['min_d'] for c in recs]):.1f} px")
        row = []
        for a, z in DIST_BINS:
            g = [c for c in recs if a <= c["d0"] < z]
            h = [c for c in g if c["hit"] is not None and c["hit"] <= 100]
            row.append(f"{a}-{z if z < 1000 else '+'} px: {100 * len(h) / max(len(g), 1):.0f}% of {len(g)}")
        L.append("  hit by distance when it appeared: " + "; ".join(row))
        g = [c for c in recs if c["in_eye"]]
        h = [c for c in g if c["hit"] is not None and c["hit"] <= 100]
        L.append(f"  appeared inside the sharp eye (within 16 px each way): hit {100 * len(h) / max(len(g), 1):.0f}% of "
                 f"{len(g)}")
        for wi, (a0, a1) in enumerate(WINDOWS):
            tk = sum(c["ticks"][wi] for c in recs)
            mvs = sum(c["moves"][wi] for c in recs)
            nc = sum(c["ncos"][wi] for c in recs)
            cs = sum(c["cos"][wi] for c in recs)
            sp = sum(c["speed"][wi] for c in recs)
            L.append(f"  ticks {a0}-{a1 - 1} after it appeared, target still there: {tk} stream-ticks; moving on "
                     f"{100 * mvs / max(tk, 1):.0f}%; velocity towards it, mean cosine {cs / max(nc, 1):.2f}; mean speed "
                     f"when moving {sp / max(mvs, 1):.2f} px a tick")
    text = "\n".join(L) + "\n"
    (OUT / "c2b_diag.txt").write_text(text)
    print(text, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--net", choices=("circuit", "gru"), default="circuit")
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    if o.cmd == "run":
        run(o.net)
    else:
        summary()
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
