"""Why the vision networks miss targets (11 Dec). For each target that appears during a test stream: does the
network say "move" at all in 2 s, does it first move towards the target, how close does it get, and does it stop
short; where it thinks the cursor is; and how far the target is. Arguments: the lane_bench folder, modes."""
import sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[1])
import vision as v  # noqa: E402
dev = "cuda"
for mode in sys.argv[2:]:
    saved = torch.load(v.ckpt_path(mode, 1), map_location=dev, weights_only=False)
    net = v.VisionNet(mode, 1).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    B, T = 100, 1500
    worlds = [v.World(np.random.default_rng([7, 99, b])) for b in range(B)]
    ret = v.Retina(B)
    for b, w in enumerate(worlds):
        ret.reset(b, w.render())
    fresh = np.ones(B, dtype=np.float32)
    h = torch.zeros(1, B, v.H, device=dev)
    ep = [None] * B
    eps = []
    for t in range(T):
        fr = np.stack([w.render() for w in worlds])
        on, off = ret(fr)
        with torch.no_grad():
            x = torch.from_numpy(v.inputs(mode, fr, on, off, fresh)).to(dev)[:, None]
            lm, vv, pp, h = net(x, h)
        fresh[:] = 0
        mv = (lm[:, 0] > 0).cpu().numpy()
        vel = vv[:, 0].double().cpu().numpy()
        pos = pp[:, 0].double().cpu().numpy()
        for b, w in enumerate(worlds):
            if w.phase == "reach" and ep[b] is None:
                ep[b] = dict(d0=float(np.linalg.norm(w.centre() - w.pos)), moved=0, first_cos=None, dmin=1e9,
                             pos_err=[], power_on=(t == 0), ticks=0, stop_dist=None, tm_ticks=0)
            e = ep[b]
            if e is not None and w.phase == "reach" and e["ticks"] < 100:
                d = w.centre() - w.pos
                dist = float(np.linalg.norm(d))
                e["dmin"] = min(e["dmin"], dist)
                e["pos_err"].append(float(np.linalg.norm(pos[b] - w.pos)))
                tm, _ = w.teacher()
                e["tm_ticks"] += int(tm)
                if mv[b]:
                    e["moved"] += 1
                    if e["first_cos"] is None and np.linalg.norm(vel[b]) > 1e-6 and dist > 0:
                        e["first_cos"] = float(vel[b] @ d / (np.linalg.norm(vel[b]) * dist))
                elif e["moved"] and e["stop_dist"] is None:
                    e["stop_dist"] = dist
                e["ticks"] += 1
            w.step(bool(mv[b]), vel[b], practice=False)
            if e is not None and (w.phase != "reach" or e["ticks"] >= 100):
                e["hit"] = w.event == "hit" or w.phase == "hold"
                eps.append(e)
                ep[b] = None
    later = [e for e in eps if not e["power_on"]]
    hit = [e for e in later if e["hit"]]
    miss = [e for e in later if not e["hit"]]
    def stat(es, k, f=np.median):
        xs = [e[k] for e in es if e[k] is not None]
        return round(float(f(xs)), 2) if xs else None
    print(f"\n== {mode}: {len(later)} targets after power-on, {len(hit)} hit within 2 s")
    for name, es in (("hit", hit), ("missed", miss)):
        if not es:
            continue
        print(f"  {name:6s}: never said move {100 * np.mean([e['moved'] == 0 for e in es]):.0f}%; first move towards "
              f"it (cos > 0.9) {100 * np.mean([(e['first_cos'] or -1) > 0.9 for e in es]):.0f}%; start distance "
              f"{stat(es, 'd0')}; closest {stat(es, 'dmin')}; stopped moving at {stat(es, 'stop_dist')} px; "
              f"cursor estimate off by {round(float(np.median([np.mean(e['pos_err']) for e in es])), 2)} px")
    pw = [e for e in eps if e["power_on"]]
    if pw:
        print(f"  target there at power-on: {len(pw)}, never said move {100 * np.mean([e['moved'] == 0 for e in pw]):.0f}%,"
              f" closest {stat(pw, 'dmin')}")
