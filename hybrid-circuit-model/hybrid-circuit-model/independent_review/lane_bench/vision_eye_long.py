"""V9L: hours without a break (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9l_long_stream.txt (8:20 am).

V9r's networks (eye_PFR_s1..3.pt), unchanged, each on 24 streams of four hours (720,000 ticks of 20 ms) on bench seed 12,
on time at 50 frames a second (E50), move read as trained (logit > 0), no blink. V9r's bench, unchanged in what it does,
with each target and each quiet stretch filed under the 5-minute block (15,000 ticks) in which it began, and the size
of the network's inner state sampled every 100 ticks.

usage (from lane_bench/):
  python -I -B -u vision_eye_long.py check
  python -I -B -u vision_eye_long.py test --seed 1 --part 0 [--parts 2] [--streams 24] [--ticks 720000]
  python -I -B -u vision_eye_long.py digest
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

import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402
import vision_eye_rates as vr  # noqa: E402  (adds the PFR arm to vision_eye; V9r's bench)

OUT = HERE / "results" / "eye_long"
BENCH_SEED = 12
BLOCK = 15000
HOUR = 180000
KEYS = tuple(ev.STD_KEYS) + ("V2s_hit_within_2s_pct", "V2s_targets", "V3_quiet_pct", "V3_stretches", "broken")


def policy_h(net, dev, B):
    """vision_eye_eval.logit_policy, with its inner state kept where it can be read (policy.h[0])."""
    h = [torch.zeros(1, B, ve.H, device=dev)]

    @torch.no_grad()
    def policy(frames, on, off, worlds):
        x = torch.from_numpy(ve.inputs(net.arm, frames, on, off, worlds)).to(dev)[:, None]
        lm, v, g, h[0] = net(x, h[0])
        return lm[:, 0].double().cpu().numpy(), v[:, 0].double().cpu().numpy()

    policy.h = h
    return policy


def long_bench(policy, arm, streams, T, cond="E50", drop_seed=0, every=100):
    """vision_eye_rates.bench_r's loop, unchanged, returning its targets and quiet stretches as records (with the tick
    each began) instead of totals, and the inner state's mean size and saturated share every `every` ticks."""
    B = len(streams)
    worlds = [ve.World(np.random.default_rng([s, 99, b]), arm) for s, b in streams]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    see = ev.Frames(cond, np.random.default_rng([77, drop_seed]))
    see_t = ev.Frames(cond, np.random.default_rng([77, drop_seed]))
    decide = ev.Rule("R0", B)
    targets, cur = [], [None] * B
    stretch = [ev._stretch(0, "power_on") if w.target is None else None for w in worlds]
    stretches = []
    last_ev = [("power_on", 0)] * B
    hstats = []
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
        if every and hasattr(policy, "h") and (t + 1) % every == 0:
            a = policy.h[0].abs()
            hstats.append([t + 1, round(float(a.mean()), 5), round(float((a > 0.99).float().mean()), 5)])
    for b in range(B):
        if stretch[b] is not None and T - stretch[b]["start"] >= 50:
            stretches.append(stretch[b])
        if cur[b] is not None and (cur[b]["hit"] is not None or T - cur[b]["t0"] >= 100):
            targets.append(cur[b])
    trec = [dict(t0=c["t0"], hit=c["hit"], power_on=c["power_on"], direct=c.get("direct"),
                 stop=(float(np.mean(c["stop"])) if c["stop"] else None)) for c in targets]
    srec = [dict(start=s["start"], quiet=bool(s["quiet"])) for s in stretches]
    return trec, srec, hstats


def numbers(trec, srec):
    """vision_eye_rates.bench_r's totals, from long_bench's records."""
    def hits(ts):
        return [c for c in ts if c["hit"] is not None and c["hit"] <= 100]

    later = [c for c in trec if not c["power_on"]]
    first = [c for c in trec if c["power_on"]]
    times = [c["hit"] * 20 for c in hits(later)]
    direct = [c["direct"] for c in hits(later) if c["direct"] is not None]
    stops = [c["stop"] for c in hits(later) if c["stop"] is not None]
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    return dict(
        V2_hit_within_2s_pct=pct(len(hits(later)), len(later)), V2_targets=len(later),
        V2_median_ms=float(np.median(times)) if times else None, V2_directness=mean(direct),
        stop_err_median_px=round(float(np.median(stops)), 3) if stops else None, stop_err_mean_px=mean(stops),
        V2s_hit_within_2s_pct=pct(len(hits(first)), len(first)), V2s_targets=len(first),
        V3_quiet_pct=pct(sum(s["quiet"] for s in srec), len(srec)), V3_stretches=len(srec),
        broken=sum(not s["quiet"] for s in srec))


def by_block(trec, srec, T, block):
    n = (T + block - 1) // block
    return [numbers([c for c in trec if c["t0"] // block == k], [s for s in srec if s["start"] // block == k])
            for k in range(n)]


def load_pfr(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFR", seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    return net


def test(seed, part, parts, n_streams, T, dev):
    net = load_pfr(seed, dev)
    per = n_streams // parts
    streams = [(BENCH_SEED, b) for b in range(part * per, (part + 1) * per)]
    t0 = time.perf_counter()
    trec, srec, hstats = long_bench(policy_h(net, dev, len(streams)), "PFR", streams, T,
                                    drop_seed=1000 * seed + BENCH_SEED)
    secs = round(time.perf_counter() - t0, 1)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"PFR_s{seed}_part{part}.json").write_text(json.dumps(dict(
        arm="PFR", net_seed=seed, part=part, parts=parts, streams=[list(s) for s in streams], ticks=T, block=BLOCK,
        cond="E50", rule="R0", seconds=secs, targets=trec, stretches=srec, inner=hstats)))
    blocks = by_block(trec, srec, T, BLOCK)
    print(f"{time.strftime('%H:%M:%S')} [PFR s{seed} part {part}] {len(streams)} streams x {T} ticks in {secs:.0f} s; "
          f"V2 first {blocks[0]['V2_hit_within_2s_pct']} last {blocks[-1]['V2_hit_within_2s_pct']}; V3 first "
          f"{blocks[0]['V3_quiet_pct']} last {blocks[-1]['V3_quiet_pct']}", flush=True)


def digest():
    L = ["V9L, HOURS WITHOUT A BREAK (vision_eye_long.py; pass_marks_v9l_long_stream.txt).",
         "V9r's networks (PFR s1-s3) unchanged; continuous streams on bench seed 12, E50, R0, no blink. Each target and "
         "quiet stretch filed under the 5-minute block in which it began. |h| = mean size of the 384 inner numbers; "
         "sat = share within 0.01 of their limits."]
    marks = dict(L1=[], L2=[], L3=[])
    for s in ev.NETS:
        files = sorted((OUT / "test").glob(f"PFR_s{s}_part*.json"))
        if not files:
            L.append(f"network {s}: missing")
            for k in marks:
                marks[k].append(False)
            continue
        runs = [json.loads(f.read_text()) for f in files]
        T = runs[0]["ticks"]
        trec = [c for r in runs for c in r["targets"]]
        srec = [x for r in runs for x in r["stretches"]]
        blocks = by_block(trec, srec, T, BLOCK)
        inner = np.array([row for r in runs for row in r["inner"]], dtype=np.float64)
        L.append(f"network {s}: {sum(len(r['streams']) for r in runs)} streams of {T:,} ticks ({T / HOUR:g} h) each, "
                 f"{len(files)} parts, {max(r['seconds'] for r in runs):.0f} s:")
        L.append("  min    | V2%     (targets)  stop px  ms     | V3%    (stretches) | |h|     sat")
        for k, x in enumerate(blocks):
            sel = inner[(inner[:, 0] > k * BLOCK) & (inner[:, 0] <= (k + 1) * BLOCK)] if len(inner) else inner
            hm = f"{sel[:, 1].mean():.4f}  {sel[:, 2].mean():.4f}" if len(sel) else "-"
            L.append(f"  {5 * k:2d}-{5 * k + 5:<3d} | {x['V2_hit_within_2s_pct']!s:>6}  ({x['V2_targets']:5d})  "
                     f"{x['stop_err_median_px']!s:>6}   {x['V2_median_ms']!s:>6} | {x['V3_quiet_pct']!s:>6} "
                     f"({x['V3_stretches']:5d})    | {hm}")
        a, z = blocks[0], blocks[-1]
        marks["L1"].append(z["V2_hit_within_2s_pct"] is not None and a["V2_hit_within_2s_pct"] is not None and
                           z["V2_hit_within_2s_pct"] >= 90.0 and
                           z["V2_hit_within_2s_pct"] >= a["V2_hit_within_2s_pct"] - 3.0)
        marks["L2"].append(z["stop_err_median_px"] is not None and z["stop_err_median_px"] <= 1.0)
        marks["L3"].append(z["V3_quiet_pct"] is not None and z["V3_quiet_pct"] >= 85.0)
    for k, name, p in (("L1", "L1 (no decline in finding): last block V2 >= 90% and >= first block's - 3", 80),
                       ("L2", "L2 (no decline in stopping): last block median stop <= 1.0 px", 90),
                       ("L3", "L3 (still keeps still): last block V3 >= 85%", 75)):
        m = marks[k]
        L.append(f"{name}: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {p}%)")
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

    net = load_pfr(1, dev)
    st = [(9, b) for b in range(20)]
    # 1 and 3. one block = V9r's bench, with the policy that reports its inner state
    a = vr.bench_r(ev.logit_policy(net, dev, 20), "PFR", st, "R0", "E50", T=1500, drop_seed=5)
    pol = policy_h(net, dev, 20)
    trec, srec, hs = long_bench(pol, "PFR", st, 1500, drop_seed=5)
    b = numbers(trec, srec)
    say("1, 3. one block, the policy reporting its inner state: exactly V9r's bench numbers (PFR s1, 20 x 1,500)",
        all(a[k] == b[k] for k in KEYS) and len(hs) == 15,
        json.dumps({k: (a[k], b[k]) for k in KEYS}) + f" ({len(hs)} inner-state samples)")
    # 2. two blocks add up to the whole
    trec, srec, hs = long_bench(policy_h(net, dev, 20), "PFR", st, 3000, drop_seed=5)
    whole = numbers(trec, srec)
    blocks = by_block(trec, srec, 3000, 1500)
    adds = (sum(x["V2_targets"] for x in blocks) == whole["V2_targets"] and
            sum(x["V2s_targets"] for x in blocks) == whole["V2s_targets"] and
            sum(x["V3_stretches"] for x in blocks) == whole["V3_stretches"] and
            sum(x["broken"] for x in blocks) == whole["broken"])
    say("2. two blocks add up to the whole run", adds,
        f"(targets {[x['V2_targets'] for x in blocks]} of {whole['V2_targets']}, stretches "
        f"{[x['V3_stretches'] for x in blocks]} of {whole['V3_stretches']}; |h| {hs[-1][1]}, sat {hs[-1][2]})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=2)
    ap.add_argument("--streams", type=int, default=24)
    ap.add_argument("--ticks", type=int, default=HOUR)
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
    print(f"{time.strftime('%H:%M:%S')} test PFR seed {o.seed} part {o.part} on {dev}", flush=True)
    test(o.seed, o.part, o.parts, o.streams, o.ticks, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
