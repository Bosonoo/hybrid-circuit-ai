"""E2: Fifty days — loss of plasticity and 2% least-used node recycling (12 Dec 2026; pass_marks_plasticity.txt).
Imports lane_bench.py unchanged. Runs on CPU (zero CUDA contact).

Usage (from lane_bench/):
  python -I -B -u plasticity.py selftest
  python -I -B -u plasticity.py run --arm CR --seed 1
  python -I -B -u plasticity.py digest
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
from lane_bench import _logit  # noqa: E402

OUT = HERE / "results" / "plasticity"


def set_fixed_rest(net):
    if net.kind == "circuit":
        r = torch.full((1, net.N), 0.5, dtype=torch.float32, device=net.gc.w_up.device)
        r[:, :net.n_in] = 0.0
        net.rest = r


def recycle_circuit(net, util, frac, rng, opt):
    """Reset the lowest-utility `frac` of inner nodes: incoming fresh, outgoing off (-8.5), new C."""
    k = max(1, int(round(net.n_hid * frac)))
    victims = torch.topk(util, k, largest=False).indices  # indices in 0..n_hid-1
    h0 = net.n_in
    v_nodes = h0 + victims
    dev = net.gc.w_up.device
    g = torch.Generator(device=dev).manual_seed(int(rng.integers(1, 2**31 - 1)))
    with torch.no_grad():
        fan_in = net.gc.mask_up[v_nodes].sum(dim=1).clamp_min(1.0)
        tp = (1.0 / (0.3 * fan_in)).clamp(1e-5, 0.5)
        rmean = torch.log(tp / (1.0 - tp)).unsqueeze(1)
        for w in (net.gc.w_up, net.gc.w_dn):
            w[v_nodes] = rmean + torch.randn(k, net.D, generator=g, device=dev)
            # Outgoing links from victim nodes (both rising & falling gate cols) set off
            w[:, v_nodes] = -8.5
            w[:, net.N + v_nodes] = -8.5
        # Redraw capacitances
        C_new = torch.exp(math.log(0.003) + torch.rand(k, generator=g, device=dev, dtype=torch.float64) * math.log(1.8 / 0.003))
        u = (torch.log(C_new.clamp(0.002 * 1.02, 2.0 * 0.98) / 0.002) / net._log_span).clamp(1e-5, 1.0 - 1e-5)
        net.gc.c[v_nodes] = torch.log(u / (1.0 - u))
        # Reset Adam moments for victim parameters where present
        for st_p in opt.state.values():
            if "exp_avg" in st_p and st_p["exp_avg"].dim() == 2 and st_p["exp_avg"].shape[0] == net.N:
                st_p["exp_avg"][v_nodes] = 0; st_p["exp_avg_sq"][v_nodes] = 0
                st_p["exp_avg"][:, v_nodes] = 0; st_p["exp_avg_sq"][:, v_nodes] = 0
                st_p["exp_avg"][:, net.N + v_nodes] = 0; st_p["exp_avg_sq"][:, net.N + v_nodes] = 0


def recycle_gru(net, util, frac, rng, opt):
    """Continual backprop on GRU: reset lowest-utility `frac` hidden units (incoming fresh, outgoing 0)."""
    k = max(1, int(round(net.n_hid * frac)))
    victims = torch.topk(util, k, largest=False).indices
    dev = net.head.weight.device
    g = torch.Generator(device=dev).manual_seed(int(rng.integers(1, 2**31 - 1)))
    bound = 1.0 / math.sqrt(net.n_hid)
    with torch.no_grad():
        for gi in range(3):
            rows = gi * net.n_hid + victims
            net.cell.weight_ih[rows].uniform_(-bound, bound, generator=g)
            net.cell.weight_hh[rows].uniform_(-bound, bound, generator=g)
            net.cell.weight_hh[:, victims] = 0.0
            net.cell.bias_ih[rows] = 0.0
            net.cell.bias_hh[rows] = 0.0
        net.head.weight[:, victims] = 0.0
        for st_p in opt.state.values():
            if "exp_avg" in st_p and st_p["exp_avg"].dim() == 2 and st_p["exp_avg"].shape[1] == net.n_hid:
                st_p["exp_avg"][:, victims] = 0; st_p["exp_avg_sq"][:, victims] = 0


def run_plasticity(arm, seed, days=50, upd_per_day=300, batch=64):
    dev = "cpu"
    task = lb.CopyTask(8, (3,), dev, enc="labelled", out="labelled", mark_len=3)
    is_gru = arm in ("G", "GC")
    do_rec = arm in ("CR", "GC")
    net = lb.GRUNet(task.n_in, 256, task.n_out, seed, dev) if is_gru else lb.CircuitNet(task.n_in, 256, task.n_out, seed, dev)
    set_fixed_rest(net)
    opt = torch.optim.Adam(net.groups())
    gen = torch.Generator(device=dev).manual_seed(9000 + seed)
    rng = np.random.default_rng(9500 + seed)

    day_logs = []
    t0 = time.perf_counter()

    for day in range(days):
        perm = torch.tensor(rng.permutation(8), dtype=torch.long, device=dev)
        u_to_90 = upd_per_day + 1
        end_acc = 0.0

        def eval_day(n=128):
            eg = torch.Generator(device=dev).manual_seed(42000 + day)
            b = task.batch(n, eg, [3], held=True)
            b["tgt"] = perm[b["tgt"]]
            with torch.no_grad():
                raw = lb.forward_open(net, b["x"], 1 if is_gru else 4)
                ok, _, _, _ = task.score(net, raw, b)
            return round(100.0 * float(ok.float().mean()), 2)

        for u in range(upd_per_day):
            n_sub = 1 if is_gru else (2, 4)[int(rng.integers(2))]
            b = task.batch(batch, gen, [3], held=False)
            b["tgt"] = perm[b["tgt"]]
            opt.zero_grad(set_to_none=True)
            raw = lb.forward_open(net, b["x"], n_sub)
            loss = task.loss(net, raw, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if (u + 1) % 25 == 0:
                acc = eval_day(n=128)
                if acc >= 90.0 and u_to_90 > upd_per_day:
                    u_to_90 = u + 1
                if u + 1 == upd_per_day:
                    end_acc = acc

        # Compute node utility on a probe batch for recycling
        if do_rec:
            with torch.no_grad():
                eg = torch.Generator(device=dev).manual_seed(52000 + day)
                b = task.batch(64, eg, [3], held=False)
                net.prepare()
                st = net.start(64)
                hids = []
                for t in range(b["x"].shape[1]):
                    st = net.beat(st, b["x"][:, t, 0], 1 if is_gru else 4)
                    hids.append(st if is_gru else st[:, net.n_in:net.n_in + net.n_hid])
                H = torch.stack(hids, 1)  # (B, T, n_hid)
                h_std = H.reshape(-1, net.n_hid).std(0)
                if is_gru:
                    out_mag = net.head.weight.abs().sum(0) + net.cell.weight_hh.abs().sum(0)
                    util = out_mag * h_std
                    recycle_gru(net, util, 0.02, rng, opt)
                else:
                    h0, h1 = net.n_in, net.n_in + net.n_hid
                    Wu = torch.sigmoid(net.gc.w_up) * net.gc.mask_up
                    Wd = torch.sigmoid(net.gc.w_dn) * net.gc.mask_dn
                    out_g = (Wu[:, h0:h1].sum(0) + Wu[:, net.N + h0:net.N + h1].sum(0)
                             + Wd[:, h0:h1].sum(0) + Wd[:, net.N + h0:net.N + h1].sum(0))
                    util = out_g * h_std
                    recycle_circuit(net, util, 0.02, rng, opt)

        day_logs.append(dict(day=day + 1, u_to_90=u_to_90, end_acc=end_acc))
        if (day + 1) % 10 == 0:
            m10 = np.mean([d["u_to_90"] for d in day_logs[-10:]])
            a10 = np.mean([d["end_acc"] for d in day_logs[-10:]])
            print(f"[plasticity {arm} s{seed}] day {day+1:2d}/{days} mean_u90={m10:5.1f} end_acc={a10:5.1f}% ({time.perf_counter()-t0:.0f}s)", flush=True)

    d1_10 = float(np.mean([d["u_to_90"] for d in day_logs[:10]]))
    d41_50 = float(np.mean([d["u_to_90"] for d in day_logs[40:50]]))
    ratio = round(d41_50 / max(1e-6, d1_10), 3)
    res = dict(
        arm=arm, seed=seed, days=days, upd_per_day=upd_per_day, seconds=round(time.perf_counter() - t0, 1),
        mean_u90_days_1_10=round(d1_10, 2), mean_u90_days_41_50=round(d41_50, 2),
        ratio_41_50_over_1_10=ratio,
        mean_acc_days_1_10=round(float(np.mean([d["end_acc"] for d in day_logs[:10]])), 2),
        mean_acc_days_41_50=round(float(np.mean([d["end_acc"] for d in day_logs[40:50]])), 2),
        day_logs=day_logs,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"plasticity_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE plasticity {arm} s{seed}: d1-10={d1_10:.1f} d41-50={d41_50:.1f} ratio={ratio:.3f}", flush=True)
    return res


def selftest():
    print("=== plasticity.py selftest (CPU) ===", flush=True)
    dev = "cpu"
    task = lb.CopyTask(8, (3,), dev, enc="labelled", out="labelled", mark_len=3)
    rng = np.random.default_rng(1)
    for is_gru in (False, True):
        net = lb.GRUNet(task.n_in, 32, task.n_out, 1, dev) if is_gru else lb.CircuitNet(task.n_in, 32, task.n_out, 1, dev)
        set_fixed_rest(net)
        opt = torch.optim.Adam(net.groups())
        b = task.batch(8, torch.Generator(device=dev).manual_seed(1), [3], False)
        loss = task.loss(net, lb.forward_open(net, b["x"], 1 if is_gru else 4), b)
        loss.backward(); opt.step()
        util = torch.rand(32)
        if is_gru:
            recycle_gru(net, util, 0.05, rng, opt)
        else:
            recycle_circuit(net, util, 0.05, rng, opt)
        loss2 = task.loss(net, lb.forward_open(net, b["x"], 1 if is_gru else 4), b)
        assert torch.isfinite(loss2)
        print(f"  {'GRU' if is_gru else 'Circuit'} recycle ok: loss {float(loss):.3f} -> {float(loss2):.3f}", flush=True)
    print("ALL PASS", flush=True)


def digest():
    print("=== E2 PLASTICITY DIGEST ===")
    for arm in ("C", "CR", "G", "GC"):
        for s in (1, 2, 3):
            p = OUT / f"plasticity_{arm}_s{s}.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                print(f"  {arm:2s} s{s}: u90 d1-10={r['mean_u90_days_1_10']:5.1f}  d41-50={r['mean_u90_days_41_50']:5.1f}  "
                      f"ratio={r['ratio_41_50_over_1_10']:.3f}  acc={r['mean_acc_days_1_10']:.1f}->{r['mean_acc_days_41_50']:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "digest"])
    ap.add_argument("--arm", choices=["C", "CR", "G", "GC"], default="CR")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--days", type=int, default=50)
    o = ap.parse_args()
    if o.cmd == "selftest":
        selftest()
    elif o.cmd == "digest":
        digest()
    else:
        run_plasticity(o.arm, o.seed, days=o.days)


if __name__ == "__main__":
    main()
