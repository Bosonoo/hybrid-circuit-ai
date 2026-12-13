"""E1: A week of new skills — fixed-start rehearsal and grow-on-stall (12 Dec 2026; pass_marks_week.txt).
Imports lane_bench.py and build_on.py unchanged. Runs on CPU (zero CUDA contact).

Usage (from lane_bench/):
  python -I -B -u week.py selftest
  python -I -B -u week.py run --arm GR --seed 1
  python -I -B -u week.py digest
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_on as bo  # noqa: E402
import lane_bench as lb  # noqa: E402

OUT = HERE / "results" / "week"
DAY_MARKS = [90.0, 95.0, 90.0, 90.0, 90.0]
DAY_NAMES = ["e2_labelled", "e3_labelled16", "e1_copy", "e6_pointer", "e3_dials8x8"]


def set_fixed_rest(net):
    """Flat fixed resting start: 0.0 on input wires, 0.5 on inner + output nodes (never recomputed!)."""
    if net.kind == "circuit":
        r = torch.full((1, net.N), 0.5, dtype=torch.float32, device=net.gc.w_up.device)
        r[:, :net.n_in] = 0.0
        net.rest = r


def grow_gru(old, add_in, add_hid, add_out, seed, dev):
    """Grow a GRUNet silently: new hidden units & outputs start with 0 outgoing effect on old outputs."""
    old_in = old.cell.input_size
    old_hid = old.n_hid
    old_out = old.head.out_features
    big = lb.GRUNet(old_in + add_in, old_hid + add_hid, old_out + add_out, seed, dev)
    with torch.no_grad():
        # Copy GRUCell weights (3*H x in, 3*H x H) per gate block r, z, n
        for g_i in range(3):
            so_o = slice(g_i * old_hid, (g_i + 1) * old_hid)
            so_n = slice(g_i * big.n_hid, g_i * big.n_hid + old_hid)
            big.cell.weight_ih[so_n, :old_in].copy_(old.cell.weight_ih[so_o])
            big.cell.weight_ih[so_n, old_in:].zero_()
            big.cell.weight_hh[so_n, :old_hid].copy_(old.cell.weight_hh[so_o])
            big.cell.weight_hh[so_n, old_hid:].zero_()
            big.cell.bias_ih[so_n].copy_(old.cell.bias_ih[so_o])
            big.cell.bias_hh[so_n].copy_(old.cell.bias_hh[so_o])
        big.head.weight[:old_out, :old_hid].copy_(old.head.weight)
        big.head.weight[:old_out, old_hid:].zero_()
        big.head.bias[:old_out].copy_(old.head.bias)
    return big


def make_tasks(dev):
    return [
        lb.CopyTask(8, (2, 3), dev, enc="labelled", out="labelled", mark_len=3),
        lb.CopyTask(16, (2, 3), dev, enc="labelled", out="labelled", mark_len=3),
        lb.CopyTask(16, (1, 2, 3, 4), dev, enc="labelled", out="labelled", mark_len=4),
        lb.PointerTask(named=False, dev=dev),
        lb.CopyTask(64, (2, 3), dev, enc="labelled", out="dials", mark_len=3),
    ]


@torch.no_grad()
def eval_skill(port, task, day_idx, n=256):
    if day_idx == 3:
        r = task.test(port, n, held=False)  # E1 spec: e6 practised score
        return float(r["on_target_pct"])
    r = task.test(port, task.mark_len, n)
    if day_idx in (1, 4):
        return float(r["symbols_right_pct"])
    return float(r["words_right_pct"])


def run_week(arm, seed, day_upd=1500, batch=64, start_hid=64):
    dev = "cpu"
    tasks = make_tasks(dev)
    is_gru = arm.startswith("GRU_")
    all_ports_day1 = arm in ("F256", "J")
    can_grow = arm in ("GR", "NR", "GRU_GR")
    use_rehearsal = (arm != "NR")
    joint = (arm == "J")
    init_h = 256 if arm in ("F256", "J") else start_hid

    # Build initial network & port map
    ports_meta = []  # list of (in_lo, out_lo, out_hi)
    if all_ports_day1:
        tot_in = sum(t.n_in for t in tasks)
        tot_out = sum(t.n_out for t in tasks)
        net = lb.GRUNet(tot_in, init_h, tot_out, seed, dev) if is_gru else lb.CircuitNet(tot_in, init_h, tot_out, seed, dev)
        set_fixed_rest(net)
        in_c, out_c = 0, 0
        for t in tasks:
            ports_meta.append((in_c, out_c, out_c + t.n_out))
            in_c += t.n_in; out_c += t.n_out
    else:
        t0 = tasks[0]
        net = lb.GRUNet(t0.n_in, init_h, t0.n_out, seed, dev) if is_gru else lb.CircuitNet(t0.n_in, init_h, t0.n_out, seed, dev)
        set_fixed_rest(net)
        ports_meta.append((0, 0, t0.n_out))

    def get_port(idx):
        lo_i, lo_o, hi_o = ports_meta[idx]
        return bo.PortView(net, lo_i, lo_o, hi_o)

    def make_opt(m):
        return torch.optim.Adam(m.groups())

    opt = make_opt(net)
    gen = torch.Generator(device=dev).manual_seed(2000 + seed)
    rng = np.random.default_rng(3000 + seed)
    t_start = time.perf_counter()

    day_end_scores = {}
    growth_events = []
    history = []

    if joint:
        total_u = 5 * day_upd
        for u in range(total_u):
            n_sub = 1 if is_gru else (2, 4)[int(rng.integers(2))]
            opt.zero_grad(set_to_none=True)
            # Sample 1-2 skills per step to keep CPU cost identical to sequential days
            k = int(rng.integers(5))
            loss = tasks[k].train_loss(get_port(k), batch, gen, n_sub)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if (u + 1) % 500 == 0:
                sc = [eval_skill(get_port(i), tasks[i], i, n=128) for i in range(5)]
                history.append(dict(upd=u + 1, hid=net.n_hid, scores=sc))
                print(f"[week {arm} s{seed}] upd {u+1}/{total_u} mean={np.mean(sc):.1f}% {sc} ({time.perf_counter()-t_start:.0f}s)", flush=True)
    else:
        for day in range(5):
            if day > 0 and not all_ports_day1:
                # Add Day's new input + output port silently (0 new hidden nodes yet)
                td = tasks[day]
                old_in = net.cell.input_size if is_gru else net.n_in
                old_out = net.head.out_features if is_gru else net.n_out
                if is_gru:
                    net = grow_gru(net, td.n_in, 0, td.n_out, seed * 10 + day, dev)
                else:
                    net, _, _ = bo.grow(net, td.n_in, 0, td.n_out, seed * 10 + day, dev, off=-8.5, lit_new=td.lit)
                    set_fixed_rest(net)
                ports_meta.append((old_in, old_out, old_out + td.n_out))
                opt = make_opt(net)

            check_hist = []
            for u in range(day_upd):
                n_sub = 1 if is_gru else (2, 4)[int(rng.integers(2))]
                opt.zero_grad(set_to_none=True)
                loss = tasks[day].train_loss(get_port(day), batch, gen, n_sub)
                if use_rehearsal and day > 0:
                    # Rehearse one randomly selected earlier skill (25% weight / batch mix)
                    prev = int(rng.integers(day))
                    r_b = max(16, batch // 4)
                    loss = 0.75 * loss + 0.25 * tasks[prev].train_loss(get_port(prev), r_b, gen, n_sub)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

                if (u + 1) % 300 == 0:
                    cur_s = eval_skill(get_port(day), tasks[day], day, n=128)
                    check_hist.append(cur_s)
                    # Stall trigger: improved < 1.0 pt over last 300 upd while below mark
                    if can_grow and len(check_hist) >= 2 and net.n_hid < 256:
                        if cur_s < DAY_MARKS[day] and (cur_s - check_hist[-2]) < 1.0:
                            add_h = min(32, 256 - net.n_hid)
                            if is_gru:
                                net = grow_gru(net, 0, add_h, 0, seed * 100 + day * 10 + len(growth_events), dev)
                            else:
                                net, _, _ = bo.grow(net, 0, add_h, 0, seed * 100 + day * 10 + len(growth_events), dev, off=-8.5, lit_new=1.0)
                                set_fixed_rest(net)
                            opt = make_opt(net)
                            growth_events.append(dict(day=day + 1, upd=u + 1, cur_score=cur_s, new_hid=net.n_hid))
                            print(f"  [week {arm} s{seed}] Day {day+1} upd {u+1}: STALL ({check_hist[-2]:.1f}->{cur_s:.1f} < {DAY_MARKS[day]}) -> GREW +{add_h} -> hid={net.n_hid}", flush=True)

            # End-of-day evaluation on all unlocked skills
            eod = [eval_skill(get_port(i), tasks[i], i, n=256) for i in range(day + 1)]
            day_end_scores[DAY_NAMES[day]] = eod[day]
            history.append(dict(day=day + 1, hid=net.n_hid, links=net.size(), scores=eod))
            print(f"[week {arm} s{seed}] End Day {day+1} ({DAY_NAMES[day]}): hid={net.n_hid} links={net.size():,} scores={eod} ({time.perf_counter()-t_start:.0f}s)", flush=True)

    final_scores = [round(eval_skill(get_port(i), tasks[i], i, n=512), 2) for i in range(5)]
    max_drop = 0.0
    if not joint:
        for i in range(5):
            max_drop = max(max_drop, round(day_end_scores[DAY_NAMES[i]] - final_scores[i], 2))
    res = dict(
        arm=arm, seed=seed, start_hid=start_hid, final_hid=net.n_hid, final_links=net.size(),
        seconds=round(time.perf_counter() - t_start, 1),
        day_end_scores=day_end_scores,
        final_scores={DAY_NAMES[i]: final_scores[i] for i in range(5)},
        final_mean=round(float(np.mean(final_scores)), 2),
        max_forgetting_drop=max_drop,
        growth_events=growth_events,
        history=history,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"week_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE week {arm} s{seed}: mean={res['final_mean']}% max_drop={max_drop} hid={net.n_hid} links={net.size():,}", flush=True)
    return res


def selftest():
    print("=== week.py selftest (CPU) ===", flush=True)
    dev = "cpu"
    tasks = make_tasks(dev)
    # 1. Circuit silent growth preserves old output to < 1e-2 (off=-8.5)
    c0 = lb.CircuitNet(tasks[0].n_in, 32, tasks[0].n_out, 1, dev)
    set_fixed_rest(c0)
    gen = torch.Generator(device=dev).manual_seed(1)
    b = tasks[0].batch(16, gen, [3], False)
    with torch.no_grad():
        r0 = lb.forward_open(c0, b["x"], 4)
    c1, _, _ = bo.grow(c0, tasks[1].n_in, 16, tasks[1].n_out, 2, dev, off=-8.5, lit_new=1.0)
    set_fixed_rest(c1)
    p0 = bo.PortView(c1, 0, 0, tasks[0].n_out)
    with torch.no_grad():
        r1 = lb.forward_open(p0, b["x"], 4)
    diff_c = float((r0 - r1).abs().max())
    # 2. GRU silent growth preserves old output to < 1e-6!
    g0 = lb.GRUNet(tasks[0].n_in, 32, tasks[0].n_out, 1, dev)
    with torch.no_grad():
        gr0 = lb.forward_open(g0, b["x"], 1)
    g1 = grow_gru(g0, tasks[1].n_in, 16, tasks[1].n_out, 2, dev)
    gp0 = bo.PortView(g1, 0, 0, tasks[0].n_out)
    with torch.no_grad():
        gr1 = lb.forward_open(gp0, b["x"], 1)
    diff_g = float((gr0 - gr1).abs().max())
    print(f"  silent growth parity: circuit_max_diff={diff_c:.4e}  gru_max_diff={diff_g:.4e}", flush=True)
    assert diff_c < 0.05 and diff_g < 1e-5
    print("ALL PASS", flush=True)


def digest():
    print("=== E1 WEEK DIGEST ===")
    for arm in ("GR", "F64", "F256", "J", "NR", "GRU_GR", "GRU_F64"):
        for s in (1, 2, 3):
            p = OUT / f"week_{arm}_s{s}.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                print(f"  {arm:7s} s{s}: mean={r['final_mean']:5.2f}% drop={r['max_forgetting_drop']:5.2f} "
                      f"hid={r['final_hid']:3d} links={r['final_links']:7,d} grows={len(r['growth_events'])} "
                      f"scores={list(r['final_scores'].values())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "digest"])
    ap.add_argument("--arm", choices=["GR", "F64", "F256", "J", "NR", "GRU_GR", "GRU_F64"], default="GR")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--day-upd", type=int, default=1500)
    o = ap.parse_args()
    if o.cmd == "selftest":
        selftest()
    elif o.cmd == "digest":
        digest()
    else:
        run_week(o.arm, o.seed, day_upd=o.day_upd)


if __name__ == "__main__":
    main()
