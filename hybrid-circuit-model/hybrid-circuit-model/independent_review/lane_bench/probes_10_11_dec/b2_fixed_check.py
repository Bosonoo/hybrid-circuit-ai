"""Fixed-start check of Series B2 (modular growth / surgery with --rest-every 0).
Original Series B (build_on.py) ran before the Dec 5 fixed-start fix, when refresh_rest() every 10 updates caused
catastrophic bistable flips. This quick probe trains a fixed-start typing circuit (1,500 upd, --rest-every 0),
grows it with the 128-lane picture port + 128 new inner points + 2 pointer dials, and tests:
  - b2_b_fixed: joint rehearsal of typing + pointer (1,000 upd, fixed rest)
  - b2_c_fixed: old circuit frozen (off=-30.0, fixed rest, 1,000 upd)
Saves results to results/write_and_seal/b2_fixed_check.json (no .pt files saved inside repo).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LB = HERE.parent
sys.path.insert(0, str(LB))

import build_on as bo  # noqa: E402
import lane_bench as lb  # noqa: E402

OUT = LB / "results" / "write_and_seal"


def run_updates_fixed(net, opt, loss_fn, eval_fn, total, say, grad_mask=None, eval_every=200):
    """Exact same schedule as build_on.run_updates, EXCEPT rest state is NEVER recomputed after init."""
    curve, recent, t0 = [], [], time.perf_counter()
    for u in range(total):
        frac = u / max(1, total)
        decay = 1.0 if frac < 0.8 else 0.5 * (1.0 + np.cos(np.pi * (frac - 0.8) / 0.2))
        scale = 0.1 + 0.9 * decay
        for grp in opt.param_groups:
            grp["lr"] = grp["base_lr"] * scale
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(u)
        loss.backward()
        if grad_mask is not None:
            grad_mask()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append(float(loss.item()))
        if (u + 1) % eval_every == 0 or u + 1 == total:
            m = eval_fn()
            curve.append(dict(update=u + 1, loss=round(float(np.mean(recent)), 4), **m))
            recent = []
            say(f"    upd {u + 1:4d}/{total} loss={curve[-1]['loss']:.4f} {m} | {time.perf_counter() - t0:.0f}s")
    return curve, round(time.perf_counter() - t0, 1)


def main():
    torch.set_num_threads(2)
    dev, seed = "cpu", 1
    say = lambda msg: print(msg, flush=True)  # noqa: E731
    type_task = lb.CopyTask(16, range(1, 7), dev, mark_len=4, extra_lens=(8, 10))
    ptr_task = lb.PointerTask(False, dev)

    # 1. Train base typing circuit with FIXED rest (1,500 updates, batch 128)
    say("=== Training base typing circuit (1,500 upd, fixed rest) ===")
    torch.manual_seed(seed)
    base = lb.CircuitNet(type_task.n_in, 256, type_task.n_out, seed, dev, lit=type_task.lit)
    base.refresh_rest()                                    # fixed once at update 0!
    gen = torch.Generator(device=dev).manual_seed(1000 + seed)
    pick = np.random.default_rng(seed).integers(0, 2, 1501)
    opt = bo.make_opt(base)
    c_base, s_base = run_updates_fixed(
        base, opt,
        lambda u: type_task.train_loss(base, 128, gen, lb.substeps(base, type_task, pick[u])),
        lambda: type_task.quick_eval(base), 1500, say, eval_every=300)
    base_eval = type_task.final_eval(base, n=512)
    pred_before, _ = bo.answers(base, type_task)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    base_rest = base.rest.clone()
    say(f"Base fixed-start typing L4: {base_eval['test']['4']}")

    results = dict(base_seconds=s_base, base_typing=base_eval, variants={})
    for variant, off in (("b_rehearsal", -8.5), ("c_frozen", -30.0)):
        say(f"\n=== Surgery variant {variant} (off={off}, 1,000 upd, fixed rest) ===")
        old = lb.CircuitNet(type_task.n_in, 256, type_task.n_out, seed, dev, lit=type_task.lit)
        old.load_state_dict(base_state)
        old.rest = base_rest.clone()
        net, old_node, old_gate = bo.grow(old, ptr_task.n_in, 128, ptr_task.n_out, seed, dev, off, ptr_task.lit)
        # Keep exact old resting voltages on old nodes; settle new nodes once at 0.5 V
        with torch.no_grad():
            net.refresh_rest()
            idx_old = old_node.nonzero().squeeze(1)
            net.rest[:, idx_old] = base_rest
        typing = bo.PortView(net, 0, 0, type_task.n_out)
        pointer = bo.PortView(net, type_task.n_in, type_task.n_out, type_task.n_out + ptr_task.n_out)
        pred_surg, _ = bo.answers(typing, type_task)
        same_surg = round(100.0 * float((pred_before == pred_surg).float().mean()), 2)
        t_surg = type_task.final_eval(typing, n=512)
        say(f"  after surgery: typing L4={t_surg['test']['4']['words_right_pct']}%, same_symbols={same_surg}%")

        gen2 = torch.Generator(device=dev).manual_seed(2000 + seed)
        pick2 = np.random.default_rng(seed + 1).integers(0, 2, 1001)
        opt2 = bo.make_opt(net)

        def loss_fn(u, vname=variant, p_=pointer, t_=typing, g_=gen2, pk_=pick2):
            n_sub = (2, 4)[int(pk_[u])]
            loss = ptr_task.train_loss(p_, 128, g_, n_sub)
            if vname == "b_rehearsal":
                loss = loss + type_task.train_loss(t_, 128, g_, n_sub)
            return loss

        wipe = bo.freeze_old(net, old_node, old_gate) if variant == "c_frozen" else None
        curve, secs = run_updates_fixed(
            net, opt2, loss_fn,
            lambda p_=pointer, t_=typing: {**ptr_task.quick_eval(p_), "typing_L4": t_ and type_task.quick_eval(t_)["words_right_pct"]},
            1000, say, grad_mask=wipe, eval_every=200)
        pred_end, _ = bo.answers(typing, type_task)
        same_end = round(100.0 * float((pred_surg == pred_end).float().mean()), 2)
        t_fin = type_task.final_eval(typing, n=512)
        p_fin = ptr_task.final_eval(pointer, n=1024)
        results["variants"][variant] = dict(
            off=off, seconds=secs,
            same_symbols_after_surgery_pct=same_surg,
            same_symbols_surgery_to_end_pct=same_end,
            typing_after_surgery=t_surg, typing_final=t_fin, pointer_final=p_fin, curve=curve,
        )
        say(f"  FINAL {variant}: typing={t_fin}, pointer={p_fin}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "b2_fixed_check.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    say("saved b2_fixed_check.json\nexit=0")


if __name__ == "__main__":
    main()
