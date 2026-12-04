"""Second set: in and out of the oven, add a port and grow, prune the dedicated lanes.
Pass marks: pass_marks_series_B.txt. Uses lane_bench.py as a library; writes only to this folder.

usage: python -I -B -u build_on.py <job> [--seed 1] [--device cpu|cuda] [--out results] [--quick]
jobs:
  b1_straight            one sitting of 1,500 updates; saves the trained typing circuit
  b1_first               750 updates, then save everything and stop
  b1_second              new program: load, check the answers are unchanged, 750 more updates
  b1_second_no_notes     the same, with the trainer's own notes thrown away
  b2_a | b2_b | b2_c     add a picture port, pointer dials and new inner points to b1_straight's circuit, then
                         teach the pointer skill: a = alone, b = with typing practised alongside, c = old part frozen
  b3_text_dropout | b3_text_control
  b3_pic_half_dropout | b3_pic_half_control | b3_pic_quarter_dropout | b3_pic_quarter_control
"""
import argparse
import collections
import json
import math
import time
from pathlib import Path

import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # -I leaves the script's own folder off the path

import lane_bench as lb  # noqa: E402
from lane_bench import _logit  # noqa: E402


# ------------------------------------------------------------------------------------ helpers
def make_opt(net):
    return torch.optim.Adam([dict(g, base_lr=g["lr"]) for g in net.groups()])


def save_net(net, path, **extra):
    torch.save(dict(shape=(net.n_in, net.n_hid, net.n_out), state=net.state_dict(), **extra), path)


def load_net(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = lb.CircuitNet(*ck["shape"], seed=0, dev=dev)
    net.load_state_dict(ck["state"])
    return net, ck


def run_updates(net, opt, loss_fn, eval_fn, u0, u1, total, say, grad_mask=None, fixed_scale=None, eval_every=100):
    """Updates u0..u1 of a run planned for `total` updates; same order of steps as lane_bench.train."""
    curve, recent, t0 = [], collections.deque(maxlen=25), time.perf_counter()
    for u in range(u0, u1):
        if fixed_scale is None:
            frac = u / max(1, total)
            decay = 1.0 if frac < 0.8 else 0.5 * (1.0 + math.cos(math.pi * (frac - 0.8) / 0.2))
            scale = 0.1 + 0.9 * decay
        else:
            scale = fixed_scale
        for grp in opt.param_groups:
            grp["lr"] = grp["base_lr"] * scale
        if u % 10 == 0:
            net.refresh_rest()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(u)
        loss.backward()
        if grad_mask is not None:
            grad_mask()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append(float(loss.item()))
        if (u + 1) % eval_every == 0 or u + 1 == u1:
            net.refresh_rest()
            m = eval_fn()
            curve.append(dict(update=u + 1, loss=round(float(np.mean(recent)), 4), **m))
            say(f"    upd {u + 1:5d}/{total} loss={np.mean(recent):.4f} {m} | {time.perf_counter() - t0:.0f}s")
    return curve, round(time.perf_counter() - t0, 1)


@torch.no_grad()
def answers(net, task, length=4, n=512):
    """What the circuit types for a fixed set of unseen words, and the output voltages behind it."""
    gen = torch.Generator(device=task.dev).manual_seed(424242 + 97 * length)
    b = task.batch(n, gen, [length], True)
    raw = lb.forward_open(net, b["x"], lb.substeps(net, task))
    return net.to_logits(raw).argmax(-1).cpu(), raw.cpu()


class PortView:
    """One port of a bigger circuit: its own input lanes and its own output points."""

    def __init__(self, net, in_lo, out_lo, out_hi):
        self.net, self.in_lo, self.out_lo, self.out_hi, self.kind = net, in_lo, out_lo, out_hi, net.kind

    def prepare(self):
        self.net.prepare()

    def refresh_rest(self):
        self.net.refresh_rest()

    def start(self, B):
        return self.net.start(B)

    def beat(self, st, x, n_sub):
        return self.net.beat(st, F.pad(x, (self.in_lo, self.net.n_in - self.in_lo - x.shape[-1])), n_sub)

    def out(self, st):
        return self.net.out(st)[:, self.out_lo:self.out_hi]

    def to_logits(self, raw):
        return self.net.to_logits(raw)

    def to_dials(self, raw):
        return self.net.to_dials(raw)


# ------------------------------------------------------------------------------------ B1: the oven
def job_b1(a, stage, say):
    dev, seed, total = a.device, a.seed, a.updates
    half = total // 2
    task = lb.CopyTask(16, range(1, 7), dev, mark_len=4, extra_lens=(8, 10))
    pick = np.random.default_rng(seed).integers(0, 2, total + 1)
    out = Path(a.out)
    ck_half, ck_full = out / f"b1_half_s{seed}.pt", out / f"b1_straight_s{seed}.pt"
    res = dict(job=f"b1_{stage}", seed=seed, updates=total)

    if stage in ("straight", "first"):
        torch.manual_seed(seed)
        net = lb.CircuitNet(task.n_in, a.hid, task.n_out, seed, dev, lit=task.lit)
        gen = torch.Generator(device=dev).manual_seed(1000 + seed)
        opt = make_opt(net)
        u0, u1 = (0, total) if stage == "straight" else (0, half)
    else:
        net, ck = load_net(ck_half, dev)
        net.refresh_rest()
        pred, raw = answers(net, task)
        res["loaded_circuit_types_the_same_symbols"] = bool(torch.equal(pred, ck["answers"][0]))
        res["largest_output_voltage_difference"] = float((raw - ck["answers"][1]).abs().max())
        res["test_symbols_compared"] = int(pred.numel())
        say(f"  loaded: same symbols {res['loaded_circuit_types_the_same_symbols']}, "
            f"largest voltage difference {res['largest_output_voltage_difference']:.3g}")
        gen = torch.Generator(device=dev)
        gen.set_state(ck["gen"])
        opt = make_opt(net)
        if stage == "second":
            opt.load_state_dict(ck["opt"])
        u0, u1 = half, total

    def loss_fn(u):
        return task.train_loss(net, a.batch, gen, lb.substeps(net, task, pick[u]))

    curve, secs = run_updates(net, opt, loss_fn, lambda: task.quick_eval(net), u0, u1, total, say,
                              eval_every=50 if not a.quick else 5)
    net.refresh_rest()
    res.update(curve=curve, seconds=secs)
    if stage == "first":
        save_net(net, ck_half, opt=opt.state_dict(), gen=gen.get_state(), answers=answers(net, task))
        res["saved_file_mb"] = round(ck_half.stat().st_size / 1e6, 2)
    else:
        res["final"] = task.final_eval(net, n=64 if a.quick else 512)
    if stage == "straight":
        save_net(net, ck_full)
    return res


# ------------------------------------------------------------------------------------ B2: add a port and grow
def grow(old, add_in, add_hid, add_out, seed, dev, off, lit_new):
    """A bigger circuit holding the old one unchanged. Layout: [old lanes | new lanes][old inner | new inner]
    [old outputs | new outputs]. Links from new parts into old points start at `off`."""
    big = lb.CircuitNet(old.n_in + add_in, old.n_hid + add_hid, old.n_out + add_out, seed, dev)
    No, Nn = old.N, big.N
    i = torch.arange(No, device=dev)
    idx = torch.where(i < old.n_in, i, torch.where(i < old.n_in + old.n_hid, i + add_in, i + add_in + add_hid))
    gidx = torch.cat([idx, Nn + idx])
    old_node = torch.zeros(Nn, dtype=torch.bool, device=dev)
    old_node[idx] = True
    old_gate = torch.zeros(2 * Nn, dtype=torch.bool, device=dev)
    old_gate[gidx] = True
    new_cols = (~old_gate).nonzero().squeeze(1)
    g = torch.Generator(device=dev).manual_seed(seed + 500)
    new_in = torch.arange(old.n_in, old.n_in + add_in, device=dev)
    with torch.no_grad():
        for w, w_old in ((big.gc.w_up, old.gc.w_up), (big.gc.w_dn, old.gc.w_dn)):
            w[:, new_in] = _logit(0.3 / lit_new) + torch.randn(Nn, add_in, generator=g, device=dev, dtype=torch.float32)
            w[idx[:, None], new_cols[None, :]] = off                       # new parts -> old points: switched off
            w[idx[:, None], gidx[None, :]] = w_old                         # old links keep their values
        for name in ("a", "b"):
            getattr(big.gc, name)[gidx] = getattr(old.gc, name)
        for name in ("c", "w_bias", "w_leak"):
            getattr(big.gc, name)[idx] = getattr(old.gc, name)
        big.in_gain.copy_(old.in_gain)
        big.beta.copy_(old.beta)
    return big, old_node, old_gate


def freeze_old(net, old_node, old_gate):
    """After backward(): wipe the gradient of everything that belonged to the old circuit."""
    node_new, gate_new = (~old_node).to(torch.float64), (~old_gate).to(torch.float64)
    row_new = (~old_node).to(torch.float32)[:, None]

    def wipe():
        gc = net.gc
        for w in (gc.w_up, gc.w_dn):
            w.grad.mul_(row_new)                                           # an old point's incoming links never change
        for p in (gc.a, gc.b):
            p.grad.mul_(gate_new)
        for p in (gc.c, gc.w_bias, gc.w_leak):
            p.grad.mul_(node_new)
        for p in (net.in_gain, net.beta):
            if p.grad is not None:
                p.grad.zero_()
    return wipe


def job_b2(a, variant, say):
    dev, seed, U = a.device, a.seed, (a.updates * 2) // 3                  # 1,000 updates at the default budget
    out = Path(a.out)
    old, _ = load_net(out / f"b1_straight_s{seed}.pt", dev)
    type_task = lb.CopyTask(16, range(1, 7), dev, mark_len=4, extra_lens=(8, 10))
    ptr_task = lb.PointerTask(False, dev)
    n = 64 if a.quick else 512
    old.refresh_rest()
    res = dict(job=f"b2_{variant}", seed=seed, updates=U, typing_before_surgery=type_task.final_eval(old, n=n),
               links_before=old.size())
    pred_before, _ = answers(old, type_task)

    off = -30.0 if variant == "c" else -8.5
    net, old_node, old_gate = grow(old, ptr_task.n_in, 128, ptr_task.n_out, seed, dev, off, ptr_task.lit)
    typing = PortView(net, 0, 0, type_task.n_out)
    pointer = PortView(net, type_task.n_in, type_task.n_out, type_task.n_out + ptr_task.n_out)
    net.refresh_rest()
    pred_surgery, _ = answers(typing, type_task)
    res.update(links_after=net.size(), new_links_start_at=off,
               typing_after_surgery=type_task.final_eval(typing, n=n),
               pointer_after_surgery=ptr_task.test(pointer, 2 * n),
               same_typed_symbols_before_and_after_surgery_pct=round(100.0 * float((pred_before == pred_surgery).float().mean()), 2))
    say(f"  after surgery: typing {res['typing_after_surgery']['test']['4']} (before {res['typing_before_surgery']['test']['4']})")

    gen = torch.Generator(device=dev).manual_seed(2000 + seed)
    pick = np.random.default_rng(seed + 1).integers(0, 2, U + 1)
    opt = make_opt(net)

    def loss_fn(u):
        n_sub = (2, 4)[int(pick[u])]
        loss = ptr_task.train_loss(pointer, a.batch, gen, n_sub)
        if variant == "b":                                                 # the old skill practised in every update
            loss = loss + type_task.train_loss(typing, a.batch, gen, n_sub)
        return loss

    def eval_fn():
        return {**ptr_task.quick_eval(pointer), "typing_words_right_pct": type_task.quick_eval(typing)["words_right_pct"]}

    wipe = freeze_old(net, old_node, old_gate) if variant == "c" else None
    curve, secs = run_updates(net, opt, loss_fn, eval_fn, 0, U, U, say, grad_mask=wipe, eval_every=100 if not a.quick else 5)
    net.refresh_rest()
    pred_end, _ = answers(typing, type_task)
    res.update(curve=curve, seconds=secs, typing_final=type_task.final_eval(typing, n=n),
               pointer_final=ptr_task.final_eval(pointer, n=2 * n),
               same_typed_symbols_after_surgery_and_at_end_pct=round(100.0 * float((pred_surgery == pred_end).float().mean()), 2))
    return res


# ------------------------------------------------------------------------------------ B3: prune the dedicated lanes
class CopyBoth(lb.CopyTask):
    """Copy-typing with a per-symbol port plus a squeezed copy on a general lane (pulse) or 4 on/off lanes (binary)."""

    def __init__(self, K, lens, dev, general="pulse", **kw):
        super().__init__(K, lens, dev, enc="both", **kw)
        self.general = general
        if general == "binary":
            self.sym_lanes = K + self.nb
            self.n_in = self.sym_lanes + 1

    def encode(self, sym, in_word, port_on, general_on):
        if self.general == "pulse":
            return super().encode(sym, in_word, port_on, general_on)
        B, T = sym.shape
        on = in_word.float()
        lab = (F.one_hot(sym, self.K).float() * on[..., None])[:, :, None, :].expand(B, T, self.S, self.K)
        bits = (((sym + 1)[..., None] >> torch.arange(self.nb, device=self.dev)) & 1).float() * on[..., None]
        return torch.cat([lab * port_on[:, None, None, None], bits[:, :, None, :].expand(B, T, self.S, self.nb) * general_on], -1)


class GeneralPointerTask(lb.PointerTask):
    """The pointer task with the 128 pixel lanes (the port) plus a lower-detail copy of both pictures (general lanes)."""

    def __init__(self, dev, g, port_p):
        super().__init__(False, dev)
        self.g, self.port_p, self.port_now = g, port_p, port_p
        self.n_px = 2 * self.G * self.G
        self.n_in = self.n_px + 2 * g * g
        self.norm = {4: 2.4, 2: 3.1}[g]                                    # the most one block can hold, so a lane spans 0..1

    def squeeze(self, img):
        B, k = img.shape[0], self.G // self.g
        pooled = F.avg_pool2d(img.view(B, 1, self.G, self.G), k) * (k * k) / self.norm
        return pooled.clamp(max=1.0).reshape(B, self.g * self.g)

    def sample(self, B, gen, held):
        b = super().sample(B, gen, held)
        b["port_on"] = (torch.rand(B, generator=gen, device=self.dev) < self.port_now).float()[:, None]
        return b

    def roll(self, net, b, n_sub, controller=None):
        net.prepare()
        p = b["start"]
        st = net.start(p.shape[0])
        small = self.squeeze(b["img"])
        path = []
        for t in range(self.T):
            if controller is None:
                dot = lb.render(p, 0.7, self.G)
                x = torch.cat([b["img"] * b["port_on"], dot * b["port_on"], small, self.squeeze(dot)], 1)
                st = net.beat(st, x, n_sub)
                d = net.to_dials(net.out(st))
            else:
                d = controller(p, b)
            p = (p + self.vmax * (2.0 * d - 1.0)).clamp(0.0, self.G - 1.0)
            path.append(p)
        return torch.stack(path, 1)

    def view(self, net, port, n):
        self.port_now = port
        r = self.test(net, n)
        self.port_now = self.port_p
        return r


def cut_lanes(net, lanes):
    """Delete every link that listens to these input lanes (both gate banks)."""
    m = net.gc.mask_up.clone()
    before = int(m.sum().item()) * 2
    m[:, lanes] = 0.0
    m[:, net.N + lanes] = 0.0
    net.gc.mask_up = m
    net.gc.mask_dn = m
    return before, int(m.sum().item()) * 2


@torch.no_grad()
def kept_conductances(net):
    m = net.gc.mask_up.bool()
    return torch.cat([torch.sigmoid(net.gc.w_up)[m], torch.sigmoid(net.gc.w_dn)[m]]).double()


def job_b3(a, kind, regime, say):
    dev, seed, U = a.device, a.seed, a.updates
    # "alone" (added after seeing seed 1, not part of the pass marks): the dedicated lanes are never on,
    # so the circuit only ever has the general copy. It shows the most the general copy can give by itself.
    port_p = {"dropout": 0.5, "control": 1.0, "alone": 0.0}[regime]
    n = 64 if a.quick else 512
    torch.manual_seed(seed)
    if kind.startswith("text"):
        general = "binary" if kind == "text4" else "pulse"
        task = CopyBoth(8, range(1, 5), dev, general=general, S=8, port_p=port_p, mark_len=3)
        lanes = torch.arange(0, 8, device=dev)
        key = "words_right_pct"

        def score(port):
            return task.test(net, 3, n, port_p=port)

        def loss_at(port):
            b = task.batch(a.batch, gen, task.lens, held=False, port_p=port)
            return task.loss(net, lb.forward_open(net, b["x"], task.S), b)

        def quick():
            return {"port_off_words_right_pct": score(0.0)[key], "both_on_words_right_pct": score(1.0)[key]}
    else:
        task = GeneralPointerTask(dev, 4 if "half" in kind else 2, port_p)
        lanes = torch.arange(0, task.n_px, device=dev)
        key = "on_target_pct"

        def score(port):
            return task.view(net, port, 2 * n)

        def loss_at(port):
            task.port_now = port
            loss = task.train_loss(net, a.batch, gen, (2, 4)[int(pick[min(step[0], U)])])
            task.port_now = task.port_p
            return loss

        def quick():
            r0, r1 = task.view(net, 0.0, n), task.view(net, 1.0, n)
            return {"port_off_on_target_pct": r0[key], "port_off_end_distance": r0["mean_end_distance_cells"],
                    "both_on_on_target_pct": r1[key]}

    net = lb.CircuitNet(task.n_in, a.hid, task.n_out, seed, dev, lit=task.lit)
    gen = torch.Generator(device=dev).manual_seed(1000 + seed)
    pick = np.random.default_rng(seed).integers(0, 2, U + 1)
    step = [0]
    opt = make_opt(net)

    def train_loss(u):
        step[0] = u
        return loss_at(port_p)

    say(f"[b3 {kind} {regime} s{seed}] lanes in {task.n_in}, dedicated lanes {len(lanes)}, links {net.size():,}")
    curve, secs = run_updates(net, opt, train_loss, quick, 0, U, U, say, eval_every=100 if not a.quick else 5)
    net.refresh_rest()
    res = dict(job=f"b3_{kind}_{regime}", seed=seed, updates=U, lanes_in=task.n_in, dedicated_lanes=int(len(lanes)),
               general_lanes=task.n_in - int(len(lanes)) - (1 if kind.startswith("text") else 0),
               curve=curve, seconds=secs, score_name=key)
    res["before_cut_everything_on"] = score(1.0)
    res["dedicated_lanes_switched_off"] = score(0.0)
    links_before, links_after = cut_lanes(net, lanes)
    net.refresh_rest()
    res["dedicated_lanes_cut_out"] = score(0.0)
    res["links_before_cut"], res["links_deleted"], res["links_kept"] = links_before, links_before - links_after, links_after
    g0 = kept_conductances(net)

    top = 4 if a.quick else 150                                            # short top-up, general lanes only
    opt2 = make_opt(net)

    def top_loss(u):
        step[0] = u
        return loss_at(0.0)

    top_curve, top_secs = run_updates(net, opt2, top_loss, quick, 0, top, top, say, fixed_scale=0.25,
                                      eval_every=50 if not a.quick else 2)
    net.refresh_rest()
    g1 = kept_conductances(net)
    res["after_top_up"] = score(0.0)
    res["top_up"] = dict(updates=top, seconds=top_secs, curve=top_curve,
                         mean_conductance_of_kept_links=float(g0.mean()),
                         mean_change_of_kept_links=float((g1 - g0).abs().mean()),
                         kept_links_changed_by_more_than_0p01_pct=round(100.0 * float(((g1 - g0).abs() > 0.01).double().mean()), 3),
                         match_before_after=round(float(torch.corrcoef(torch.stack([g0, g1]))[0, 1]), 5))
    b, c, t = res["before_cut_everything_on"][key], res["dedicated_lanes_cut_out"][key], res["after_top_up"][key]
    res["kept_after_cut_pct_of_score"] = round(100.0 * c / max(b, 1e-9), 1)
    res["after_top_up_minus_before_points"] = round(t - b, 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.quick:
        a.updates, a.hid, a.batch = 24, 48, 32
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    Path(a.out).mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    job = a.job
    say(f"[{job} s{a.seed}] device {a.device}")
    if job.startswith("b1_"):
        res = job_b1(a, job[3:], say)
    elif job.startswith("b2_"):
        res = job_b2(a, job[3:], say)
    elif job.startswith("b3_"):
        kind, regime = job[3:].rsplit("_", 1)
        res = job_b3(a, kind, regime, say)
    else:
        raise ValueError(job)
    path = Path(a.out) / f"{job}_s{a.seed}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    brief = {k: v for k, v in res.items() if k not in ("curve", "top_up")}
    say(f"  => [{job} s{a.seed}] {json.dumps(brief)[:1500]}")
    say("exit=0")


if __name__ == "__main__":
    main()
