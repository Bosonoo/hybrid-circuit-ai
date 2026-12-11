"""Local data-scaling (25% / 50% / 100% TinyStories) and FP32/TF32/BF16 precision check (11 December 2026).
Pass marks and predictions: pass_marks_scaling.txt.

Strictly local data (~/Documents/data/tinystories/TinyStories-valid.txt, locked 90/10 split via lang.chars.split_text;
zero external downloads). Imports locked lang/ and model/ files unchanged.

Arms (matched ~2.06M active trainable parameters, pure next-char LM):
  L2   4-layer 2-gate CMOS ConductanceLayer stack (layered.py physics, exact parallel scan, W=262)
  GRU  1-layer GRULM (lang/baselines.py, matched H via matched_hidden)

Usage (from lane_bench/):
  python -I -B -u scaling_check.py selftest
  python -I -B -u scaling_check.py run --arm L2 --frac 1.0 --prec fp32 --seed 1 [--gpu-mem-gb 3.0]
  python -I -B -u scaling_check.py run --arm GRU --frac 0.25 --seed 1 [--gpu-mem-gb 2.0]
  python -I -B -u scaling_check.py digest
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
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import layered as ly  # noqa: E402
import talk  # noqa: E402
from lang.baselines import GRULM, matched_hidden  # noqa: E402
from lang.chars import Vocab, load_text, split_text, stream_batches  # noqa: E402
from model.circuit import K_MAX  # noqa: E402

OUT = HERE / "results" / "scaling"
TEXT_PATH = Path.home() / "Documents" / "data" / "tinystories" / "TinyStories-valid.txt"
LN2 = math.log(2.0)


class L2LM(nn.Module):
    """4-layer 2-gate CMOS ConductanceLayer language model with exact parallel scan (zero notebook)."""

    def __init__(self, V, seed=1, dev="cuda", width=262, matmul_dtype=None):
        super().__init__()
        self.V, self.W, self.gpn, self.matmul_dtype = V, width, 2, matmul_dtype
        torch.manual_seed(seed)
        self.in_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=dev))
        self.in_c = nn.Parameter(torch.full((V,), -8.0, dtype=torch.float64, device=dev))
        self.in_leak = nn.Parameter(torch.full((V,), math.log(0.9 / 0.1), dtype=torch.float64, device=dev))

        # 4 causal layers: each sees inputs + all earlier layers (exact layered.py L2 topology, without recall lanes)
        self.L1 = ly.ConductanceLayer(V, width, 2, seed * 100 + 1, dev, rise_only_first=V, log_cap=True)
        self.L2 = ly.ConductanceLayer(V + width, width, 2, seed * 100 + 2, dev, rise_only_first=V, log_cap=True)
        self.L3 = ly.ConductanceLayer(V + 2 * width, width, 2, seed * 100 + 3, dev, rise_only_first=V, log_cap=True)
        self.L4 = ly.ConductanceLayer(V + 3 * width, width, 2, seed * 100 + 4, dev, rise_only_first=V, log_cap=True)
        self.Lout = ly.ConductanceLayer(V + 4 * width, V, 2, seed * 100 + 5, dev, rise_only_first=V, log_cap=True)

        # Complementary rising/falling gates per bank (inputs rising-only, sharp identity)
        g = torch.Generator(device=dev).manual_seed(seed * 100 + 9)
        self.banks = nn.ModuleList()
        for idx, sz in enumerate((V, width, width, width, width)):
            if idx == 0:
                a_p = torch.full((sz,), 12.0, dtype=torch.float64, device=dev)
                b_p = torch.full((sz,), -6.0, dtype=torch.float64, device=dev)
                a_n = torch.full((sz,), -12.0, dtype=torch.float64, device=dev)
                b_n = torch.full((sz,), 6.0, dtype=torch.float64, device=dev)
            else:
                r1 = torch.rand(sz, generator=g, device=dev, dtype=torch.float64)
                r2 = torch.rand(sz, generator=g, device=dev, dtype=torch.float64)
                r3 = torch.rand(sz, generator=g, device=dev, dtype=torch.float64)
                r4 = torch.rand(sz, generator=g, device=dev, dtype=torch.float64)
                a_p = 6.0 + 6.0 * r1
                b_p = -a_p * (0.45 + 0.33 * r2)
                a_n = -(6.0 + 6.0 * r3)
                b_n = -a_n * (0.22 + 0.33 * r4)
            mod = nn.Module()
            mod.a = nn.Parameter(torch.cat([a_p, a_n]))
            mod.b = nn.Parameter(torch.cat([b_p, b_n]))
            self.banks.append(mod)

    def active_trainable_count(self):
        tot = 2 + 2 * self.V  # in_gain, beta, in_c, in_leak
        for lay in (self.L1, self.L2, self.L3, self.L4, self.Lout):
            tot += 2 * int(lay.mask.sum().item()) + 3 * lay.width
        tot += 2 * self.V + 4 * (4 * self.W)  # bank 0 rising-only (2*V), banks 1..4 rising+falling (4*W each)
        return tot

    def start(self, B, dtype=torch.float32):
        dev = self.in_gain.device
        return dict(
            v_in=torch.zeros(B, self.V, dtype=dtype, device=dev),
            v1=torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            v2=torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            v3=torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            v4=torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            vo=torch.full((B, self.V), 0.5, dtype=dtype, device=dev),
        )

    def _gate_mid(self, v_all, bank_idx):
        v_mid = 0.5 * (v_all[:, :-1, :] + v_all[:, 1:, :])
        dt = v_mid.dtype
        bk = self.banks[bank_idx]
        a, b = bk.a.to(dt), bk.b.to(dt)
        d = v_mid.shape[-1]
        s_p = torch.sigmoid(v_mid * a[:d] + b[:d])
        s_n = torch.sigmoid(v_mid * a[d:] + b[d:])
        return s_p, s_n

    def _run_layer(self, layer, vs_list, idxs, v0, dt, dtype):
        ps, ns = [], []
        for va, idx in zip(vs_list, idxs):
            sp, sn = self._gate_mid(va, idx)
            ps.append(sp); ns.append(sn)
        s_mid = torch.cat(ps + ns, dim=-1)
        return layer.forward_scan(s_mid, v0, dt, dtype=dtype, matmul_dtype=self.matmul_dtype)

    def forward_seq(self, x, st, S, dt, ckpt=True, dtype=torch.float32):
        """Run exact parallel scan over x: (B, T) starting from state st; returns (logits (B, T, V), new_st)."""
        B, T = x.shape
        N = T * S
        I_c = F.one_hot(x, self.V).to(dtype) * (K_MAX * torch.sigmoid(self.in_gain)).to(dtype)
        I_s = I_c.repeat_interleave(S, dim=1)
        g_in = torch.sigmoid(self.in_leak.to(dtype))
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.in_c.to(dtype))
        e_in = torch.exp(-(g_in / C_in) * dt)
        a_in = e_in.view(1, 1, self.V).expand(B, N, self.V)
        b_in = (1.0 - e_in).view(1, 1, self.V) * (I_s / g_in.clamp_min(1e-12))
        v_in = ly.parallel_scan(a_in, b_in, st["v_in"].to(dtype))

        def step_lay(lay, vs, idxs, v0):
            return self._run_layer(lay, vs, idxs, v0, dt, dtype)

        v1 = checkpoint(lambda a: step_lay(self.L1, [a], [0], st["v1"].to(dtype)), v_in, use_reentrant=False) if ckpt else step_lay(self.L1, [v_in], [0], st["v1"].to(dtype))
        v2 = checkpoint(lambda a, b: step_lay(self.L2, [a, b], [0, 1], st["v2"].to(dtype)), v_in, v1, use_reentrant=False) if ckpt else step_lay(self.L2, [v_in, v1], [0, 1], st["v2"].to(dtype))
        v3 = checkpoint(lambda a, b, c: step_lay(self.L3, [a, b, c], [0, 1, 2], st["v3"].to(dtype)), v_in, v1, v2, use_reentrant=False) if ckpt else step_lay(self.L3, [v_in, v1, v2], [0, 1, 2], st["v3"].to(dtype))
        v4 = checkpoint(lambda a, b, c, d: step_lay(self.L4, [a, b, c, d], [0, 1, 2, 3], st["v4"].to(dtype)), v_in, v1, v2, v3, use_reentrant=False) if ckpt else step_lay(self.L4, [v_in, v1, v2, v3], [0, 1, 2, 3], st["v4"].to(dtype))
        vo = checkpoint(lambda a, b, c, d, e: step_lay(self.Lout, [a, b, c, d, e], [0, 1, 2, 3, 4], st["vo"].to(dtype)), v_in, v1, v2, v3, v4, use_reentrant=False) if ckpt else step_lay(self.Lout, [v_in, v1, v2, v3, v4], [0, 1, 2, 3, 4], st["vo"].to(dtype))

        end_idx = torch.arange(S, N + 1, S, device=x.device)
        logits = self.beta.to(dtype) * vo[:, end_idx, :]
        new_st = dict(
            v_in=v_in[:, -1].detach(), v1=v1[:, -1].detach(), v2=v2[:, -1].detach(),
            v3=v3[:, -1].detach(), v4=v4[:, -1].detach(), vo=vo[:, -1].detach(),
        )
        return logits, new_st


def load_splits():
    tr_txt, val_txt = split_text(load_text(TEXT_PATH))
    vocab = Vocab.build(tr_txt, talk.VOCAB)
    return vocab, vocab.encode(tr_txt), vocab.encode(val_txt)


@torch.no_grad()
def eval_val(arm, net, val_ids, dev, S=4, B=64, L=128):
    net.eval()
    tot, n = 0.0, 0
    st = net.start(B) if arm == "L2" else None
    for x, y in stream_batches(val_ids, B, L):
        xt, yt = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        if arm == "L2":
            lg, st = net.forward_seq(xt, st, S, talk.CHAR_S / S, ckpt=False)
        else:
            lg, st = net(xt, st)
            st = st.detach()
        tot += float(F.cross_entropy(lg.reshape(-1, net.V), yt.reshape(-1), reduction="sum"))
        n += xt.numel()
    net.train()
    return tot / (n * LN2)


def selftest(dev):
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    vocab, tr_ids, val_ids = load_splits()
    V = vocab.size
    # 1. Exact state-carry continuity: 160 chars in 1 call == two 80-char calls (fp64 & fp32)
    sm = L2LM(V, seed=1, dev=dev, width=64)
    x = torch.randint(0, V, (3, 160), device=dev)
    for dt, tol, name in ((torch.float64, 1e-12, "fp64"), (torch.float32, 1e-5, "fp32")):
        with torch.no_grad():
            lg_all, _ = sm.forward_seq(x, sm.start(3, dtype=dt), 2, 0.01, ckpt=False, dtype=dt)
            lg1, st1 = sm.forward_seq(x[:, :80], sm.start(3, dtype=dt), 2, 0.01, ckpt=False, dtype=dt)
            lg2, _ = sm.forward_seq(x[:, 80:], st1, 2, 0.01, ckpt=False, dtype=dt)
            d = float((lg_all - torch.cat([lg1, lg2], 1)).abs().max())
        check(f"L2LM {name} streaming carry (160 == 80 + 80)", d < tol, f"(max diff {d:.2e})")

    # 2. Full-size L2LM and GRULM active param counts match within 1%
    full_l2 = L2LM(V, seed=1, dev="cpu")
    n_l2 = full_l2.active_trainable_count()
    H_gru = matched_hidden(V, n_l2)
    full_gru = GRULM(V, H_gru)
    n_gru = sum(p.numel() for p in full_gru.parameters() if p.requires_grad)
    rel = abs(n_l2 - n_gru) / n_l2
    check("L2LM and GRULM active trainable counts match within 1%", rel < 0.01,
          f"(L2 active={n_l2:,}, GRU H={H_gru} params={n_gru:,}, rel={100*rel:.2f}%)")
    check("local TinyStories split loaded cleanly", len(tr_ids) > 17_000_000 and len(val_ids) > 1_900_000,
          f"(train={len(tr_ids):,}, val={len(val_ids):,}, V={V})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def run_one(arm, frac, prec, seed, dev, updates=1500, B=128, L=128, chunk=64):
    tf32 = prec in ("tf32", "bf16")
    mm_dt = torch.bfloat16 if prec == "bf16" else None
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    vocab, tr_full, val_ids = load_splits()
    V = vocab.size
    n_tr = int(round(len(tr_full) * frac))
    tr_ids = tr_full[:n_tr]
    torch.manual_seed(seed)

    ref_n = L2LM(V, seed=1, dev="cpu").active_trainable_count()
    if arm == "L2":
        net = L2LM(V, seed=seed, dev=dev, matmul_dtype=mm_dt)
        n_par = net.active_trainable_count()
        lr0 = 0.02
    else:
        H_gru = matched_hidden(V, ref_n)
        net = GRULM(V, H_gru).to(dev)
        n_par = sum(p.numel() for p in net.parameters() if p.requires_grad)
        lr0 = 0.002
    opt = torch.optim.Adam(net.parameters(), lr=lr0)

    # Endless stream iterator wrapping cleanly across epochs
    def batch_gen():
        while True:
            for xb, yb in stream_batches(tr_ids, B, L):
                yield xb, yb

    gen = batch_gen()
    steps = (2, 4)
    pick = np.random.default_rng(seed + 555).integers(0, 2, updates + 1)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tag = f"{arm}_f{int(round(frac * 100)):03d}_{prec}_s{seed}"
    print(f"[{tag}] params={n_par:,}, train_chars={n_tr:,} ({100*frac:.0f}%), updates={updates} of {B}x{L}, prec={prec}",
          flush=True)
    st = net.start(B) if arm == "L2" else None
    t0, recent, curve = time.perf_counter(), [], []

    for u in range(updates):
        xb_np, yb_np = next(gen)
        xb, yb = torch.from_numpy(xb_np).to(dev), torch.from_numpy(yb_np).to(dev)
        S = steps[int(pick[u])]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        if arm == "L2":
            # Reset streaming state every 16 updates (every 2,048 chars) to match chunked TinyStories streams
            if u % 16 == 0:
                st = net.start(B)
            bits_tot = 0.0
            new_parts = {k: [] for k in st}
            for i in range(0, B, chunk):
                st_c = {k: v[i:i + chunk] for k, v in st.items()}
                lg, st_n = net.forward_seq(xb[i:i + chunk], st_c, S, talk.CHAR_S / S, ckpt=True)
                loss_c = F.cross_entropy(lg.reshape(-1, V), yb[i:i + chunk].reshape(-1)) / LN2
                (loss_c * (chunk / B)).backward()
                bits_tot += float(loss_c.detach()) * (chunk / B)
                for k in st:
                    new_parts[k].append(st_n[k])
            st = {k: torch.cat(new_parts[k], dim=0) for k in st}
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            recent.append(bits_tot)
        else:
            if u % 16 == 0:
                st = None
            lg, st = net(xb, st)
            st = st.detach()
            loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / LN2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            recent.append(float(loss.detach()))

        if (u + 1) % 250 == 0 or u + 1 == updates:
            tr_b = round(float(np.mean(recent)), 4)
            recent = []
            val_b = round(eval_val(arm, net, val_ids, dev, S=4), 4)
            sec = time.perf_counter() - t0
            curve.append(dict(update=u + 1, train_bpc=tr_b, val_bpc=val_b, sec=round(sec, 1)))
            print(f"  {time.strftime('%H:%M:%S')} {tag} upd {u + 1:4d}/{updates} train={tr_b:.4f} val={val_b:.4f} bpc "
                  f"({sec / (u + 1):.2f} s/upd)", flush=True)

    secs = round(time.perf_counter() - t0, 1)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0
    val_s4 = round(eval_val(arm, net, val_ids, dev, S=4), 4)
    val_s8 = round(eval_val(arm, net, val_ids, dev, S=8), 4) if arm == "L2" else None
    res = dict(
        tag=tag, arm=arm, frac=frac, train_chars=n_tr, epochs_seen=round(updates * B * L / n_tr, 2),
        prec=prec, seed=seed, active_trainable=n_par, updates=updates, seconds=secs,
        sec_per_upd=round(secs / updates, 3), peak_GB=peak, val_bpc_S4=val_s4, val_bpc_S8=val_s8, curve=curve,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE {tag}: val_S4={val_s4:.4f} val_S8={val_s8} ({secs}s, peak {peak} GB)\nexit=0", flush=True)
    return 0


def digest():
    files = sorted(OUT.glob("*.json"))
    print(f"{'tag':24s} {'frac':>5s} {'prec':>5s} {'val_S4':>8s} {'val_S8':>8s} {'s/upd':>7s} {'peakGB':>7s}")
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        s8 = f"{d['val_bpc_S8']:.4f}" if d.get("val_bpc_S8") is not None else "   —   "
        print(f"{d['tag']:24s} {100*d['frac']:4.0f}% {d['prec']:>5s} {d['val_bpc_S4']:8.4f} {s8:>8s} "
              f"{d['sec_per_upd']:7.3f} {d['peak_GB']:7.2f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "run", "digest"))
    ap.add_argument("--arm", default="L2", choices=("L2", "GRU"))
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--prec", default="fp32", choices=("fp32", "tf32", "bf16"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--gpu-mem-gb", type=float, default=3.0)
    o = ap.parse_args()
    if o.cmd == "digest":
        sys.exit(digest())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        sys.exit(selftest(dev))
    sys.exit(run_one(o.arm, o.frac, o.prec, o.seed, dev, updates=o.updates, chunk=o.chunk))


if __name__ == "__main__":
    main()
