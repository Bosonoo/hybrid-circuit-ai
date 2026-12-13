"""v1 cost bench (13-14 December 2026): what v1's candidate cores cost to train on rented cards, and to run at home.

No marks and no data: random characters. It measures speed and memory only, to price v1's training before any of
the USD 200 is spent, and to check that each core steps well inside the 20 ms tick at home.

Candidates (V = 64 characters, as TinyStories; one 'char' = one 20 ms tick of text):
  L2   layered.py's LayeredCircuitNet, arm L2 (the two-gate layered circuit with its notebook and copy path), at
       widths 252 (its tested size, about 2.1M), 512, 1024 and 2048 (about 7M, 27M and 105M), matmuls in bf16 (the
       precision scaling_check.py found safe), S = 2 and 4 substeps a character.
  HM   native_mem_lm_v2.py's HybridMemoryCMOSLM, rev v2b (Gemini's circuit-native memory: the same backbone with
       delta-rule crossbars and engram slots, no token ring), widths 236 (its tested size), 512 and 1024. Skipped,
       with a note, if its files are missing.
  GRU  a 2-layer GRU with an embedding and a linear head (cuDNN, bf16 autocast), sized to match L2's four sizes.
  TF   a 6-layer causal Transformer (PyTorch's SDPA attention, bf16 autocast, context 256), matched sizes: the
       conventional reference for what a card's time buys.

For each: one training update of 64 streams x 256 characters (16,384 characters; split into micro-batches when
memory needs it), timed after 2 warm-up updates as the median of 4, with peak memory; characters a second follow.
For the recurrent cores also the time of one character stepped alone at batch 1 (what runs on the owner's PC), in
fp32 and in bf16, as the median over 200 steps. For L2 at widths 1024 and 2048, where the time of a forward pass
goes: matmuls, gates, and the scan.

usage (from lane_bench/):
  python -I -B -u v1_cost_bench.py run --tag L4 [--quick]
  python -I -B -u v1_cost_bench.py digest
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import layered as ly  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402

OUT = HERE / "results" / "v1_cost"
V = 64
B_TOT, T_TOT = 64, 256
L2_WIDTHS = (252, 512, 1024, 2048)
HM_WIDTHS = (236, 512, 1024)
GRU_H = (418, 785, 1500, 2958)
TF_D = (192, 320, 640, 1280)
TF_LAYERS = 6


class GRULM(nn.Module):
    def __init__(self, H, layers=2):
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.rnn = nn.GRU(H, H, layers, batch_first=True)
        self.head = nn.Linear(H, V)

    def loss(self, x, y):
        h, _ = self.rnn(self.emb(x))
        return F.cross_entropy(self.head(h).float().reshape(-1, V), y.reshape(-1))


class TFLM(nn.Module):
    def __init__(self, d, layers=TF_LAYERS, ctx=T_TOT):
        super().__init__()
        heads = max(1, d // 64)
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(ctx, d)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True,
                                         activation="gelu")
        self.enc = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def loss(self, x, y):
        T = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))[None]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.enc(h, mask=mask, is_causal=True)
        return F.cross_entropy(self.head(self.ln(h)).float().reshape(-1, V), y.reshape(-1))


def n_params(net):
    if hasattr(net, "active_trainable_count"):
        return int(net.active_trainable_count())
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def train_time(net, loss_fn, dev, B, T, n_warm=2, n_time=4, mb0=None):
    """Median seconds of one update of B x T characters, with micro-batches halved on running out of memory."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    g = torch.Generator(device="cpu").manual_seed(5)
    x = torch.randint(0, V, (B, T), generator=g).to(dev)
    y = torch.randint(0, V, (B, T), generator=g).to(dev)
    mb = mb0 or B
    while mb >= 1:
        try:
            if dev == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            ts, last = [], float("nan")
            for r in range(n_warm + n_time):
                sync(dev)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                for i in range(0, B, mb):
                    loss = loss_fn(x[i:i + mb], y[i:i + mb])
                    (loss * (min(mb, B - i) / B)).backward()
                    last = float(loss.detach())
                opt.step()
                sync(dev)
                if r >= n_warm:
                    ts.append(time.perf_counter() - t0)
            peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
            return dict(sec=round(statistics.median(ts), 4), mb=mb, peak_GB=round(peak, 2), loss=round(last, 4),
                        chars_per_s=round(B * T / statistics.median(ts), 1))
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            mb //= 2
            print(f"    out of memory: micro-batch {mb * 2} -> {mb}", flush=True)
    return dict(sec=None, mb=0, peak_GB=None, loss=None, chars_per_s=None)


@torch.no_grad()
def step_ms(step, dev, n=200, warm=20):
    ts = []
    for r in range(n + warm):
        sync(dev)
        t0 = time.perf_counter()
        step()
        sync(dev)
        if r >= warm:
            ts.append(time.perf_counter() - t0)
    return round(1000 * statistics.median(ts), 3)


def l2_step_ms(net, dev, S, dtype):
    P = net.physical(dtype)
    st = [net.start(1, ring=rm.NOTES, dtype=dtype)]
    ch = torch.tensor([5], device=dev)
    dt = talk.CHAR_S / S

    def one():
        st[0] = net.char(st[0], ch, S, dt, P)
        net.logits(st[0])
    return step_ms(one, dev)


def gru_step_ms(net, dev, dtype):
    H, Ln = net.rnn.hidden_size, net.rnn.num_layers
    h = [torch.zeros(Ln, 1, H, device=dev, dtype=dtype)]
    x = torch.tensor([[5]], device=dev)
    rnn, emb, head = net.rnn.to(dtype), net.emb.to(dtype), net.head.to(dtype)

    def one():
        o, h[0] = rnn(emb(x), h[0])
        head(o)
    ms = step_ms(one, dev)
    net.float()
    return ms


@torch.no_grad()
def l2_profile(net, dev, S, B=16, T=256, reps=5):
    """Where a forward pass of the largest layer (L4) goes: the matmul, the gates, the rest of the node update, the
    scan. CUDA events; forward only."""
    if dev != "cuda":
        return None
    W = net.W
    d_in = net.L4.d_in
    N = T * S
    g = torch.Generator(device="cpu").manual_seed(3)
    vm = (torch.rand(B, N, d_in, generator=g) * 0.8 + 0.1).to(dev)
    vm_list, bids, lo = [], [], 0
    sizes = [net.V, W, W, W, rm.N_NOTE]
    for k, sz in enumerate(sizes):
        vm_list.append(vm[..., lo:lo + sz])
        bids.append(k)
        lo += sz
    lay = net.L4
    W_, g_bias, g_leak, C = lay.physical(torch.float32)
    v0 = torch.full((B, W), 0.5, device=dev)
    dt = talk.CHAR_S / S
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    out = {}

    def timed(name, fn):
        fn()
        torch.cuda.synchronize()
        e0, e1 = ev(), ev()
        e0.record()
        for _ in range(reps):
            r = fn()
        e1.record()
        torch.cuda.synchronize()
        out[name] = round(e0.elapsed_time(e1) / reps, 3)
        return r

    s_mid = timed("gates_ms", lambda: net._gate_signal(vm_list, bids, torch.float32))
    G = timed("matmul_bf16_ms", lambda: (s_mid.to(torch.bfloat16) @ W_.to(torch.bfloat16).T).float())

    def node():
        up = G[..., :W] + g_bias
        dn = G[..., W:] + g_leak
        tot = (up + dn).clamp_min(1e-12)
        log_a = -tot * (dt / C)
        a = torch.exp(log_a)
        b = (-torch.expm1(log_a)) * (up * 1.0) / tot
        return a, b
    a, b = timed("node_update_ms", node)
    timed("scan_ms", lambda: ly._parallel_scan_raw(a, b, v0))
    out["layer_total_ms"] = round(sum(out.values()), 3)
    out["shape"] = f"B={B} T={T} S={S} d_in={d_in} W={W}"
    return out


def build(kind, size, dev):
    if kind == "L2":
        net = ly.LayeredCircuitNet("L2", V, seed=1, dev=dev, width=size, matmul_dtype=torch.bfloat16)
        return net
    if kind == "HM":
        import native_mem_lm_v2 as hm  # noqa: E402  (Gemini's file, imported unchanged)
        return hm.build_net(V, 1, dev, width=size, rev="v2b")
    if kind == "GRU":
        return GRULM(size).to(dev)
    return TFLM(size).to(dev)


def loss_for(kind, net, S, dev):
    m_cache = {}

    def mask(x):
        if x.shape not in m_cache:
            m_cache[x.shape] = torch.ones(x.shape, device=dev)
        return m_cache[x.shape]
    if kind == "L2":
        return lambda x, y: net.seq_loss(x, y, mask(x), S, talk.CHAR_S / S, ckpt=True)
    if kind == "HM":
        def f(x, y):
            b, reg = net.seq_loss(x, y, mask(x), S, talk.CHAR_S / S, ckpt=True, with_reg=True)
            return b + reg
        return f
    auto = dict(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda"))

    def g(x, y):
        with torch.autocast(**auto):
            return net.loss(x, y)
    return g


def run(tag, quick=False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    B, T = (4, 32) if quick else (B_TOT, T_TOT)
    plan = []
    for w in (L2_WIDTHS[:2] if quick else L2_WIDTHS):
        for S in (2, 4):
            plan.append(("L2", w, S))
    for w in (HM_WIDTHS[:1] if quick else HM_WIDTHS):
        for S in (2, 4):
            plan.append(("HM", w, S))
    for h in (GRU_H[:2] if quick else GRU_H):
        plan.append(("GRU", h, 1))
    for d in (TF_D[:2] if quick else TF_D):
        plan.append(("TF", d, 1))
    res = dict(tag=tag, gpu=gpu, torch=torch.__version__, B=B, T=T, rows=[], profile={},
               started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    path = OUT / f"bench_{tag}.json"
    print(f"{time.strftime('%H:%M:%S')} v1 cost bench on {gpu} (torch {torch.__version__}); {B} x {T} characters an "
          f"update", flush=True)
    for kind, size, S in plan:
        row = dict(kind=kind, size=size, S=S)
        try:
            net = build(kind, size, dev)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:300]
            print(f"  {kind} {size}: not built ({row['error']})", flush=True)
            res["rows"].append(row)
            continue
        row["params"] = n_params(net)
        mb0 = None
        if kind in ("L2", "HM"):
            mb0 = 32 if size <= 512 else 16
        tt = train_time(net, loss_for(kind, net, S, dev), dev, B, T, mb0=mb0)
        row.update(tt)
        if kind in ("L2", "GRU") and dev == "cuda":
            try:
                if kind == "L2":
                    row["step_ms_fp32"] = l2_step_ms(net, dev, S, torch.float32)
                    row["step_ms_bf16"] = l2_step_ms(net, dev, S, torch.bfloat16)
                else:
                    row["step_ms_fp32"] = gru_step_ms(net, dev, torch.float32)
                    row["step_ms_bf16"] = gru_step_ms(net, dev, torch.bfloat16)
            except Exception as e:  # noqa: BLE001
                row["step_error"] = f"{type(e).__name__}: {e}"[:300]
        if kind == "L2" and size >= 1024 and S == 4 and not quick:
            try:
                res["profile"][str(size)] = l2_profile(net, dev, S)
            except Exception as e:  # noqa: BLE001
                res["profile"][str(size)] = dict(error=f"{type(e).__name__}: {e}"[:300])
        print(f"  {time.strftime('%H:%M:%S')} {kind:3s} {size:5d} S={S}  {row['params']:>12,} params  "
              f"{row.get('sec')} s/update (micro-batch {row.get('mb')})  {row.get('chars_per_s')} chars/s  "
              f"peak {row.get('peak_GB')} GB  step {row.get('step_ms_fp32')} / {row.get('step_ms_bf16')} ms "
              f"(fp32 / bf16)", flush=True)
        res["rows"].append(row)
        path.write_text(json.dumps(res, indent=1))
        del net
        if dev == "cuda":
            torch.cuda.empty_cache()
    for k, v in res["profile"].items():
        print(f"  L2 width {k}, one forward of layer 4: {json.dumps(v)}", flush=True)
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    path.write_text(json.dumps(res, indent=1))
    print("exit=0", flush=True)


PRICE = {"L4": 0.80, "A100-80GB": 2.50, "H100": 3.95}     # USD an hour (written into the digest as assumed)


def digest():
    L = ["v1 COST BENCH (v1_cost_bench.py): training speed on rented cards and one-character step time; random "
         "characters, V = 64, updates of 64 x 256 characters, matmuls bf16 (L2, HM) or bf16 autocast (GRU, TF).",
         "USD per billion characters assume the hourly prices in v1_cost_bench.py's PRICE (check them before "
         "budgeting)."]
    for f in sorted(OUT.glob("bench_*.json")):
        r = json.loads(f.read_text())
        tag = r["tag"]
        if tag.startswith("quick"):
            continue
        price = PRICE.get(tag)
        L.append("")
        L.append(f"{tag}: {r['gpu']} (torch {r['torch']}), started {r['started']}")
        L.append(f"{'core':4s} {'size':>5s} {'S':>2s} {'params':>12s} {'s/upd':>8s} {'mb':>3s} {'chars/s':>10s} "
                 f"{'peak GB':>8s} {'h per 1e9':>10s} {'USD per 1e9':>11s} {'step ms fp32/bf16':>18s}")
        for row in r["rows"]:
            if "error" in row:
                L.append(f"{row['kind']:4s} {row['size']:5d}  not built: {row['error'][:120]}")
                continue
            cps = row.get("chars_per_s")
            h = 1e9 / cps / 3600 if cps else None
            usd = h * price if (h and price) else None
            st = f"{row.get('step_ms_fp32', '')}/{row.get('step_ms_bf16', '')}" if "step_ms_fp32" in row else ""
            L.append(f"{row['kind']:4s} {row['size']:5d} {row['S']:2d} {row['params']:12,d} {row['sec']!s:>8s} "
                     f"{row['mb']:3d} {cps!s:>10s} {row['peak_GB']!s:>8s} "
                     f"{(f'{h:.1f}' if h else '-'):>10s} {(f'{usd:.0f}' if usd else '-'):>11s} {st:>18s}")
        for k, v in r.get("profile", {}).items():
            L.append(f"  L2 width {k}, one forward of its layer 4: {json.dumps(v)}")
    text = "\n".join(L) + "\n"
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "digest"))
    ap.add_argument("--tag", default="L4")
    ap.add_argument("--quick", action="store_true")
    o = ap.parse_args()
    if o.cmd == "run":
        run(o.tag, o.quick)
    else:
        digest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
