"""v1 step bench (13 December 2026): one character stepped at batch 1 with the step recorded as a CUDA graph.

The cost bench (v1_cost_bench.py) found that stepping the circuit one character at a time in plain PyTorch takes
6-20 ms whatever its size, because the time goes on launching many small operations: too close to the 20 ms tick on
the owner's laptop. This measures the same step replayed from a recorded CUDA graph, as the eye's GraphStep already
does (C2b, C2c), to see what v1's runtime will cost at home. No marks: a measurement.

Cores (random weights; V = 64): layered.py's L2 at widths 252, 1024 and 2048 (S = 2 and 4, fp32 and bf16);
Gemini's HybridMemoryCMOSLM (rev v2b) at widths 236 and 1024 (S = 2 and 4, fp32; a heard character, the step its
char() takes when a character arrives, since a silent tick takes no step); a 2-layer GRU of matched sizes (fp32).
Each: the median of 500 replays after 50, timed with CUDA events and checked against the plain step's logits.

usage (from lane_bench/):
  python -I -B -u v1_step_bench.py run --tag L4
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import layered as ly  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import v1_cost_bench as cb  # noqa: E402

OUT = HERE / "results" / "v1_cost"


class Graphed:
    """step_fn(st, ch) -> (new_st, logits) recorded once; state copied back inside the graph."""

    def __init__(self, step_fn, st0, ch0):
        self.st = {k: v.clone() for k, v in st0.items()}
        self.ch = ch0.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                step_fn({k: v.clone() for k, v in self.st.items()}, self.ch)
        torch.cuda.current_stream().wait_stream(side)
        self.g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.g):
            new, lg = step_fn(self.st, self.ch)
            self.lg = lg
            for k in self.st:
                if new[k] is not self.st[k]:
                    self.st[k].copy_(new[k])

    def __call__(self, ch):
        self.ch.copy_(ch)
        self.g.replay()
        return self.lg


def time_replay(gr, ch, n=500, warm=50):
    for _ in range(warm):
        gr(ch)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr(ch)
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return round(statistics.median(ts), 4)


@torch.no_grad()
def check_same(step_fn, st0, ch, gr, steps=20):
    """The graph's logits equal the plain step's over the same characters."""
    st = {k: v.clone() for k, v in st0.items()}
    worst = 0.0
    g = torch.Generator(device="cpu").manual_seed(11)
    chars = torch.randint(0, cb.V, (steps,), generator=g)
    gr2 = gr
    for k in gr2.st:
        gr2.st[k].copy_(st0[k])
    for i in range(steps):
        c = chars[i:i + 1].to(ch.device)
        st, lg = step_fn(st, c)
        lg2 = gr2(c)
        worst = max(worst, float((lg.float() - lg2.float()).abs().max()))
    return worst


def l2_case(width, S, dtype, dev):
    net = ly.LayeredCircuitNet("L2", cb.V, seed=1, dev=dev, width=width)
    P = net.physical(dtype)
    dt = talk.CHAR_S / S

    def step(st, ch):
        new = net.char(st, ch, S, dt, P)
        return new, net.logits(new)
    return net, step, net.start(1, ring=rm.NOTES, dtype=dtype)


def hm_case(width, S, dtype, dev):
    import native_mem_lm_v2 as hm  # noqa: E402  (Gemini's file, imported unchanged)
    net = hm.build_net(cb.V, 1, dev, width=width, rev="v2b")
    net.eval()
    P = net.physical(dtype)
    dt = talk.CHAR_S / S

    def step(st, ch):
        dt_log = torch.log(st["pend"].to(P["dtype"]) + 1.0)
        new = net._char_heard(st, ch.clamp(min=0), dt_log, S, dt, P)
        new = dict(new)
        new["pend"] = torch.zeros_like(st["pend"])
        for k in st:
            if k not in new:
                new[k] = st[k]
        return new, net.logits(new)
    return net, step, net.start(1, dtype=dtype)


def gru_case(H, dev):
    net = cb.GRULM(H).to(dev).eval()

    def step(st, ch):
        o, h = net.rnn(net.emb(ch[:, None]), st["h"])
        return dict(h=h), net.head(o[:, 0])
    return net, step, dict(h=torch.zeros(2, 1, H, device=dev))


def run(tag):
    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)
    plan = []
    for w in (252, 1024, 2048):
        for S in (2, 4):
            for dt in (torch.float32, torch.bfloat16):
                plan.append(("L2", w, S, dt))
    for w in (236, 1024):
        for S in (2, 4):
            plan.append(("HM", w, S, torch.float32))
    for H in (418, 1500, 2958):
        plan.append(("GRU", H, 1, torch.float32))
    res = dict(tag=tag, gpu=gpu, torch=torch.__version__, rows=[],
               started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    print(f"{time.strftime('%H:%M:%S')} v1 step bench on {gpu}", flush=True)
    ch = torch.tensor([5], device=dev)
    for kind, size, S, dt in plan:
        row = dict(kind=kind, size=size, S=S, dtype=str(dt).replace("torch.", ""))
        try:
            if kind == "L2":
                net, step, st0 = l2_case(size, S, dt, dev)
            elif kind == "HM":
                net, step, st0 = hm_case(size, S, dt, dev)
            else:
                net, step, st0 = gru_case(size, dev)
            row["params"] = cb.n_params(net)
            gr = Graphed(step, st0, ch)
            row["graph_ms"] = time_replay(gr, ch)
            row["graph_vs_plain_max_abs_diff"] = check_same(step, st0, ch, gr)
            plain = []
            st = {k: v.clone() for k, v in st0.items()}
            with torch.no_grad():
                for i in range(120):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    st, _ = step(st, ch)
                    torch.cuda.synchronize()
                    if i >= 20:
                        plain.append(1000 * (time.perf_counter() - t0))
            row["plain_ms"] = round(statistics.median(plain), 3)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        print(f"  {kind:3s} {size:5d} S={S} {row['dtype']:8s} {row.get('params', 0):>12,} params  graph "
              f"{row.get('graph_ms')} ms  plain {row.get('plain_ms')} ms  (graph vs plain logits: "
              f"{row.get('graph_vs_plain_max_abs_diff')}) {row.get('error', '')}", flush=True)
        res["rows"].append(row)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"step_{tag}.json").write_text(json.dumps(res, indent=1))
        torch.cuda.empty_cache()
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    (OUT / f"step_{tag}.json").write_text(json.dumps(res, indent=1))
    lines = [f"v1 STEP BENCH (v1_step_bench.py) on {gpu}: one character at batch 1, recorded as a CUDA graph and "
             f"replayed (median of 500), against the plain step (median of 100); random weights, V = 64.",
             f"{'core':4s} {'size':>5s} {'S':>2s} {'dtype':>8s} {'params':>12s} {'graph ms':>9s} {'plain ms':>9s} "
             f"{'logit diff':>11s}"]
    for r in res["rows"]:
        if "error" in r:
            lines.append(f"{r['kind']:4s} {r['size']:5d} {r['S']:2d} {r['dtype']:>8s}  error: {r['error'][:150]}")
        else:
            lines.append(f"{r['kind']:4s} {r['size']:5d} {r['S']:2d} {r['dtype']:>8s} {r['params']:12,d} "
                         f"{r['graph_ms']:9.4f} {r['plain_ms']:9.3f} {r['graph_vs_plain_max_abs_diff']:11.2e}")
    text = "\n".join(lines) + "\n"
    (OUT / f"step_digest_{tag}.txt").write_text(text)
    print(text, flush=True)
    print("exit=0", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--tag", default="L4")
    o = ap.parse_args()
    run(o.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
