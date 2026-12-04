"""Read-only checks on the saved models (nothing in the repo is written).

1. Re-score each saved model on the held-out text with the project's own method.
2. How much of the earlier text does each model actually use?
   a. loss by position after a fresh start;
   b. swap test: keep only the last K true characters of context, replace the rest with
      text from another story, and see how much worse the next 100 characters get.
3. Does it remember a fact it was just told? (recall: 1 of 5 colours; binding: whose is which)
4. A few writing samples.

usage: python -I ctx_probe.py <repo root> <out json>
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT))

from lang.chars import Vocab, load_text, split_text, stream_batches  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402
from lang.train import evaluate as locked_evaluate  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from exp.exp1_core_ablations import CleanLogCapLM  # noqa: E402
from exp.phase0_strong_baselines import CausalTransformerLM, eval_transformer  # noqa: E402

DATA = ROOT.parents[2] / "data"
dev = "cuda"
SPC, CHAR_S = 4, 0.020


def load_ckpt(path):
    try:
        return torch.load(path, map_location=dev, weights_only=True)
    except Exception as e:  # these are the project's own local files
        print(f"  (weights_only load refused: {type(e).__name__}; loading the local file normally)", flush=True)
        return torch.load(path, map_location=dev, weights_only=False)


class CircuitScorer:
    """Wraps a circuit model: score text from a fresh (rest) start."""

    def __init__(self, model, physical):
        self.m, self.P = model, physical
        self.V = model.V
        self.k = (K_MAX * torch.sigmoid(model.in_gain)).to(torch.float32)
        self.beta = model.beta.to(torch.float32)
        self.dt = CHAR_S / SPC

    def _feed(self, v, tok):
        I = torch.zeros_like(v)
        I.scatter_(1, tok[:, None], self.k.expand(tok.shape[0], 1))
        for _ in range(SPC):
            v = self.m.gc.step(v, I, self.dt, self.P)
        return v

    @torch.no_grad()
    def bits(self, x, y):
        """(B, T) bits per character, each row read from a fresh start."""
        v = self.m.rest_state(x.shape[0])
        out = []
        for t in range(x.shape[1]):
            v = self._feed(v, x[:, t])
            out.append(F.cross_entropy(self.beta * v[:, -self.V:], y[:, t], reduction="none"))
        return torch.stack(out, dim=1) / math.log(2.0)

    @torch.no_grad()
    def last_logits(self, x):
        v = self.m.rest_state(x.shape[0])
        for t in range(x.shape[1]):
            v = self._feed(v, x[:, t])
        return self.beta * v[:, -self.V:]

    @torch.no_grad()
    def sample(self, vocab, prompt, n_chars=260, temperature=0.8, seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        out = vocab.encode(prompt).tolist()
        n_prompt = len(out)
        v = self.m.rest_state(1)
        for i in range(n_prompt + n_chars - 1):
            v = self._feed(v, torch.tensor([out[i]], device=dev))
            if i >= n_prompt - 1:
                p = torch.softmax(self.beta * v[:, -self.V:] / temperature, dim=-1)
                out.append(int(torch.multinomial(p, 1, generator=g)))
        return vocab.decode(out)


class TransformerScorer:
    def __init__(self, model):
        self.m = model
        self.V = model.V

    @torch.no_grad()
    def bits(self, x, y):
        outs = []
        for i in range(0, x.shape[0], 256):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = self.m(x[i:i + 256])
            outs.append(F.cross_entropy(lg.float().reshape(-1, self.V), y[i:i + 256].reshape(-1),
                                        reduction="none").reshape(lg.shape[0], -1))
        return torch.cat(outs) / math.log(2.0)

    @torch.no_grad()
    def last_logits(self, x):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return self.m(x)[:, -1].float()

    @torch.no_grad()
    def sample(self, vocab, prompt, n_chars=260, temperature=0.8, seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        out = vocab.encode(prompt).tolist()
        for _ in range(n_chars):
            x = torch.tensor([out[-self.m.max_len:]], device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = self.m(x)[:, -1].float()
            out.append(int(torch.multinomial(torch.softmax(lg / temperature, dim=-1), 1, generator=g)))
        return vocab.decode(out)


def windows(ids, W):
    n = (len(ids) - 1) // W
    idx = np.arange(n)[:, None] * W + np.arange(W + 1)[None, :]
    return torch.from_numpy(ids[idx]).to(dev)


def position_curve(sc, ids, W):
    w = windows(ids, W)
    b = sc.bits(w[:, :-1], w[:, 1:]).mean(0).cpu().numpy()
    edges = [0, 5, 10, 20, 50, 100, 200, 300, 450, 600]
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo < W:
            out[f"{lo + 1}-{min(hi, W)}"] = round(float(b[lo:min(hi, W)].mean()), 4)
    return out


def swap_test(sc, ids, C, E, Ks):
    """Loss on E characters when only the last K of the C context characters are the true ones."""
    w = windows(ids, C + E)
    wrong = torch.roll(w, shifts=w.shape[0] // 2, dims=0)
    out = {}
    for K in Ks:
        x = w[:, :-1].clone()
        if K < C:
            x[:, :C - K] = wrong[:, :C - K]
        out[str(K)] = round(float(sc.bits(x, w[:, 1:])[:, C:].mean()), 4)
    return out


NAMES = ["Tom", "Ben", "Mia", "Sam", "Max", "Tim", "Amy", "Dan"]
COLORS = ["red", "blue", "green", "yellow", "pink"]            # five different first letters
OBJS = ["car", "hat", "toy", "cup", "jar"]                     # none starts with a colour's first letter
FILL = {
    "right away": "",
    "after ~55 characters": "They went to the park and played all day in the sun. ",
    "after ~150 characters": ("They went to the park and played all day in the sun. Then they sat under a big tree "
                              "and ate some cake. After that they walked home to see the dog. "),
}


def fact_tests(sc, vocab, n=600, seed=7):
    rng = np.random.default_rng(seed)
    init = {c: int(vocab.encode(c[0])[0]) for c in COLORS}
    res = {}
    for label, fill in FILL.items():
        groups = {}
        for _ in range(n):
            a, b = rng.choice(len(NAMES), 2, replace=False)
            c1, c2 = rng.choice(len(COLORS), 2, replace=False)
            A, B, C1, C2, o = NAMES[a], NAMES[b], COLORS[c1], COLORS[c2], OBJS[rng.integers(len(OBJS))]
            # recall: one fact, then asked for it (1 of 5 colours, a guess is 20%)
            p = f"One day, {A} had a {C1} {o}. {fill}{A}'s {o} was "
            groups.setdefault(len(p), []).append(("recall", p, C1, None))
            # binding: two people, two colours, asked about one of them (a guess is 50%)
            first = bool(rng.integers(2))
            q, right, other = (A, C1, C2) if first else (B, C2, C1)
            p = f"One day, {A} had a {C1} {o}. {B} had a {C2} {o}. {fill}{q}'s {o} was "
            groups.setdefault(len(p), []).append(("bind_first" if first else "bind_second", p, right, other))
        tally = {k: [0, 0] for k in ("recall", "bind_first", "bind_second")}
        for _, items in groups.items():
            x = torch.from_numpy(np.stack([vocab.encode(p) for _, p, _, _ in items])).to(dev)
            lg = sc.last_logits(x)
            for row, (kind, _, right, other) in zip(lg, items):
                if kind == "recall":
                    cand = {c: row[i].item() for c, i in init.items()}
                    ok = max(cand, key=cand.get) == right
                else:
                    ok = row[init[right]].item() > row[init[other]].item()
                tally[kind][0] += int(ok)
                tally[kind][1] += 1
        res[label] = {k: dict(right=v[0], of=v[1], pct=round(100.0 * v[0] / max(1, v[1]), 1)) for k, v in tally.items()}
        both = tally["bind_first"][0] + tally["bind_second"][0], tally["bind_first"][1] + tally["bind_second"][1]
        res[label]["binding_overall_pct"] = round(100.0 * both[0] / max(1, both[1]), 1)
    return res


def main():
    t0 = time.perf_counter()
    text = load_text(DATA / "tinystories" / "TinyStories-valid.txt")
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, 64)
    held = vocab.encode(held_text)[:300_000]
    report = dict(held_chars=int(len(held)), steps_per_char=SPC, models={})

    def run(name, sc, rescore, ctx_w, swap_c, swap_ks, expected):
        t = time.perf_counter()
        r = dict(reported_bits=expected, rescored_bits=round(float(rescore()), 4))
        torch.backends.cuda.matmul.allow_tf32 = True
        r["loss_by_position_after_fresh_start"] = position_curve(sc, held, ctx_w)
        r["swap_test_context_chars"] = swap_c
        r["swap_test_bits_by_true_context_kept"] = swap_test(sc, held, swap_c, 100, swap_ks)
        r["fact_tests"] = fact_tests(sc, vocab)
        r["samples"] = [sc.sample(vocab, "Once upon a time", seed=s) for s in (1, 2)]
        r["samples"].append(sc.sample(vocab, "One day, Tom had a red car. Mia had a blue car. Tom's car was", n_chars=120, seed=3))
        r["seconds"] = round(time.perf_counter() - t, 1)
        report["models"][name] = r
        print(f"\n=== {name} ({r['seconds']} s)\n" + json.dumps({k: v for k, v in r.items() if k != 'samples'}, indent=1), flush=True)
        for s in r["samples"]:
            print("  SAMPLE:", s.replace("\n", " / "), flush=True)
        OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 1. the comparison Transformer saved by exp4 (6 layers, 10.8M numbers, sees 256 characters)
    tx = CausalTransformerLM(vocab.size, d_model=384, n_head=6, n_layer=6, max_len=256).to(dev)
    ck = load_ckpt(DATA / "exp_ckpts" / "teacher_tx6L_384d.pt")
    tx.load_state_dict(ck["model"])
    tx.eval()
    run("transformer_10.8M_ctx256", TransformerScorer(tx), lambda: eval_transformer(tx, held, dev, L=256),
        256, 156, [0, 10, 25, 50, 100, 156], round(float(ck.get("held_out_bits", float("nan"))), 4))
    del tx
    torch.cuda.empty_cache()

    # 2. the locked 4,096-node circuit, seed 42 (reported 1.2831)
    torch.backends.cuda.matmul.allow_tf32 = False
    ck = load_ckpt(DATA / "lang_runs" / "lang_main_circuit_s42.pt")
    m = CircuitLM(vocab.size, ck["config"]["nodes"], seed=ck["config"]["seed"], device=dev)
    m.load_state_dict(ck["model"])
    m.eval()
    run("locked_flat_4096_33.0M", CircuitScorer(m, m.gc.physical(state_dtype=torch.float32)),
        lambda: locked_evaluate(m, held, dev, SPC, CHAR_S / SPC), 600, 500, [0, 10, 25, 50, 100, 200, 500], 1.2831)
    del m, ck
    torch.cuda.empty_cache()

    # 3. the two-organ 5,120-node circuit with slow capacitors up to 2 s (reported 1.2963)
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = load_ckpt(DATA / "exp_ckpts" / "exp1_parallel_2organ_33m_s42.pt")
    N, V = 5120, vocab.size
    m = CleanLogCapLM(V, N, seed=42, cap_min=0.002, cap_max=2.0, device=dev, gemm_dtype=torch.bfloat16)
    m.gc.mask_up = torch.zeros(N, N, device=dev, dtype=torch.float32)
    m.gc.mask_dn = torch.zeros(N, N, device=dev, dtype=torch.float32)
    m.load_state_dict(ck["model"])
    m.eval()
    run("parallel_2organ_5120_31.3M", CircuitScorer(m, m.physical_fast(state_dtype=torch.float32)),
        lambda: m.eval_stream(held, dev, SPC, CHAR_S / SPC), 600, 500, [0, 10, 25, 50, 100, 200, 500], 1.2963)

    report["total_seconds"] = round(time.perf_counter() - t0, 1)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {report['total_seconds']} s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
