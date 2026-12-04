"""Phase 0 Sanity Check: LR-tuned 2-layer GRU and small causal Transformer on the exact locked TinyStories split.

Leaves all locked lang/ and model/ files untouched. Writes runs/phase0_strong_baselines.json.
"""
from __future__ import annotations

import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lang.chars import Vocab, floor_bits, load_text, n_batches, split_text, stream_batches  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402

DATA = ROOT.parents[2] / "data"
TEXT_PATH = DATA / "tinystories" / "TinyStories-valid.txt"
OUT_PATH = ROOT / "runs" / "phase0_strong_baselines.json"


class TwoLayerGRULM(nn.Module):
    def __init__(self, V: int, H: int):
        super().__init__()
        self.V = V
        self.gru = nn.GRU(V, H, num_layers=2, batch_first=True)
        self.out = nn.Linear(H, V)

    def forward(self, x, h=None):
        o, h = self.gru(F.one_hot(x, self.V).float(), h)
        return self.out(o), h


def matched_2layer_gru_hidden(V: int, target: int) -> int:
    # Layer 1: 3*H*(V + H + 2), Layer 2: 3*H*(H + H + 2) = 6*H^2 + 6*H, Out: H*V + V
    # Total = 9*H^2 + (4*V + 12)*H + V
    b = 4 * V + 12
    return max(8, int(round((-b + math.sqrt(b * b + 36 * (target - V))) / 18)))


class CausalTransformerLM(nn.Module):
    def __init__(self, V: int, d_model: int = 384, n_head: int = 6, n_layer: int = 6, max_len: int = 256):
        super().__init__()
        self.V = V
        self.max_len = max_len
        self.tok = nn.Embedding(V, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=4 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layer, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, V)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok(x) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.head(self.ln_f(h))


@torch.no_grad()
def eval_gru(model, ids, dev, B=64, L=50):
    total, n, h = 0.0, 0, None
    for x, y in stream_batches(ids, B, L):
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        logits, h = model(x, h)
        loss = F.cross_entropy(logits.reshape(-1, model.V), y.reshape(-1)) / math.log(2.0)
        total += loss.item() * x.numel()
        n += x.numel()
    return total / n


@torch.no_grad()
def generate_gru(model, vocab, prompt, n_chars, dev, temperature=0.8, seed=42):
    g = torch.Generator(device=dev).manual_seed(seed)
    out = vocab.encode(prompt).tolist()
    logits, h = model(torch.tensor([out], device=dev))
    for _ in range(n_chars):
        p = torch.softmax(logits[0, -1] / temperature, dim=-1)
        out.append(int(torch.multinomial(p, 1, generator=g)))
        logits, h = model(torch.tensor([[out[-1]]], device=dev), h)
    return vocab.decode(out)


def run_2layer_gru(name, train_ids, held_ids, vocab, match_nodes, lr, passes, dev, seed=42):
    torch.manual_seed(seed)
    target = CircuitLM.trainable_count(vocab.size, match_nodes)
    H = matched_2layer_gru_hidden(vocab.size, target)
    model = TwoLayerGRULM(vocab.size, H).to(dev)
    trainable = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    B, L = 256, 50
    per_pass = n_batches(len(train_ids), B, L)
    planned = int(round(passes * per_pass))
    print(f"\n[{name}] 2-layer GRU H={H}, {trainable:,} params (target {target:,}), lr={lr}, {planned} updates", flush=True)

    history, recent, update, start = [], collections.deque(maxlen=200), 0, time.perf_counter()
    while update < planned:
        h = None
        for x, y in stream_batches(train_ids, B, L):
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, update / max(1, planned)))))
            for group in opt.param_groups:
                group["lr"] = cur_lr
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            logits, h = model(x, h)
            h = h.detach()
            loss = F.cross_entropy(logits.reshape(-1, vocab.size), y.reshape(-1)) / math.log(2.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update += 1
            recent.append(loss.item())
            if update % 400 == 0 or update == planned:
                print(f"  update {update:5d}/{planned}  train {sum(recent)/len(recent):.3f} bpc  {(time.perf_counter()-start)/60:.1f} min", flush=True)
            if update >= planned:
                break
        held = eval_gru(model, held_ids, dev)
        history.append(dict(passes=update / per_pass, updates=update, train_bits=sum(recent) / len(recent),
                            held_out_bits=held, seconds=time.perf_counter() - start))
        print(f"  after {update/per_pass:.2f} passes: held-out {held:.3f} bpc", flush=True)

    return dict(
        name=name, arch="2layer_gru", hidden=H, trainable=trainable, match_nodes=match_nodes,
        lr=lr, passes=passes, history=history, held_out_bits=history[-1]["held_out_bits"],
        seconds=time.perf_counter() - start,
        sample=generate_gru(model, vocab, "Once upon a time", 300, dev, seed=seed),
    )


@torch.no_grad()
def eval_transformer(model, ids, dev, L, B=64):
    total, n = 0.0, 0
    for x, y in stream_batches(ids, B, L):
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, model.V), y.reshape(-1)) / math.log(2.0)
        total += loss.item() * x.numel()
        n += x.numel()
    return total / n


@torch.no_grad()
def generate_transformer(model, vocab, prompt, n_chars, dev, temperature=0.8, seed=42):
    g = torch.Generator(device=dev).manual_seed(seed)
    out = vocab.encode(prompt).tolist()
    for _ in range(n_chars):
        ctx = out[-model.max_len:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(torch.tensor([ctx], device=dev))
        p = torch.softmax(logits[0, -1].float() / temperature, dim=-1)
        out.append(int(torch.multinomial(p, 1, generator=g)))
    return vocab.decode(out)


def run_transformer(name, train_ids, held_ids, vocab, d_model, n_head, n_layer, ctx_len, lr, passes, dev, seed=42):
    torch.manual_seed(seed)
    model = CausalTransformerLM(vocab.size, d_model=d_model, n_head=n_head, n_layer=n_layer, max_len=ctx_len).to(dev)
    trainable = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Match characters per optimizer update: 256 * 50 = 12,800 chars/update
    B = max(16, 12800 // ctx_len)
    L = ctx_len
    per_pass = n_batches(len(train_ids), B, L)
    planned = int(round(passes * per_pass))
    print(f"\n[{name}] Transformer {n_layer}L d={d_model} h={n_head} ctx={ctx_len}, {trainable:,} params, B={B}, lr={lr}, {planned} updates", flush=True)

    history, recent, update, start = [], collections.deque(maxlen=200), 0, time.perf_counter()
    while update < planned:
        for x, y in stream_batches(train_ids, B, L):
            # 100-step linear warmup + cosine decay
            if update < 100:
                cur_lr = lr * (update + 1) / 100.0
            else:
                prog = min(1.0, (update - 100) / max(1, planned - 100))
                cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for group in opt.param_groups:
                group["lr"] = cur_lr
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, vocab.size), y.reshape(-1)) / math.log(2.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update += 1
            recent.append(loss.item())
            if update % 400 == 0 or update == planned:
                print(f"  update {update:5d}/{planned}  train {sum(recent)/len(recent):.3f} bpc  {(time.perf_counter()-start)/60:.1f} min", flush=True)
            if update >= planned:
                break
        held = eval_transformer(model, held_ids, dev, L=ctx_len)
        history.append(dict(passes=update / per_pass, updates=update, train_bits=sum(recent) / len(recent),
                            held_out_bits=held, seconds=time.perf_counter() - start))
        print(f"  after {update/per_pass:.2f} passes: held-out {held:.3f} bpc", flush=True)

    held_50 = eval_transformer(model, held_ids, dev, L=50)
    return dict(
        name=name, arch="causal_transformer", d_model=d_model, n_head=n_head, n_layer=n_layer,
        ctx_len=ctx_len, trainable=trainable, lr=lr, passes=passes, history=history,
        held_out_bits=history[-1]["held_out_bits"], held_out_bits_ctx50=held_50,
        seconds=time.perf_counter() - start,
        sample=generate_transformer(model, vocab, "Once upon a time", 300, dev, seed=seed),
    )


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    text = load_text(TEXT_PATH)
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, 64)
    train_ids = vocab.encode(train_text)
    held_ids = vocab.encode(held_text)[:300_000]
    floor = floor_bits(train_ids, held_ids, vocab.size)
    print(f"Phase 0 strong baselines on TinyStories-valid.txt ({len(text):,} chars), floor={floor['letter_pairs']:.3f} bpc", flush=True)

    t0 = time.perf_counter()
    results = dict(
        text="TinyStories-valid.txt",
        floor=floor,
        locked_circuit_reference=dict(pilot_2048_bpc=1.381, main_4096_bpc=[1.283, 1.290, 1.298]),
        runs=[],
    )
    # 1. 2-layer GRU ~8.1M params (matching 2,048-node circuit) at lr=1e-3 and lr=5e-4
    results["runs"].append(run_2layer_gru("gru2_8m_lr1e3", train_ids, held_ids, vocab, 2048, lr=1e-3, passes=3.0, dev=dev))
    results["runs"].append(run_2layer_gru("gru2_8m_lr5e4", train_ids, held_ids, vocab, 2048, lr=5e-4, passes=3.0, dev=dev))
    # 2. 2-layer GRU ~33.0M params (matching 4,096-node circuit) at lr=5e-4
    results["runs"].append(run_2layer_gru("gru2_33m_lr5e4", train_ids, held_ids, vocab, 4096, lr=5e-4, passes=3.0, dev=dev))
    # 3. Small Causal Transformer (~10.7M params, 6L d=384, ctx=256)
    results["runs"].append(run_transformer("tx_6L_384d_ctx256", train_ids, held_ids, vocab, d_model=384, n_head=6, n_layer=6, ctx_len=256, lr=1e-3, passes=3.0, dev=dev))

    results["total_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\n=== PHASE 0 SUMMARY ===", flush=True)
    for r in results["runs"]:
        print(f"  {r['name']:20s}  params={r['trainable']:10,d}  held_out={r['held_out_bits']:.3f} bpc  ({r['seconds']/60:.1f} min)", flush=True)
    print(f"Saved to {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
