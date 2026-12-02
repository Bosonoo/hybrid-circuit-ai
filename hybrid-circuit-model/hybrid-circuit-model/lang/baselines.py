"""The ceiling for the language experiment: an ordinary recurrent network of the same size.

    python -I lang/baselines.py --text PATH --name pilot_ceiling --match-nodes 2048 --passes 3

A GRU with as many trainable numbers as the circuit with --match-nodes nodes, trained on
the same text, in the same order, for the same number of passes. The floor (letter counts
and letter-pair counts) is worked out too and stored in every results file.
"""
import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lang.chars import Vocab, floor_bits, load_text, n_batches, split_text, stream_batches  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402


class GRULM(nn.Module):
    def __init__(self, V, H):
        super().__init__()
        self.V = V
        self.gru = nn.GRU(V, H, batch_first=True)
        self.out = nn.Linear(H, V)

    def forward(self, x, h=None):
        o, h = self.gru(F.one_hot(x, self.V).float(), h)
        return self.out(o), h


def matched_hidden(V, target):
    """Hidden size H whose GRU has about `target` numbers: 3H^2 + (4V + 6)H + V."""
    b = 4 * V + 6
    return max(8, int(round((-b + math.sqrt(b * b + 12 * (target - V))) / 6)))


def bits(model, x, y, h):
    logits, h = model(x, h)
    return F.cross_entropy(logits.reshape(-1, model.V), y.reshape(-1)) / math.log(2.0), h


def evaluate(model, ids, dev, B=64, L=50):
    total, n, h = 0.0, 0, None
    with torch.no_grad():
        for x, y in stream_batches(ids, B, L):
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            b, h = bits(model, x, y, h)
            total += b.item() * x.numel()
            n += x.numel()
    return total / n


@torch.no_grad()
def generate(model, vocab, prompt, n_chars, dev, temperature=0.8, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    out = vocab.encode(prompt).tolist()
    logits, h = model(torch.tensor([out], device=dev))
    for _ in range(n_chars):
        p = torch.softmax(logits[0, -1] / temperature, dim=-1)
        out.append(int(torch.multinomial(p, 1, generator=g)))
        logits, h = model(torch.tensor([[out[-1]]], device=dev), h)
    return vocab.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--match-nodes", type=int, default=2048)
    ap.add_argument("--passes", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vocab", type=int, default=64)
    ap.add_argument("--eval-chars", type=int, default=300_000)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "runs"))
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(a.seed)
    text = load_text(a.text)
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, a.vocab)
    train_ids = vocab.encode(train_text)
    held_ids = vocab.encode(held_text)[: a.eval_chars]
    floor = floor_bits(train_ids, held_ids, vocab.size)

    target = CircuitLM.trainable_count(vocab.size, a.match_nodes)
    H = matched_hidden(vocab.size, target)
    model = GRULM(vocab.size, H).to(dev)
    trainable = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    per_pass = n_batches(len(train_ids), a.batch, a.chunk)
    planned = int(round(a.passes * per_pass))
    total = min(planned, a.max_updates) if a.max_updates else planned
    print(f"{a.name}: GRU with {H} hidden units, {trainable:,} trainable (the circuit has {target:,}); "
          f"{per_pass} updates per pass, {total} planned; floor {floor['letter_pairs']:.3f} bits/char", flush=True)

    history, recent, update, start = [], collections.deque(maxlen=a.log_every), 0, time.perf_counter()
    while update < total:
        h = None
        for x, y in stream_batches(train_ids, a.batch, a.chunk):
            lr = a.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, update / max(1, planned)))))
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            loss, h = bits(model, x, y, h)
            h = h.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update += 1
            recent.append(loss.item())
            if update % a.log_every == 0 or update == total:
                print(f"update {update:6d}/{total}  pass {update / per_pass:5.2f}  "
                      f"train {sum(recent) / len(recent):.3f} bits/char  {(time.perf_counter() - start) / 60:5.1f} min", flush=True)
            if update >= total:
                break
        held = evaluate(model, held_ids, dev)
        history.append(dict(passes=update / per_pass, updates=update, train_bits=sum(recent) / max(1, len(recent)),
                            held_out_bits=held, seconds=time.perf_counter() - start))
        print(f"after {update / per_pass:.2f} passes: held-out {held:.3f} bits/char", flush=True)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = dict(name=a.name, kind="ceiling", hidden=H, trainable=trainable, matches_circuit_nodes=a.match_nodes,
                  circuit_trainable=target, floor=floor, history=history, held_out_bits=history[-1]["held_out_bits"],
                  updates=update, planned_updates=planned, seconds=time.perf_counter() - start,
                  finished=update >= planned,
                  config=dict(text=Path(a.text).name, text_chars=len(text), batch=a.batch, chunk=a.chunk, lr=a.lr,
                              seed=a.seed, vocab=vocab.size),
                  sample=generate(model, vocab, "Once upon a time", 300, dev, seed=a.seed))
    (out_dir / f"lang_{a.name}.json").write_text(json.dumps(result, indent=2))
    print(f"done: held-out {result['held_out_bits']:.3f} bits/char in {result['seconds'] / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
