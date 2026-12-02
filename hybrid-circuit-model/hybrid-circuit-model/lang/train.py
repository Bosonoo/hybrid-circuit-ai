"""Train the circuit character model on a text file: one run of the language experiment.

    python -I lang/train.py --text PATH --name pilot_circuit --nodes 2048 --passes 3

Writes <out-dir>/lang_<name>.json (results) and <ckpt-dir>/lang_<name>.pt (the latest
checkpoint). A run that was stopped carries on from its checkpoint when started again
with the same settings.
"""
import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lang.chars import Vocab, floor_bits, load_text, n_batches, split_text, stream_batches  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402

DATA = ROOT.parents[2] / "data"          # beside the git repo, not inside it


def evaluate(model, ids, dev, steps_per_char, dt, B=64, L=50):
    """Bits per character on held-out text, reading it in order from a rest state."""
    bits, n = 0.0, 0
    v = model.rest_state(B)
    with torch.no_grad():
        for x, y in stream_batches(ids, B, L):
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            b, v = model.chunk_loss(x, y, v, steps_per_char, dt)
            bits += b.item() * x.numel()
            n += x.numel()
    return bits / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--nodes", type=int, default=2048)
    ap.add_argument("--passes", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--steps-per-char", default="2,4",
                    help="exact steps per character; with several values, each update uses one of them at random")
    ap.add_argument("--char-ms", type=float, default=20.0, help="how long one character lasts")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vocab", type=int, default=64)
    ap.add_argument("--eval-chars", type=int, default=300_000)
    ap.add_argument("--max-updates", type=int, default=0, help="stop early after this many updates (0 = no cap)")
    ap.add_argument("--out-dir", default=str(ROOT / "runs"))
    ap.add_argument("--ckpt-dir", default=str(DATA / "lang_runs"))
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--log-every", type=int, default=50)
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

    gpu_free = torch.cuda.mem_get_info()[0] / 2**30 if dev == "cuda" else None     # before this run takes any
    model = CircuitLM(vocab.size, a.nodes, seed=a.seed, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    per_pass = n_batches(len(train_ids), a.batch, a.chunk)
    planned = int(round(a.passes * per_pass))
    total = min(planned, a.max_updates) if a.max_updates else planned
    # A character always lasts char_ms; the step is char_ms / steps. Training mixes the listed step
    # sizes so the circuit cannot lean on any one of them, and the finished circuit is then tested
    # on a step half the size of the smallest it was trained on.
    steps = sorted({int(s) for s in a.steps_per_char.split(",")})
    char_s = a.char_ms / 1000.0
    pick = np.random.default_rng(a.seed).integers(0, len(steps), planned + 1)
    config = dict(text=Path(a.text).name, text_chars=len(text), nodes=a.nodes, batch=a.batch, chunk=a.chunk,
                  steps_per_char=steps, char_ms=a.char_ms, lr=a.lr, seed=a.seed, vocab=vocab.size)
    out_dir, ckpt_dir = Path(a.out_dir), Path(a.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt, result_path = ckpt_dir / f"lang_{a.name}.pt", out_dir / f"lang_{a.name}.json"

    state = dict(update=0, history=[], seconds=0.0)
    v = model.rest_state(a.batch)
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=dev, weights_only=False)
        if saved["config"] == config:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            state, v = saved["state"], saved["v"]
            print(f"carrying on from update {state['update']}", flush=True)
        else:
            print("the checkpoint was made with other settings: starting again", flush=True)

    print(f"{a.name}: {a.nodes} nodes, {model.links:,} links, {CircuitLM.trainable_count(vocab.size, a.nodes):,} trainable; "
          f"{len(train_ids):,} training characters, {vocab.size} symbols; {per_pass} updates per pass, {total} planned; "
          f"floor {floor['letter_pairs']:.3f} bits/char", flush=True)

    def results(finished):
        last = state["history"][-1] if state["history"] else {}
        return dict(name=a.name, kind="circuit", config=config, nodes=a.nodes, links=model.links,
                    trainable=CircuitLM.trainable_count(vocab.size, a.nodes), floor=floor, history=state["history"],
                    held_out_bits=last.get("held_out_bits"), updates=state["update"], planned_updates=planned,
                    seconds=state["seconds"], finished=finished,
                    chars_per_second=state["update"] * a.batch * a.chunk / max(state["seconds"], 1e-9),
                    peak_GB=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None,
                    gpu_free_GB_at_start=gpu_free, torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")

    def save(finished=False):
        torch.save(dict(config=config, model=model.state_dict(), opt=opt.state_dict(), state=state, v=v.detach()),
                   ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)
        result_path.write_text(json.dumps(results(finished), indent=2))

    recent = collections.deque(maxlen=a.log_every)
    clock = last_save = time.perf_counter()

    def tick():
        nonlocal clock
        now = time.perf_counter()
        state["seconds"] += now - clock
        clock = now

    while state["update"] < total:
        skip = state["update"] % per_pass
        if skip == 0:
            v = model.rest_state(a.batch)                       # each pass starts the readers afresh
        for i, (x, y) in enumerate(stream_batches(train_ids, a.batch, a.chunk)):
            if i < skip:
                continue
            lr = a.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, state["update"] / max(1, planned)))))
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            S = steps[int(pick[state["update"]])]
            # With finer steps the stretch is cut into shorter pieces, each its own training step,
            # so every backward pass holds the same number of circuit steps (and the same memory).
            width = max(1, a.chunk * steps[0] // S)
            seen = 0.0
            for xs, ys in zip(x.split(width, dim=1), y.split(width, dim=1)):
                bits, v = model.chunk_loss(xs, ys, v.detach(), S, char_s / S)
                if not torch.isfinite(bits):
                    tick()
                    result_path.write_text(json.dumps(dict(results(False), failed="the loss stopped being a number"), indent=2))
                    print("FAILED: the loss stopped being a number", flush=True)
                    return 1
                opt.zero_grad(set_to_none=True)
                bits.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                seen += bits.item() * xs.numel()
            state["update"] += 1
            recent.append(seen / x.numel())
            if state["update"] % a.log_every == 0 or state["update"] == total:
                tick()
                print(f"update {state['update']:6d}/{total}  pass {state['update'] / per_pass:5.2f}  "
                      f"train {sum(recent) / len(recent):.3f} bits/char  "
                      f"{state['update'] * a.batch * a.chunk / state['seconds']:8,.0f} chars/s  "
                      f"{state['seconds'] / 60:6.1f} min", flush=True)
            if time.perf_counter() - last_save > a.ckpt_minutes * 60:
                tick()
                save()
                last_save = time.perf_counter()
            if state["update"] >= total or state["update"] % per_pass == 0:
                break
        tick()
        held = evaluate(model, held_ids, dev, steps[-1], char_s / steps[-1])
        clock = time.perf_counter()                             # evaluation time is not training time
        state["history"].append(dict(passes=state["update"] / per_pass, updates=state["update"],
                                     train_bits=sum(recent) / max(1, len(recent)), held_out_bits=held,
                                     seconds=state["seconds"]))
        print(f"after {state['update'] / per_pass:.2f} passes: held-out {held:.3f} bits/char "
              f"(floor {floor['letter_pairs']:.3f})", flush=True)
        save()
        last_save = time.perf_counter()

    # the finished model: the step-halving check, and a sample of its writing
    final = results(state["update"] >= planned)
    by_steps = {S: evaluate(model, held_ids, dev, S, char_s / S) for S in steps + [2 * steps[-1]]}
    final["held_out_by_steps_per_char"] = {str(S): b for S, b in by_steps.items()}
    final["held_out_bits"] = by_steps[steps[-1]]                        # at the finest step it was trained on
    final["held_out_bits_half_step"] = by_steps[2 * steps[-1]]          # at a step it never saw, half that size
    final["sample"] = model.generate(vocab, "Once upon a time", 300, steps_per_char=steps[-1],
                                     dt=char_s / steps[-1], seed=a.seed)
    result_path.write_text(json.dumps(final, indent=2))
    print("done: held-out bits/char by steps per character: "
          + ", ".join(f"{S}: {b:.3f}" for S, b in by_steps.items())
          + f" (the last is a step it never trained on); {final['seconds'] / 60:.1f} min of training", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
