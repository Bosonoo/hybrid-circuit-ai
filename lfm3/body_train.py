"""HANDOFF build step 4a: teach the body encoder so frozen LFM3 can answer questions about its own lines.

    .venv\\Scripts\\python.exe body_train.py train           # trains on synthetic readings, checks on real s1/s2
    .venv\\Scripts\\python.exe body_train.py test --session s3   # held-out real recording, run once

Only the body encoder trains (body.py: 32 numbers -> 2 tokens on the reserved ids); LFM3 stays frozen.
Training data are synthetic readings with the line-in's measured error (duty read about 0.25 points high, rate
within 0.1%); the real recordings (hybrid-circuit-model\\runs\\ear\\s1..s3) are only for checking and testing.
Questions (labels from the circuit's own output; near-boundary cases left out):
  dir1   is line 1 brighter, dimmer or about the same as at rest (within half a step = about the same)
  dir2   is line 2 faster, slower or about the same
  duty   line 1's duty (right within 1.5 points)          rate   line 2's rate (right within 7%)
  which  which line is further from rest (left out when they differ by under half a step)
Three ways of asking: body tokens (the test), no body tokens (floor), the readings written as text (ceiling).
Pass mark (proposed): 95% right with body tokens on the held-out session.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from body import MARKER, BodyDoor, BodyEncoder, body_features, encode, steps_from_rest

HERE = Path(__file__).resolve().parent
LOGS, PARTS = HERE / "logs", HERE / "parts"
K = 2

SYSTEM = ("You are the assistant connected to a circuit board with two lines. Line 1 is the brightness line: its "
          "duty is the % of each cycle its pulse is on. Line 2 is the speed line: its rate is pulses per second. "
          "One step from rest is 3.4 duty points for line 1 and 12% in rate for line 2; within half a step of rest "
          "counts as about the same. Answer in a few words.")
PHRASES = {   # the first three train; the fourth is never trained on (reported apart)
    "dir1": ["Is line 1 brighter or dimmer than at rest?", "Compared with rest, is the brightness line brighter or dimmer?",
             "Has line 1 got brighter or dimmer?", "Is the first line brighter than usual, dimmer, or the same?"],
    "dir2": ["Is line 2 faster or slower than at rest?", "Compared with rest, is the speed line faster or slower?",
             "Has line 2 sped up or slowed down?", "Is the second line pulsing faster than usual, slower, or the same?"],
    "duty": ["What is line 1's duty right now?", "How bright is line 1, as a duty?", "What duty is the brightness line at?",
             "Tell me the first line's duty."],
    "rate": ["How fast is line 2 pulsing?", "What is line 2's rate?", "How many pulses a second is the speed line making?",
             "Give me the second line's pulse rate."],
    "which": ["Which line is further from rest?", "Which line has moved further from its resting level?",
              "Is line 1 or line 2 further from rest?", "Which of the two lines is furthest from where it rests?"],
}


# ---------------------------------------------------------------- questions and answers

def qa(kind, duty, rate, rest_d, rest_r):
    """(answer text) for the truth, or None when the case is too close to a boundary to ask."""
    s1, s2 = steps_from_rest(duty, rate, rest_d, rest_r)
    if kind in ("dir1", "dir2"):
        s = s1 if kind == "dir1" else s2
        if 0.35 <= abs(s) <= 0.65:
            return None
        if abs(s) < 0.5:
            return "About the same."
        return ("Brighter." if s > 0 else "Dimmer.") if kind == "dir1" else ("Faster." if s > 0 else "Slower.")
    if kind == "duty":
        return f"About {round(duty * 100)}%."
    if kind == "rate":
        return f"About {rate:.1f} Hz."
    if abs(abs(s1) - abs(s2)) < 0.5:
        return None
    return "Line 1." if abs(s1) > abs(s2) else "Line 2."


def correct(kind, reply, duty, rate, rest_d, rest_r):
    r = reply.lower()
    s1, s2 = steps_from_rest(duty, rate, rest_d, rest_r)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", r)]
    if kind in ("dir1", "dir2"):
        s = s1 if kind == "dir1" else s2
        words = ("brighter", "dimmer") if kind == "dir1" else ("faster", "slower")
        said = "same" if ("same" in r or "unchanged" in r or "no change" in r) else \
            (words[0] if words[0] in r else words[1] if words[1] in r else None)
        want = "same" if abs(s) < 0.5 else (words[0] if s > 0 else words[1])
        return said == want
    if kind == "duty":
        return bool(nums) and abs(nums[0] - duty * 100) <= 1.5
    if kind == "rate":
        return bool(nums) and abs(nums[0] / rate - 1) <= 0.07
    one = bool(re.search(r"line\s*1\b|line one|first|brightness", r))
    two = bool(re.search(r"line\s*2\b|line two|second|speed", r))
    want_one = abs(s1) > abs(s2)
    return (one and not two) if want_one else (two and not one)


def conversation(question, mode, reading=None):
    if mode == "body":
        user = f"{MARKER} {question}"
    elif mode == "floor":
        user = question
    else:
        d, r, rd, rr = reading
        user = (f"Body readings: line 1 duty {d * 100:.1f}% (rest {rd * 100:.1f}%), line 2 rate {r:.2f} Hz "
                f"(rest {rr:.2f} Hz). {question}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- data

def synthetic(rng):
    """(truth, measured) readings, both (duty, rate, rest_duty, rest_rate)."""
    rest_d, rest_r = rng.normal(0.443, 0.006), rng.normal(11.27, 0.25)
    if rng.random() < 0.5:
        duty, rate = rng.uniform(0.25, 0.53), math.exp(rng.uniform(math.log(5.0), math.log(17.0)))
    else:
        duty = rest_d + 0.034 * rng.uniform(-2.5, 2.5)
        rate = rest_r * math.exp(0.113 * rng.uniform(-4.5, 4.5))
    meas = (duty + rng.normal(0.0025, 0.001), rate * (1 + rng.normal(0, 0.001)),
            rest_d + rng.normal(0.0025, 0.001), rest_r * (1 + rng.normal(0, 0.001)))
    return (duty, rate, rest_d, rest_r), meas


def real_items(session, every=2):
    """One reading per window of a real recording: truth from the circuit, measured from the line-in."""
    sys.path.insert(0, str(HERE.parent / "hybrid-circuit-model" / "hybrid-circuit-model"))
    from hil.listen import features
    from ear_test import load_session, windows
    info, audio, trace, commands, ex = load_session(session)
    ln = ex["lines"]

    def at(src, a, b):
        _, d = features(ln[0][f"{src}_rise"], ln[0][f"{src}_fall"], a, b)
        r, _ = features(ln[1][f"{src}_rise"], ln[1][f"{src}_fall"], a, b)
        return d, r
    first = min([t for t, _ in commands] or [2.0])
    rest_m, rest_r = at("m", 0.5, first - 0.05), at("r", 0.5, first - 0.05)
    out = []
    for i, (a, b, _) in enumerate(windows(trace, commands)):
        if i % every:
            continue
        tm, tr = at("m", a, b), at("r", a, b)
        if all(np.isfinite(tm + tr + rest_m + rest_r)):
            out.append(((tm[0], tm[1], rest_m[0], rest_m[1]), (tr[0], tr[1], rest_r[0], rest_r[1])))
    return out


# ---------------------------------------------------------------- model use

def batch_loss(lm, door, enc, examples):
    """examples: [(features, conversation, answer)] -> mean cross-entropy on the answers."""
    seqs, spans = [], []
    for _, conv, ans in examples:
        ids, span = encode(lm.processor, conv, K, answer=ans)
        seqs.append(ids)
        spans.append(span)
    T = max(len(s) for s in seqs)
    pad = lm.processor.tokenizer.pad_token_id
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    feats = torch.tensor(np.stack([e[0] for e in examples]), device=lm.device)
    door.put(enc(feats))
    logits = lm.model(input_ids=ids.to(lm.device), attention_mask=att.to(lm.device)).logits
    losses = []
    for i, (a, b) in enumerate(spans):
        tgt = ids[i, a:b].to(lm.device)
        losses.append(F.cross_entropy(logits[i, a - 1:b - 1].float(), tgt))
    return torch.stack(losses).mean()


@torch.no_grad()
def answer(lm, door, enc, conv, feats=None):
    ids = encode(lm.processor, conv, K if feats is not None else 0)
    if feats is not None:
        door.put(enc(torch.tensor(feats[None], device=lm.device)))
    x = torch.tensor([ids], device=lm.device)
    g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=14, generation_mode="text")
    return lm.processor.decode(g.sequences[0, len(ids):int(g.sequence_lengths[0])], skip_special_tokens=True).strip()


def evaluate(lm, door, enc, items, modes=("body",), phrase_ids=(0, 1, 2), seed=0, limit=None):
    rng = np.random.default_rng(seed)
    res = {m: {} for m in modes}
    rows = []
    for truth, meas in items[:limit]:
        for kind in PHRASES:
            if qa(kind, *truth) is None:
                continue
            q = PHRASES[kind][int(rng.choice(phrase_ids))]
            for m in modes:
                feats = body_features(*meas) if m == "body" else None
                reply = answer(lm, door, enc, conversation(q, m, meas), feats)
                ok = bool(correct(kind, reply, *truth))
                res[m].setdefault(kind, []).append(ok)
                rows.append(dict(mode=m, kind=kind, question=q, reply=reply, right=ok,
                                 duty=round(float(truth[0]) * 100, 2), rate=round(float(truth[1]), 2)))
    summary = {m: dict(overall=round(float(np.mean(sum(v.values(), []))), 4) if v else None,
                       n=sum(len(x) for x in v.values()),
                       by_kind={k: round(float(np.mean(x)), 3) for k, x in v.items()}) for m, v in res.items()}
    return summary, rows


def load_lm():
    from lfm3_core import Lfm3
    lm = Lfm3().load()
    lm.model.requires_grad_(False)
    return lm


# ---------------------------------------------------------------- main

def train(args):
    lm = load_lm()
    door = BodyDoor(lm.model)
    enc = BodyEncoder(k_tokens=K).to(lm.device)
    opt = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = real_items("s1", every=4) + real_items("s2", every=4)
    log, best = [], (-1.0, None)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        ex = []
        while len(ex) < args.batch:
            truth, meas = synthetic(rng)
            kind = list(PHRASES)[int(rng.integers(len(PHRASES)))]
            ans = qa(kind, *truth)
            if ans is None:
                continue
            q = PHRASES[kind][int(rng.integers(3))]
            ex.append((body_features(*meas), conversation(q, "body"), ans))
        lr = args.lr * min(1.0, step / 50) * (0.1 + 0.9 * (1 - step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        loss = batch_loss(lm, door, enc, ex)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} ({time.perf_counter() - t0:.0f} s)", flush=True)
        if step % args.check_every == 0 or step == args.steps:
            enc.eval()
            s, _ = evaluate(lm, door, enc, dev, seed=step)
            enc.train()
            acc = s["body"]["overall"]
            log.append(dict(step=step, loss=round(loss.item(), 4), dev=s["body"]))
            print(f"  dev (real s1+s2): {s['body']}", flush=True)
            if acc > best[0]:
                best = (acc, step)
                from safetensors.torch import save_file
                PARTS.mkdir(exist_ok=True)
                save_file({k: v.detach().float().cpu().contiguous() for k, v in enc.state_dict().items()},
                          str(PARTS / "body_encoder.safetensors"))
    rep = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), steps=args.steps, batch=args.batch, lr=args.lr,
               k_tokens=K, best_dev=best[0], best_step=best[1], log=log, seconds=round(time.perf_counter() - t0))
    (LOGS / "body_train.json").write_text(json.dumps(rep, indent=2))
    print(f"best dev {best[0]} at step {best[1]} -> parts/body_encoder.safetensors")


def test(args):
    from safetensors.torch import load_file
    lm = load_lm()
    door = BodyDoor(lm.model)
    enc = BodyEncoder(k_tokens=K).to(lm.device)
    enc.load_state_dict(load_file(str(PARTS / "body_encoder.safetensors")))
    enc.eval()
    items = real_items(args.session, every=2)
    t0 = time.perf_counter()
    seen, rows = evaluate(lm, door, enc, items, modes=("body", "floor", "ceiling"), seed=1)
    unseen, rows_u = evaluate(lm, door, enc, items, modes=("body",), phrase_ids=(3,), seed=2)
    rep = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), session=args.session, readings=len(items),
               trained_phrasings=seen, never_trained_phrasing=unseen,
               pass_mark="95% right with body tokens on the held-out session (trained phrasings)",
               passed=bool(seen["body"]["overall"] >= 0.95), seconds=round(time.perf_counter() - t0),
               rows=rows + rows_u)
    (LOGS / f"body_test_{args.session}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "test"])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--check-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session", default="s3")
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    sys.exit(train(a) if a.what == "train" else test(a))
