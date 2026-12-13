#!/usr/bin/env python3
"""Y2: uneven typing, practised.

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y2_uneven.txt.

  python -I -B -u y2_uneven.py check
  python -I -B -u y2_uneven.py train --seed 1      # HdtU: train, then timing.py's test
  python -I -B -u y2_uneven.py eval_orig --seed 1  # the original H-dt, re-tested on the same computer
  python -I -B -u y2_uneven.py digest

H-dt trained again with timing.py's recipe (train_hdt, copied unchanged below) and one change: on a quarter of
practice turns, every character of the question line is followed by 0-9 silent characters (20-200 ms between
characters), as timing.py's slow-typing test draws them. Networks go to remember.WORK as timing_<stage>_HdtU_s<seed>.pt;
results to results/y2_uneven/.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remember as rm  # noqa: E402
import timing as tm  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "y2_uneven"
P_UNEVEN = 0.25
GAP_MAX = 9


class UnevenTurns(tn.Turns):
    """turns.Turns.one, copied, with gaps of 0-9 silences after each character of the question line on a quarter of
    turns. Counts what it did in self.stats (for the selftest)."""

    stats = None

    def one(self, rng, n_turns=None):
        if self.stats is None:
            self.stats = dict(turns=0, uneven=0, gaps=[])
        n = int(rng.integers(1, self.max_turns + 1)) if n_turns is None else n_turns
        out, heard, said = self.encode("\n"), 1, []
        prev = None
        for t in range(n):
            last = t == n - 1
            q = a = None
            fol = False
            if prev is not None and prev[2] and prev[2]["cat"] in tn.FOLLOW and rng.random() < tn.FOLLOW_SHARE:
                pats = {p: ix for p, ix in self.by_sp[(prev[2]["cat"], prev[2]["subject"])].items()
                        if p != prev[2]["pattern"]}
                if pats:
                    p = sorted(pats)[int(rng.integers(len(pats)))]
                    qq, aa_, mt = self.recs[pats[p][int(rng.integers(len(pats[p])))]]
                    q, a, fol, cur = tn.follow_q(mt), aa_, True, (qq, aa_, mt)
            if q is None:
                for _ in range(50):
                    cur = self.recs[int(rng.integers(len(self.recs)))]
                    q, a = cur[0], cur[1]
                    if last or len(f"Q: {q}\nA: {a}\n\n") <= self.cut:
                        break
            rec = f"Q: {q}\nA: {a}\n\n"
            if not last and len(rec) > self.cut:
                break
            rec = rec[:self.cut]
            if heard + len(rec) > self.max_heard:
                break
            qline = rec.index("\n") + 1
            if t > 0:
                out += [self.sil] * int(rng.integers(1, self.sil_max + 1))
            q_ids = self.encode(rec[:qline])
            self.stats["turns"] += 1
            if rng.random() < P_UNEVEN:                    # the one change: uneven typing of the question line
                self.stats["uneven"] += 1
                spaced = []
                for c in q_ids:
                    spaced.append(c)
                    g = int(rng.integers(0, GAP_MAX + 1))
                    self.stats["gaps"].append(g)
                    spaced += [self.sil] * g
                q_ids = spaced
            out += q_ids
            if rng.random() < 0.5:
                out += [self.sil] * int(rng.integers(1, self.sil_max + 1))
            out += self.encode(rec[qline:])
            heard += len(rec)
            said.append((q, a, fol))
            prev = cur
        return np.array(out, dtype=np.int64), said


def ckpt(stage, seed):
    return rm.WORK / f"timing_{stage}_HdtU_s{seed}.pt"


def train_stage(net, vocab, NL, seed, data_name, passes, lr0, chunk, max_updates=0, say=print):
    """timing.train_hdt's loop for one stage, unchanged, on UnevenTurns."""
    rm.set_data(data_name)
    tr, held = rm.records(vocab)
    mt, mh = rm.TURNS_SHAPE[data_name]
    runs = UnevenTurns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
    batch = 128
    per_pass = len(tr) // batch
    planned = int(round(passes * per_pass))
    todo = min(planned, max_updates) if max_updates else planned
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    t0 = time.perf_counter()
    recent, losses = [], []
    say(f"  stage {data_name}: {planned} updates, lr {lr0}, chunk {chunk}")
    for u in range(todo):
        x, y, m = (torch.from_numpy(a).to(net.out.weight.device)
                   for a in rm.make_batch(runs.batch(seed, u, batch), None, NL, False))
        for grp in opt.param_groups:
            grp["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, u / max(1, planned)))))
        opt.zero_grad(set_to_none=True)
        bits, msum = 0.0, m.sum()
        for i in range(0, x.shape[0], chunk):
            mc = m[i:i + chunk]
            Tc = int(mc.sum(0).nonzero().max()) + 1
            b = net.seq_loss(x[i:i + chunk, :Tc], y[i:i + chunk, :Tc], mc[:, :Tc])
            part = b * (mc.sum() / msum)
            part.backward()
            bits = bits + float(part.detach())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append(bits)
        losses.append(bits)
        if (u + 1) % 100 == 0 or u + 1 == todo:
            say(f"  {time.strftime('%H:%M:%S')} {data_name} upd {u + 1:4d}/{planned} train={np.mean(recent):.3f} bpc "
                f"{(time.perf_counter() - t0) / (u + 1):.2f} s/upd")
            recent = []
    return losses, runs.stats, time.perf_counter() - t0


def evaluate(net, vocab, seed, dev, name, extra=None):
    net.eval()
    res = tm.eval_model_timing(f"{name}_s{seed}", net, vocab, dev, seed=seed, pauses=(0, 1, 5, 20, 60), do_slow=True)
    res.update(extra or {})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved {name}_s{seed}.json", flush=True)


def cmd_train(seed, dev):
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    net = tm.HDeltaT(vocab.size, seed, dev)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"HdtU s{seed}: H={net.H}, {n_train:,} trainable", flush=True)
    t_all, secs = time.perf_counter(), {}
    for stage, data_name, passes, lr0, chunk in (("turns", "turns", 10.0, 0.002, 32),
                                                 ("turns12", "turns12", 2.0, 0.0005, 8)):
        _, stats, s = train_stage(net, vocab, NL, seed, data_name, passes, lr0, chunk)
        secs[stage] = round(s, 1)
        rm.WORK.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=net.state_dict(), H=net.H, seed=seed, stage=stage, trainable=n_train,
                        uneven=dict(share=P_UNEVEN, gap_max=GAP_MAX)), ckpt(stage, seed))
        print(f"  saved {ckpt(stage, seed).name}; uneven turns {stats['uneven']} of {stats['turns']}", flush=True)
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    evaluate(net, vocab, seed, dev, "HdtU", dict(train_seconds=secs, total_seconds=round(time.perf_counter() - t_all, 1)))


def cmd_eval_orig(seed, dev):
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    saved = torch.load(tm.hdt_ckpt("turns12", seed), map_location=dev, weights_only=False)
    net = tm.HDeltaT(vocab.size, seed, dev, H=saved["H"])
    net.load_state_dict(saved["model"])
    evaluate(net, vocab, seed, dev, "Hdt", dict(source=tm.hdt_ckpt("turns12", seed).name))


def digest():
    lines = ["Y2: UNEVEN TYPING, PRACTISED (y2_uneven.py; pass_marks_y2_uneven.txt). New-pairing naming, %; both on Modal.",
             "net   seed | even (0 s)  1 s    5 s    20 s   60 s  | uneven typing | follow-up 0 s / 60 s | Y2a  Y2b"]
    got, verdict = {}, []
    for name in ("Hdt", "HdtU"):
        for seed in (1, 2, 3):
            p = OUT / f"{name}_s{seed}.json"
            if p.exists():
                got[(name, seed)] = json.loads(p.read_text(encoding="utf-8"))
    for seed in (1, 2, 3):
        for name in ("Hdt", "HdtU"):
            r = got.get((name, seed))
            if r is None:
                lines.append(f"{name:5s} {seed}    | not finished")
                continue
            pz = r["pauses"]
            nm = lambda k: pz[k]["new_pairing_named_pct"]  # noqa: E731
            slow = r["slow_typing"]["new_pairing_named_pct"]
            mark = ""
            if name == "HdtU" and ("Hdt", seed) in got:
                o = got[("Hdt", seed)]["pauses"]
                a = slow >= nm("0s") - 5.0
                b = nm("0s") >= o["0s"]["new_pairing_named_pct"] - 2.0 and nm("60s") >= o["60s"]["new_pairing_named_pct"] - 2.0
                verdict.append(a and b)
                mark = f"{'ok' if a else 'x':4s} {'ok' if b else 'x'}"
            lines.append(f"{name:5s} {seed}    | {nm('0s'):6.1f} {nm('1s'):6.1f} {nm('5s'):6.1f} {nm('20s'):6.1f} {nm('60s'):6.1f} | "
                         f"{slow:6.1f}        | {pz['0s']['followup_named_pct']:5.1f} / {pz['60s']['followup_named_pct']:5.1f}   | {mark}")
    lines.append("")
    lines.append(f"Y2: {'PASS' if len(verdict) == 3 and all(verdict) else ('FAIL' if len(verdict) == 3 else 'not judged yet')}"
                 " (prediction 65%)")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def check(dev):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    mt, mh = rm.TURNS_SHAPE["turns12"]
    runs = UnevenTurns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
    rng = np.random.default_rng(11)
    samples = [runs.one(rng) for _ in range(400)]
    st = runs.stats
    share = st["uneven"] / max(1, st["turns"])
    g = np.array(st["gaps"])
    ck(abs(share - P_UNEVEN) < 0.04 and g.min() == 0 and g.max() == GAP_MAX and abs(g.mean() - 4.5) < 0.3,
       f"{st['uneven']} of {st['turns']} turns typed unevenly ({share:.3f}); gaps 0-{g.max()}, mean {g.mean():.2f}")
    exact = all([int(c) for c in ids if c != rm.SIL] ==
                runs.encode("\n") + [c for q, a, _ in said for c in runs.encode(f"Q: {q}\nA: {a}\n\n"[:rm.CUT])]
                for ids, said in samples)
    ck(exact, "with the silences taken out, every run is exactly turns.py's text for its turns")
    inside_q = True
    for ids, _ in samples:
        state, last2 = "out", ""
        for c in ids:
            if c == rm.SIL:
                inside_q = inside_q and state != "answer"
                continue
            ch = vocab.decode([int(c)])
            last2 = (last2 + ch)[-2:]
            if last2 == "A:":
                state = "answer"
            elif ch == "\n" and state == "answer":
                state = "out"
    ck(inside_q, "no silence ever falls inside an answer (the gaps sit in question lines only)")
    net = tm.HDeltaT(vocab.size, 3, dev)
    x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch([s[0] for s in samples[:16]], None, NL, False))
    xc, dt, yc, mc = net.compress_batch(x, y, m)
    ck(xc.shape[1] == int((x >= 0).sum(1).max()) and float(dt.max()) >= math.log(2.0),
       f"compress_batch keeps every character and reads the gaps as elapsed time (largest log-gap {float(dt.max()):.2f})")
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    net = tm.HDeltaT(vocab.size, 1, dev)
    losses, _, _ = train_stage(net, vocab, NL, 1, "turns", 10.0, 0.002, 32, max_updates=2, say=lambda s: None)
    ck(len(losses) == 2 and all(math.isfinite(v) for v in losses), f"two updates train with a finite loss {losses}")
    print("selftest PASS" if not fails else f"selftest FAIL ({len(fails)})", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "eval_orig", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "train":
        cmd_train(a.seed, dev)
    elif a.cmd == "eval_orig":
        cmd_eval_orig(a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
