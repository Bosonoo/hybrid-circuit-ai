#!/usr/bin/env python3
"""L2-dtL: L2-dt given a third practice stage of long conversations (runs of 1-36 turns).

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dtl.txt.

  python -I -B -u l2_dtl.py check                 # the data and one update; run l2_dt.py check first
  python -I -B -u l2_dtl.py train --seed 1        # the third stage from L2-dt's 12-turn network, then the tests
  python -I -B -u l2_dtl.py digest

Every network so far crowds in a long conversation: in Y1's 60-turn session it names the subject in 56-83% of the
first 12 turns and in 32-54% of the turns after (H, H-dt, L2 and L2-dt alike). Practice never went past 12 turns
(1,536 characters heard). Here L2-dt's finished 12-turn networks (layered_turns12_dt_L2_s<seed>.pt) practise one more
stage on runs of 1-36 turns (up to 4,608 characters heard), with the 12-turn stage's recipe otherwise unchanged:
2 passes (350 updates of 128 runs), lr 0.005 with layered.py's cosine, S drawn from 2 and 4, chunks of 4 rows. Then
layered.eval_stage, timing.py's card and Y1's 60-turn session, as for L2-dt.
Networks: layered_turns36_dt_L2_s<seed>.pt; results: results/l2_dtl/.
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
import talk  # noqa: E402
import turns as tn  # noqa: E402
import layered as ly  # noqa: E402
import l2_dt as l2  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "l2_dtl"
STAGE, MAX_TURNS, MAX_HEARD = "turns36", 36, 4608
PASSES, LR0, CHUNK, BATCH = 2.0, 0.005, 4, 128
rm.TURNS_SHAPE[STAGE] = (MAX_TURNS, MAX_HEARD)


def ckpt(seed):
    return ly.ckpt_path("L2", STAGE, seed, l2.TAG)


def long_runs(vocab):
    rm.set_data(STAGE)
    return tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL,
                    max_turns=MAX_TURNS, max_heard=MAX_HEARD)


def cmd_train(seed, dev):
    net, vocab = l2.load_dt(seed, dev)                 # L2-dt after its 12-turn stage
    net.train()
    runs = long_runs(vocab)
    NL, _ = rm.vocab_ids(vocab)
    tr, held = rm.records(vocab)
    planned = int(round(PASSES * (len(tr) // BATCH)))
    steps = (2, 4)
    pick = np.random.default_rng(seed).integers(0, len(steps), planned + 1)
    opt = torch.optim.Adam(net.parameters(), lr=LR0)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    recent, log, history = [], [], []
    print(f"L2-dtL s{seed}: from {l2.ly.ckpt_path('L2', 'turns12', seed, l2.TAG).name}; stage {STAGE}: {planned} updates, "
          f"lr {LR0}, chunk {CHUNK}", flush=True)
    for u in range(planned):
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(seed, u, BATCH), None, NL, False))
        S = steps[int(pick[u])]
        for grp in opt.param_groups:
            grp["lr"] = LR0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, u / max(1, planned)))))
        opt.zero_grad(set_to_none=True)
        bits, msum = 0.0, m.sum()
        ok_step = True
        for i in range(0, x.shape[0], CHUNK):
            mc = m[i:i + CHUNK]
            Tc = int(mc.sum(0).nonzero().max()) + 1
            b = net.seq_loss(x[i:i + CHUNK, :Tc], y[i:i + CHUNK, :Tc], mc[:, :Tc], S, talk.CHAR_S / S, ckpt=True)
            part = b * (mc.sum() / msum)
            if not torch.isfinite(part):
                ok_step = False
                break
            part.backward()
            bits += float(part.detach())
        if ok_step:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            recent.append(bits)
        else:
            opt.zero_grad(set_to_none=True)
        if (u + 1) % 25 == 0 or u + 1 == planned:
            b_m = round(float(np.mean(recent)), 4) if recent else 0.0
            log.append(dict(update=u + 1, train_bits=b_m))
            sec = time.perf_counter() - t0
            print(f"  {time.strftime('%H:%M:%S')} {STAGE} upd {u + 1:4d}/{planned} train={b_m:.3f} bpc "
                  f"{sec / (u + 1):.2f} s/upd {sec / 60:5.1f} min", flush=True)
            recent = []
        if (u + 1) in (planned // 2, planned):
            hb = ly.held_bits_chunked(net, held, dev, NL, chunk=CHUNK)
            history.append(dict(update=u + 1, held_out_bits=round(hb, 4)))
            print(f"    held out: {hb:.4f} bits/char", flush=True)
    secs = round(time.perf_counter() - t0, 1)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0
    rm.WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), arm="L2", seed=seed, stage=STAGE, W=net.W, gpn=net.gpn,
                    history=history, seconds=secs, peak_GB=peak), ckpt(seed))
    net.eval()
    ev = ly.eval_stage(net, vocab, dev, seed)
    print(f"  [{STAGE} EVAL] M1={ev['M1']}% M2={ev['M2']}% (ctrl {ev['M2_ctrl']}%) C1={ev['C1']}% "
          f"new_subj={ev['new_subj']}% T1={ev['T1']}% (ctrl {ev['T1_ctrl']}%) "
          f"S2={ev['S2_in']}/{ev['S2_fresh']} ({ev['S2_ratio']}%) loops={ev['loops']}% "
          f"S1={ev['S1_words']}/{ev['S1_fin']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"layered_dtl_L2_s{seed}.json").write_text(json.dumps(dict(
        arm="L2-dtL", seed=seed, start=f"layered_turns12_{l2.TAG}L2_s{seed}.pt", W=net.W, gpn=net.gpn,
        stages={STAGE: dict(updates=planned, seconds=secs, sec_per_update=round(secs / planned, 3), peak_GB=peak,
                            history=history, log=log, eval=ev)}), indent=1), encoding="utf-8")
    l2.OUT = OUT
    l2.after_training(net, vocab, dev, seed, f"L2dtL_s{seed}", f"timing_L2dtL_s{seed}.json")


def digest():
    lines = ["L2-dtL: L2-dt GIVEN A THIRD PRACTICE STAGE OF 1-36-TURN RUNS (l2_dtl.py; pass_marks_l2dtl.txt)", "",
             "Y1's 60-turn session, naming the subject by round of 12 turns (%), and the marks.",
             "net     seed | round 1  2     3     4     5    | rounds 2-5 | M2/ctrl     T1/ctrl     S2 ratio loops | "
             "0 s / 60 s naming | marks C1 C2 C3"]
    verdict = []
    for seed in (1, 2, 3):
        for name, out, run, tname in (("L2-dt", HERE / "results" / "l2_dt", f"layered_dt_L2_s{seed}.json", "L2dt"),
                                      ("L2-dtL", OUT, f"layered_dtl_L2_s{seed}.json", "L2dtL")):
            p, q = out / run, out / f"timing_{tname}_s{seed}.json"
            if not (p.exists() and q.exists()):
                lines.append(f"{name:7s} {seed}    | not finished")
                continue
            stages = json.loads(p.read_text(encoding="utf-8"))["stages"]
            ev = stages[STAGE if name == "L2-dtL" else "turns12"]["eval"]
            r = l2.timing_row(json.loads(q.read_text(encoding="utf-8")))
            rounds = r["rounds"]
            later = float(np.mean(rounds[1:]))
            c1 = later >= rounds[0] - 10.0
            c2 = all(l2.conversation_marks(ev).values())
            c3 = r[60][0] >= r[0][0] - 5.0 and r[60][1] >= r[0][1] - 5.0
            marks = f"{'ok' if c1 else 'x'}  {'ok' if c2 else 'x'}  {'ok' if c3 else 'x'}"
            if name == "L2-dtL":
                verdict.append(c1 and c2 and c3)
            lines.append(f"{name:7s} {seed}    | {' '.join(f'{v:5.1f}' for v in rounds)} | {later:5.1f}      | "
                         f"{ev['M2']:5.1f}/{ev['M2_ctrl']:4.2f}  {ev['T1']:5.1f}/{ev['T1_ctrl']:4.2f}  {ev['S2_ratio']:5.1f}% "
                         f"{ev['loops']:5.2f} | {r[0][0]:4.1f} / {r[60][0]:4.1f}       | {marks}")
    lines.append("")
    lines.append(f"L2-dtL: {'PASS' if len(verdict) == 3 and all(verdict) else ('FAIL' if len(verdict) == 3 else 'not judged yet')}"
                 " (prediction 30%)")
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
    runs = long_runs(vocab)
    ck(rm.DATA_NAME == STAGE and rm.TURNS_SHAPE[STAGE] == (MAX_TURNS, MAX_HEARD), f"remember.py takes the {STAGE} data")
    runs.batch(1, 0, BATCH)
    group = [r for b in runs._seqs for r in b]               # all of the first group's runs (20 length buckets)
    lens = [int((np.asarray(r) >= 0).sum()) for r in group]
    q_id = int(vocab.encode("Q")[0])
    turns = [int(np.sum(np.asarray(r) == q_id)) for r in group]
    ck(max(turns) > 12 and max(lens) <= MAX_HEARD,
       f"{len(group):,} runs: up to {max(turns)} turns and {max(lens):,} heard characters, median {int(np.median(turns))} "
       f"turns (12-turn practice: at most 12 and 1,536)")
    path = ly.ckpt_path("L2", "turns12", 1, l2.TAG)
    ck(path.exists(), f"L2-dt's 12-turn network is there to start from ({path.name})")
    if path.exists() and dev == "cuda":
        net, _ = l2.load_dt(1, dev)
        net.train()
        NL, _ = rm.vocab_ids(vocab)
        rm.set_data(STAGE)
        rows = sorted(group, key=len)[-CHUNK:]                   # the longest chunk of the group
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(rows, None, NL, False))
        for _ in range(2):                                       # the second pass is timed (the first warms up)
            net.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            loss = net.seq_loss(x, y, m, 4, talk.CHAR_S / 4, ckpt=True)
            loss.backward()
            torch.cuda.synchronize()
            sec = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated() / 2**30
        ck(bool(torch.isfinite(loss)) and peak < 20.0,
           f"the longest chunk ({x.shape[1]:,} steps with silences) trains at S=4: loss {float(loss.detach()):.3f} bits, "
           f"{sec:.1f} s, {peak:.2f} GB")
    ck(ckpt(1).name == "layered_turns36_dt_L2_s1.pt" and OUT.name == "l2_dtl",
       "networks layered_turns36_dt_L2_s<seed>.pt; results in results/l2_dtl")
    print(f"selftest {'PASS' if not fails else 'FAIL'}", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "train":
        cmd_train(a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
