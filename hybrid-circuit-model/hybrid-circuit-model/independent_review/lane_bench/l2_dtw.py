#!/usr/bin/env python3
"""L2-dtW: L2-dtU given more practice with a 128-note notebook, against the same practice with its plain 256.

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dtw.txt.

  python -I -B -u l2_dtw.py check                         # the 128-note window: practice matches talking; one update
  python -I -B -u l2_dtw.py train --seed 1 --notes 128    # practice from L2-dtU's 12-turn network, then the tests
  python -I -B -u l2_dtw.py train --seed 1 --notes 256    # the control: the same practice with the plain notebook
  python -I -B -u l2_dtw.py digest

Crowd probe 4 found that a notebook of only the last 128 heard characters (about one turn), with no turn boundaries,
removes much of the fall in long conversations. But L2-dtU, never practised with so short a notebook, then names the
subject in only 44-47% of follow-ups (53-58% with its 256 notes). Here L2-dtU's finished 12-turn networks practise
once more on the 12-turn stage's runs (an eighth of turns typed unevenly, as L2-dtU practised): 350 updates of 128
runs (fresh draws), lr 0.005 with layered.py's cosine, S drawn from 2 and 4, chunks of 8 rows. With notes = 128 the
notebook keeps the last 128 heard characters in practice and in talking (remember.NOTES = 128, and every
remember.Stepper gets 128 slots); the control does the same practice with the plain 256. Then, for each:
layered.eval_stage with its own notebook, held-out bits (before and after), and crowd probe 4's T1 and 60-turn
conversation of 60 different questions with 128 notes (and, for the control, with 256).
Networks: layered_turns12_dtw<notes>_L2_s<seed>.pt; results: results/l2_dtw/.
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
import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
import layered as ly  # noqa: E402
import l2_dt as l2  # noqa: E402
import l2_dtu as l2u  # noqa: E402
import crowd_probe as cp  # noqa: E402
import crowd_probe3 as cp3  # noqa: E402
import crowd_probe4 as cp4  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "l2_dtw"
PASSES, LR0, CHUNK, BATCH, DRAW = 2.0, 0.005, 8, 128, 1000


def set_notes(n):
    """remember.NOTES (practice's window) = n, and every remember.Stepper made from now on gets n slots."""
    rm.NOTES = n

    def init(self, net, B, dev, temp=an.ANSWER_TEMP):
        self.net, self.temp = net, temp
        with torch.no_grad():
            self.P = net.physical()
            self.st = net.start(B, ring=rm.NOTES)

    rm.Stepper.__init__ = init


def ckpt(seed, notes):
    return ly.ckpt_path("L2", "turns12", seed, f"dtw{notes}_")


def practice_runs(vocab):
    rm.set_data("turns12")
    mt, mh = rm.TURNS_SHAPE["turns12"]
    return tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)


def cmd_train(seed, notes, dev):
    l2u.use_uneven()                                   # an eighth of turns typed unevenly; l2.TAG = "dtu_"
    net, vocab = l2.load_dt(seed, dev)                 # L2-dtU after its 12-turn stage
    set_notes(notes)
    NL, _ = rm.vocab_ids(vocab)
    runs = practice_runs(vocab)
    tr, held = rm.records(vocab)
    net.eval()
    hb0 = ly.held_bits_chunked(net, held, dev, NL, chunk=CHUNK)
    print(f"L2-dtW s{seed}, {notes} notes: from {ly.ckpt_path('L2', 'turns12', seed, 'dtu_').name}; held out before: "
          f"{hb0:.4f} bits/char", flush=True)
    net.train()
    planned = int(round(PASSES * (len(tr) // BATCH)))
    steps = (2, 4)
    pick = np.random.default_rng(seed + DRAW).integers(0, len(steps), planned + 1)
    opt = torch.optim.Adam(net.parameters(), lr=LR0)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    recent, log, history = [], [], [dict(update=0, held_out_bits=round(hb0, 4))]
    for u in range(planned):
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(seed + DRAW, u, BATCH), None, NL, False))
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
            print(f"  {time.strftime('%H:%M:%S')} upd {u + 1:4d}/{planned} train={b_m:.3f} bpc "
                  f"{sec / (u + 1):.2f} s/upd {sec / 60:5.1f} min", flush=True)
            recent = []
        if (u + 1) in (planned // 2, planned):
            net.eval()
            hb = ly.held_bits_chunked(net, held, dev, NL, chunk=CHUNK)
            net.train()
            history.append(dict(update=u + 1, held_out_bits=round(hb, 4)))
            print(f"    held out: {hb:.4f} bits/char", flush=True)
    secs = round(time.perf_counter() - t0, 1)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0
    rm.WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), arm="L2", seed=seed, stage="turns12", notes=notes, W=net.W, gpn=net.gpn,
                    history=history, seconds=secs, peak_GB=peak), ckpt(seed, notes))
    net.eval()
    ev = ly.eval_stage(net, vocab, dev, seed)
    print(f"  [EVAL, {notes} notes] M1={ev['M1']}% M2={ev['M2']}% (ctrl {ev['M2_ctrl']}%) C1={ev['C1']}% "
          f"new_subj={ev['new_subj']}% T1={ev['T1']}% (ctrl {ev['T1_ctrl']}%) "
          f"S2={ev['S2_in']}/{ev['S2_fresh']} ({ev['S2_ratio']}%) loops={ev['loops']}% "
          f"S1={ev['S1_words']}/{ev['S1_fin']}", flush=True)
    res = dict(arm=f"L2-dtW{notes}", seed=seed, notes=notes, start=ly.ckpt_path("L2", "turns12", seed, "dtu_").name,
               updates=planned, seconds=secs, sec_per_update=round(secs / planned, 3), peak_GB=peak,
               history=history, log=log, eval=ev)
    unique, _ = cp.plans(cp.new_pairings(), seed)
    for ring in (128, 256):
        res[f"T1_w{ring}"] = cp4.followups(net, vocab, dev, seed, ring)
        print(f"  T1 with {ring} notes: named {res[f'T1_w{ring}']['named_pct']}% "
              f"(control {res[f'T1_w{ring}']['control_pct']}%)", flush=True)
    for ring in ((128,) if notes == 128 else (128, 256)):
        s = cp4.session(net, vocab, dev, seed, unique, ring)
        res[f"session_w{ring}"] = s
        print(f"  60 turns with {ring} notes: rounds {s['rounds']} loops {s['loops_pct']}%", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"dtw{notes}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def digest():
    m25 = lambda r: float(np.mean(r[1:]))  # noqa: E731   the mean of rounds 2-5
    marks = lambda ev: all(l2.conversation_marks(ev).values())  # noqa: E731
    lines = ["L2-dtW: L2-dtU PRACTISED WITH A 128-NOTE NOTEBOOK, AGAINST THE SAME PRACTICE WITH 256 (l2_dtw.py; "
             "pass_marks_l2dtw.txt)", "",
             "T1: naming the subject in a follow-up / its control (%). 60 turns: naming in round 1 / mean of rounds 2-5 (%), "
             "loops (%). Marks: remember.py's conversation marks with the network's own notebook. Held out: bits/char "
             "before / after the practice, with its own notebook.",
             "net          seed | T1 128 notes  T1 256 notes | 60 turns, 128 notes  | 60 turns, 256 notes  | M2/ctrl     "
             "T1 own/ctrl S2 ratio loops marks | held out"]
    ref = {}
    for seed in (1, 2, 3):
        p4 = cp4.OUT / f"L2dtU_s{seed}.json"
        p3 = cp3.OUT / f"L2dtU_s{seed}.json"
        if p4.exists() and p3.exists():
            r4, r3 = json.loads(p4.read_text(encoding="utf-8")), json.loads(p3.read_text(encoding="utf-8"))
            ref[seed] = dict(t1=r4["T1_w128"]["named_pct"], s128=m25(r4["session_w128"]["rounds"]),
                             keep=m25(r3["session_keep_last_turn"]["rounds"]))
            lines.append(f"L2-dtU (cp4) {seed}    | {r4['T1_w128']['named_pct']:5.1f}/{r4['T1_w128']['control_pct']:4.1f}    "
                         f"{r4['T1_w256']['named_pct']:5.1f}/{r4['T1_w256']['control_pct']:4.1f}   | "
                         f"{r4['session_w128']['rounds'][0]:5.1f}/{m25(r4['session_w128']['rounds']):5.1f} "
                         f"({r4['session_w128']['loops_pct']:4.1f}) | (crowd probes 1-2)  | no further practice")
    res, verdict = {}, {}
    for notes in (128, 256):
        for seed in (1, 2, 3):
            p = OUT / f"dtw{notes}_s{seed}.json"
            if not p.exists():
                lines.append(f"L2-dtW{notes:<4d}  {seed}    | not finished")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            res[(notes, seed)] = r
            ev = r["eval"]
            s128 = r["session_w128"]
            s256 = r.get("session_w256")
            hb = r["history"]
            lines.append(
                f"L2-dtW{notes:<4d}  {seed}    | {r['T1_w128']['named_pct']:5.1f}/{r['T1_w128']['control_pct']:4.1f}    "
                f"{r['T1_w256']['named_pct']:5.1f}/{r['T1_w256']['control_pct']:4.1f}   | "
                f"{s128['rounds'][0]:5.1f}/{m25(s128['rounds']):5.1f} ({s128['loops_pct']:4.1f}) | "
                + (f"{s256['rounds'][0]:5.1f}/{m25(s256['rounds']):5.1f} ({s256['loops_pct']:4.1f}) | " if s256 else
                   "(not run)            | ")
                + f"{ev['M2']:5.1f}/{ev['M2_ctrl']:4.2f}  {ev['T1']:5.1f}/{ev['T1_ctrl']:4.2f}  {ev['S2_ratio']:5.1f}% "
                f"{ev['loops']:5.2f} {'ok' if marks(ev) else 'x '}   | {hb[0]['held_out_bits']:.3f} / {hb[-1]['held_out_bits']:.3f}")
    for seed in (1, 2, 3):
        a, c = res.get((128, seed)), res.get((256, seed))
        if a is None or c is None or seed not in ref:
            continue
        t = a["T1_w128"]
        p1 = t["named_pct"] >= 50.0 and t["named_pct"] >= 3 * t["control_pct"]
        p2 = m25(a["session_w128"]["rounds"]) >= ref[seed]["keep"] - 3.0
        p3 = marks(a["eval"]) and a["history"][-1]["held_out_bits"] <= c["history"][-1]["held_out_bits"] + 0.03
        p4 = t["named_pct"] >= c["T1_w128"]["named_pct"] + 5.0
        verdict[seed] = (p1, p2, p3, p4)
    lines.append("")
    lines.append("P1: with 128 notes, T1 passes (>= 50% and >= 3x control).  P2: with 128 notes, 60-turn rounds 2-5 at least "
                 "keep-last-turn's (crowd probe 3) minus 3 points.  P3: the conversation marks pass with 128 notes, and "
                 "held-out bits within 0.03 of the control's.  P4: T1 with 128 notes at least 5 points above the control's.")
    for seed, v in sorted(verdict.items()):
        lines.append(f"seed {seed}: " + "  ".join(f"P{i + 1} {'yes' if x else 'no'}" for i, x in enumerate(v)))
    if len(verdict) == 3:
        ok = all(all(v) for v in verdict.values())
        lines.append(f"L2-dtW: {'PASS' if ok else 'FAIL'} (practice makes a 128-note notebook work: P1-P4 on all three "
                     "seeds; prediction 30%)")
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

    l2u.use_uneven()
    set_notes(128)
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    runs = practice_runs(vocab)
    ck(rm.NOTES == 128 and tn.Turns.__name__ == "UnevenTurns" and l2.TAG == "dtu_",
       "practice with 128 notes, on Y2's uneven runs (an eighth of turns), from L2-dtU (tag dtu_)")
    # 1. practice and talking keep the same 128 notes: one character at a time = practice's all-at-once logits
    net = l2.LayeredDtNet(vocab.size, 5, dev, width=100)
    with torch.no_grad():
        net.dt_gain.fill_(1.0)
    for u in range(200):                                          # a batch of 8 with a run past 160 heard characters
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(1, u, 8), None, NL, False))
        if int((x >= 0).sum(1).max()) > 160:
            break
    order = torch.argsort((x >= 0).sum(1), descending=True)[:3]  # its 3 longest runs
    x, y, m = x[order], y[order], m[order]
    xc, ksil, yc, mc = l2.compress(x, y, m)
    longest = int((x >= 0).sum(1).max())
    for S, dtype, tol in ((4, torch.float64, 1e-9), (2, torch.float64, 1e-9)):
        dt = talk.CHAR_S / S
        with torch.no_grad():
            lg = net.seq_forward_dt(xc, ksil, S, dt, dtype=dtype)
            P = net.physical(dtype)
            st = net.start(x.shape[0], ring=rm.NOTES, dtype=dtype)
            pos = [0] * x.shape[0]
            worst = 0.0
            for t in range(x.shape[1]):
                st = net.char(st, x[:, t], S, dt, P)
                lt = net.logits(st)
                for r in torch.nonzero(x[:, t] >= 0)[:, 0].tolist():
                    worst = max(worst, float((lt[r] - lg[r, pos[r]]).abs().max()))
                    pos[r] += 1
        ck(worst < tol and longest > 128 + 20 and st["valid"].shape[1] == 128,
           f"S={S} {str(dtype)[6:]}: stepping a 128-slot notebook matches practice's all-at-once logits on 3 twelve-turn "
           f"runs ({sum(pos)} heard characters, longest {longest} > 148; largest gap {worst:.1e})")
    # 2. the same check with the full 256 notes still holds (the window really is set by remember.NOTES)
    with torch.no_grad():
        lg128 = net.seq_forward_dt(xc, ksil, 4, talk.CHAR_S / 4, dtype=torch.float64)
        rm.NOTES = 256
        lg256 = net.seq_forward_dt(xc, ksil, 4, talk.CHAR_S / 4, dtype=torch.float64)
        rm.NOTES = 128
    ck(float((lg128 - lg256).abs().max()) > 1e-6,
       f"practice's logits change with remember.NOTES (largest change 128 -> 256 notes: "
       f"{float((lg128 - lg256).abs().max()):.1e})")
    # 3. every remember.Stepper now has 128 slots
    st = rm.Stepper(net, 2, dev)
    ck(st.st["valid"].shape[1] == 128, f"remember.Stepper has {st.st['valid'].shape[1]} slots")
    # 4. one update of L2-dtU on the longest chunk of a practice batch, with 128 notes
    path = ly.ckpt_path("L2", "turns12", 1, "dtu_")
    ck(path.exists(), f"L2-dtU's 12-turn network is there to start from ({path.name})")
    if path.exists() and dev == "cuda":
        net, _ = l2.load_dt(1, dev)
        set_notes(128)
        net.train()
        rows = runs.batch(1 + DRAW, 0, BATCH)
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(rows, None, NL, False))
        order = torch.argsort((m > 0).sum(1), descending=True)[:CHUNK]
        x, y, m = x[order], y[order], m[order]
        Tc = int(m.sum(0).nonzero().max()) + 1
        for _ in range(2):                                        # the second pass is timed (the first warms up)
            net.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            loss = net.seq_loss(x[:, :Tc], y[:, :Tc], m[:, :Tc], 4, talk.CHAR_S / 4, ckpt=True)
            loss.backward()
            torch.cuda.synchronize()
            sec = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated() / 2**30
        ck(bool(torch.isfinite(loss)) and peak < 20.0,
           f"the longest chunk of a practice batch ({Tc:,} steps, {CHUNK} rows) trains at S=4: loss "
           f"{float(loss.detach()):.3f} bits, {sec:.1f} s, {peak:.2f} GB")
    ck(ckpt(1, 128).name == "layered_turns12_dtw128_L2_s1.pt" and OUT.name == "l2_dtw",
       "networks layered_turns12_dtw<notes>_L2_s<seed>.pt; results in results/l2_dtw")
    print(f"selftest {'PASS' if not fails else 'FAIL'}", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--notes", type=int, default=128, choices=(128, 256))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "train":
        cmd_train(a.seed, a.notes, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
