#!/usr/bin/env python3
"""Y6, a day in the stream (toy bench).

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_stream_y6.txt.

  python -I -B -u stream_day.py check                          # the selftest; nothing trains unless it passes
  python -I -B -u stream_day.py all --arm C|CS|G|GS --seed 1   # train, then the fresh test and the day

A pet lives in one stream that never restarts. This bench asks whether networks trained on windows that start from
rest still work in such a stream (at the end of a day, after long silences, soon after another exchange), and whether
training on one continuous stream (state carried from window to window) fixes what breaks.

Results go to results/stream/<arm>_s<seed>.json. Checkpoints go to STREAM_CKPT (default ~/Documents/data/stream),
outside the repository.
"""
import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lane_bench as lb  # noqa: E402

OUT_DIR = HERE / "results" / "stream"
CKPT_DIR = Path(os.environ.get("STREAM_CKPT") or (Path.home() / "Documents" / "data" / "stream"))

K = 8                          # symbols
QUIET = K                      # choice 8 = quiet
N_IN, N_OUT = 12, 11           # in: 8 symbols, your turn, point, x, y | out: 8 symbols + quiet, 2 dials
TURN, POINT, LX, LY = 8, 9, 10, 11
WORD_LENS = (2, 3, 4)
P_TALK = 0.6
CUE, RESP = 3, 6               # point: the target shows for 3 beats, then 6 beats of answer
E = CUE + RESP                 # 9 beats: the longest exchange
TAIL = 10                      # quiet beats trained after each exchange
LEAD = 50                      # fresh windows start with 0-50 beats (0-1 s) of silence; the stream trains its last 50
HIT = 0.08
N_SUB = 2                      # circuit steps a beat (10 ms each)
BEATS_S = int(round(1.0 / lb.BEAT_S))   # 50 beats a second
MIN = 60 * BEATS_S             # 3,000 beats
DAY = 2 * 60 * MIN             # 360,000 beats: 2 hours
SHORT, LONG = 5 * BEATS_S, 5 * MIN       # under 5 s is short; 5 min and over is long
HID = 256
ARMS = ("C", "CS", "G", "GS")
RESET_P = 0.01


# ------------------------------------------------------------------------------------ silences
def day_silences(rng, n):
    """The test day's silences in beats: 40% 0.2-5 s, 35% 5 s-2 min, 25% 5-30 min (log-uniform)."""
    u = rng.random(n)
    short = rng.integers(10, SHORT, n)
    med = np.exp(rng.uniform(math.log(SHORT), math.log(2 * MIN), n)).astype(np.int64)
    lng = np.exp(rng.uniform(math.log(LONG), math.log(30 * MIN), n)).astype(np.int64)
    return np.where(u < 0.40, short, np.where(u < 0.75, med, lng))


def train_silence(rng):
    """A stream arm's silence before an exchange: 50% 0.2-5 s, 30% 5-60 s (log-uniform), 20% 60 s."""
    u = rng.random()
    if u < 0.5:
        return int(rng.integers(10, SHORT))
    if u < 0.8:
        return int(math.exp(rng.uniform(math.log(SHORT), math.log(MIN))))
    return MIN


# ------------------------------------------------------------------------------------ exchanges in windows
def exchanges(B, gen, dev):
    talk = torch.rand(B, generator=gen, device=dev) < P_TALK
    k = torch.randint(WORD_LENS[0], WORD_LENS[-1] + 1, (B,), generator=gen, device=dev)
    word = torch.randint(0, K, (B, 4), generator=gen, device=dev)
    xy = 0.15 + 0.7 * torch.rand(B, 2, generator=gen, device=dev)
    return talk, k, word, xy


def layout(talk, k, word, xy, T, off):
    """A window of T beats with each row's exchange starting at beat off (B,), silence everywhere else."""
    B, dev = talk.shape[0], talk.device
    e = torch.arange(T, device=dev)[None, :] - off[:, None]       # the beat within the exchange
    kk, tk = k[:, None], talk[:, None]
    owner = tk & (e >= 0) & (e < kk)
    reply = tk & (e >= kk) & (e < 2 * kk)
    cue = ~tk & (e >= 0) & (e < CUE)
    resp = ~tk & (e >= CUE) & (e < E)
    last = ~tk & (e == E - 1)
    sym_in = torch.gather(word, 1, e.clamp(0, 3))
    sym_out = torch.gather(word, 1, (e - kk).clamp(0, 3))
    x = torch.zeros(B, T, N_IN, device=dev)
    x[..., :K] = F.one_hot(sym_in, K).float() * owner[..., None]
    x[..., TURN] = (reply | resp).float()
    x[..., POINT] = cue.float()
    x[..., LX] = cue.float() * xy[:, None, 0]
    x[..., LY] = cue.float() * xy[:, None, 1]
    cls = torch.where(reply, sym_out, torch.full_like(sym_out, QUIET))
    return dict(x=x, cls=cls, reply=reply, resp=resp, last=last, owner=owner, xy=xy, talk=talk, k=k, word=word)


def nsub(net):
    return N_SUB if net.kind == "circuit" else 1


def run(net, st, x):
    """x: (B, T, N_IN). Returns the last state and the raw outputs at the end of every beat."""
    outs = []
    for t in range(x.shape[1]):
        st = net.beat(st, x[:, t], nsub(net))
        outs.append(net.out(st))
    return st, torch.stack(outs, 1)


@torch.no_grad()
def hush(net, st, n):
    """n beats of silence, simulated beat by beat without gradients."""
    x0 = torch.zeros(st.shape[0], N_IN, device=st.device)
    for _ in range(n):
        st = net.beat(st, x0, nsub(net))
    return st


def loss_of(net, raw, w):
    logits = net.to_logits(raw[..., :K + 1])
    dials = net.to_dials(raw[..., K + 1:])
    ce = F.cross_entropy(logits.reshape(-1, K + 1), w["cls"].reshape(-1), reduction="none").view(w["cls"].shape)
    r, m = w["reply"], w["resp"]
    zero = raw.sum() * 0.0
    l_reply = ce[r].mean() if bool(r.any()) else zero
    l_quiet = ce[~r].mean()
    l_dial = ((((dials - w["xy"][:, None, :]) / 0.1) ** 2).sum(-1)[m]).mean() if bool(m.any()) else zero
    return l_reply + 0.5 * l_quiet + l_dial, (float(l_reply), float(l_quiet), float(l_dial))


def score_windows(net, raw, w):
    pred = net.to_logits(raw[..., :K + 1]).argmax(-1)
    dials = net.to_dials(raw[..., K + 1:])
    talk = w["talk"]
    word_ok = (((pred == w["cls"]) | ~w["reply"]).all(1))
    err = (dials - w["xy"][:, None, :]).abs().amax(-1)
    err_last = (err * w["last"]).sum(1)
    typed = (pred != QUIET) & ~w["reply"]
    n_talk, n_point = int(talk.sum()), int((~talk).sum())
    return dict(words_right_pct=round(100.0 * float((word_ok & talk).sum()) / max(1, n_talk), 2),
                hits_pct=round(100.0 * float(((err_last <= HIT) & ~talk).sum()) / max(1, n_point), 2),
                point_err_median=round(float(err_last[~talk].median()) if n_point else float("nan"), 4),
                typed_beats_per_window=round(float(typed.sum()) / talk.shape[0], 4),
                n_talk=n_talk, n_point=n_point)


@torch.no_grad()
def fresh_test(net, n=1024, seed=4242, start=None):
    """F: every exchange in its own window from rest (or from `start`), after 0-1 s of silence."""
    dev = device_of(net)
    gen = torch.Generator(device=dev).manual_seed(seed)
    talk, k, word, xy = exchanges(n, gen, dev)
    off = torch.randint(0, LEAD + 1, (n,), generator=gen, device=dev)
    w = layout(talk, k, word, xy, LEAD + E + TAIL, off)
    net.prepare()
    st = net.start(n) if start is None else start.expand(n, -1)
    _, raw = run(net, st, w["x"])
    return score_windows(net, raw, w)


def device_of(net):
    return next(net.parameters()).device


# ------------------------------------------------------------------------------------ the day
def day_schedule(rows, beats, seed):
    """Every exchange of the day: row, start beat, talk?, word length, word, target, the silence before it."""
    rng = np.random.default_rng(seed)
    cols = collections.defaultdict(list)
    for r in range(rows):
        t = 0
        while True:
            s = int(day_silences(rng, 1)[0])
            talk = bool(rng.random() < P_TALK)
            k = int(rng.integers(WORD_LENS[0], WORD_LENS[-1] + 1))
            length = 2 * k if talk else E
            start = t + s
            if start + E > beats:
                break
            cols["row"].append(r)
            cols["start"].append(start)
            cols["talk"].append(talk)
            cols["k"].append(k)
            cols["len"].append(length)
            cols["word"].append(rng.integers(0, K, 4))
            cols["xy"].append(0.15 + 0.7 * rng.random(2))
            cols["prev"].append(s)
            t = start + length
    out = {key: np.asarray(v) for key, v in cols.items()}
    out["word"] = out["word"].reshape(-1, 4).astype(np.int64)
    out["xy"] = out["xy"].reshape(-1, 2).astype(np.float32)
    return out


def day_chunk(sch, rows, c0, L):
    """Dense lanes and answers for beats c0 .. c0+L-1 of every row."""
    X = np.zeros((rows, L, N_IN), np.float32)
    CLS = np.full((rows, L), QUIET, np.int64)
    RM = np.zeros((rows, L), bool)          # reply beats
    ANY = np.zeros((rows, L), bool)         # beats inside an exchange
    OWN = np.zeros((rows, L), bool)         # the owner typing
    idx = np.nonzero((sch["start"] < c0 + L) & (sch["start"] + E > c0))[0]
    row, st, talk, k, ln, word, xy = (sch[c][idx] for c in ("row", "start", "talk", "k", "len", "word", "xy"))
    for e in range(E):
        a = st + e - c0
        inside = (a >= 0) & (a < L) & (e < ln)
        ANY[row[inside], a[inside]] = True
        s = inside & talk & (e < k)                                     # the owner types
        X[row[s], a[s], word[s, min(e, 3)]] = 1.0
        OWN[row[s], a[s]] = True
        s = inside & talk & (e >= k) & (e < 2 * k)                      # the network's reply
        X[row[s], a[s], TURN] = 1.0
        CLS[row[s], a[s]] = word[s, np.clip(e - k[s], 0, 3)]
        RM[row[s], a[s]] = True
        s = inside & ~talk & (e < CUE)                                  # the target shows
        X[row[s], a[s], POINT] = 1.0
        X[row[s], a[s], LX] = xy[s, 0]
        X[row[s], a[s], LY] = xy[s, 1]
        s = inside & ~talk & (e >= CUE)                                 # the network points
        X[row[s], a[s], TURN] = 1.0
    return X, CLS, RM, ANY, OWN, idx


@torch.no_grad()
def day_test(net, rows=256, beats=DAY, seed=777, player=None, say=print):
    """One day per row from rest, never reset, every beat simulated. `player` replaces the network in the selftest."""
    sch = day_schedule(rows, beats, seed)
    n = len(sch["start"])
    ok = np.zeros(n, np.int64)
    err = np.full(n, np.nan, np.float32)
    typed_all = typed_sil = typed_own = 0
    sil_min = sil_min_typed = 0
    dev = device_of(net) if net is not None else torch.device("cpu")
    if player is None:
        net.prepare()
        net.refresh_rest()
        st = net.start(rows).clone()
    t0 = time.perf_counter()
    for c0 in range(0, beats, MIN):
        L = min(MIN, beats - c0)
        X, CLS, RM, ANY, OWN, idx = day_chunk(sch, rows, c0, L)
        if player is None:
            Xg = torch.from_numpy(X).to(dev)
            out = torch.empty(rows, L, N_OUT, device=dev)
            for t in range(L):
                st = net.beat(st, Xg[:, t], nsub(net))
                out[:, t] = net.out(st)
            pred = net.to_logits(out[..., :K + 1]).argmax(-1).cpu().numpy()
            dials = net.to_dials(out[..., K + 1:]).cpu().numpy()
        else:
            pred, dials = player(X, CLS, sch, idx, c0, L)
        typed = (pred != QUIET) & ~RM
        typed_all += int(typed.sum())
        typed_sil += int((typed & ~ANY).sum())
        typed_own += int((typed & OWN).sum())
        if L == MIN:
            quiet_min = ~ANY.any(1)
            sil_min += int(quiet_min.sum())
            sil_min_typed += int((quiet_min & typed.any(1)).sum())
        row, st_b, talk, k, xy = (sch[c][idx] for c in ("row", "start", "talk", "k", "xy"))
        for e in range(E):
            a = st_b + e - c0
            inside = (a >= 0) & (a < L)
            s = inside & talk & (e >= k) & (e < 2 * k)
            ok[idx[s]] += (pred[row[s], a[s]] == CLS[row[s], a[s]]).astype(np.int64)
            if e == E - 1:
                s = inside & ~talk
                err[idx[s]] = np.abs(dials[row[s], a[s]] - xy[s]).max(-1)
        if player is None and c0 % (20 * MIN) == 0:
            say(f"    day {c0 // MIN:3d} min of {beats // MIN}  {time.perf_counter() - t0:.0f}s")
    talk = sch["talk"]
    right = (ok == sch["k"]) & talk
    hit = (err <= HIT) & ~talk

    def grade(sel):
        tk, pt = sel & talk, sel & ~talk
        return dict(words_right_pct=round(100.0 * right[tk].sum() / max(1, tk.sum()), 2),
                    hits_pct=round(100.0 * hit[pt].sum() / max(1, pt.sum()), 2),
                    point_err_median=round(float(np.nanmedian(err[pt])) if pt.any() else float("nan"), 4),
                    n_talk=int(tk.sum()), n_point=int(pt.sum()))

    st0, prev = sch["start"], sch["prev"]
    every = np.ones(n, bool)
    res = dict(rows=rows, hours=beats / (60 * MIN), exchanges=n,
               all=grade(every),
               first_30_min=grade(st0 < 30 * MIN), last_30_min=grade(st0 >= beats - 30 * MIN),
               after_short=grade(prev < SHORT), after_medium=grade((prev >= SHORT) & (prev < LONG)),
               after_long=grade(prev >= LONG),
               by_quarter_hour=[grade((st0 >= q * 15 * MIN) & (st0 < (q + 1) * 15 * MIN))
                                for q in range(int(math.ceil(beats / (15 * MIN))))],
               typing=dict(silent_minutes=sil_min, silent_minutes_with_typing=sil_min_typed,
                           silent_minutes_typed_pct=round(100.0 * sil_min_typed / max(1, sil_min), 3),
                           typed_beats_out_of_turn=typed_all, typed_beats_in_silence=typed_sil,
                           typed_beats_while_owner_types=typed_own,
                           typed_beats_per_hour_per_stream=round(typed_all / (rows * beats / (60 * MIN)), 3)),
               seconds=round(time.perf_counter() - t0, 1))
    return res


@torch.no_grad()
def drift_from_rest(net, minutes=30, rows=8):
    """How far 30 minutes of silence moves the state from rest, and F when every window starts there."""
    net.prepare()
    net.refresh_rest()
    s0 = net.start(rows).clone()
    s1 = hush(net, s0, minutes * MIN)
    d = (s1 - s0).abs()
    return dict(mean_abs=round(float(d.mean()), 5), max_abs=round(float(d.max()), 5),
                fresh_from_there=fresh_test(net, start=s1[:1]))


# ------------------------------------------------------------------------------------ training
def make_net(arm, seed, dev):
    torch.manual_seed(seed)
    if arm.startswith("C"):
        return lb.CircuitNet(N_IN, HID, N_OUT, seed, dev, lit=1.0)
    return lb.GRUNet(N_IN, HID, N_OUT, seed, dev)


def train(net, arm, updates, B, seed, say, eval_every=250, trace=None):
    dev = device_of(net)
    gen = torch.Generator(device=dev).manual_seed(1000 + seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam([dict(g, base_lr=g["lr"]) for g in net.groups()])
    stream = arm.endswith("S")
    net.refresh_rest()
    st = net.start(B).clone()
    curve, recent, t0 = [], collections.deque(maxlen=50), time.perf_counter()
    for u in range(updates):
        frac = u / max(1, updates)
        decay = 1.0 if frac < 0.8 else 0.5 * (1.0 + math.cos(math.pi * (frac - 0.8) / 0.2))
        for grp in opt.param_groups:
            grp["lr"] = grp["base_lr"] * (0.1 + 0.9 * decay)
        if u % 10 == 0:
            net.refresh_rest()
        opt.zero_grad(set_to_none=True)
        net.prepare()
        talk, k, word, xy = exchanges(B, gen, dev)
        if stream:
            s = train_silence(rng)
            g = min(s, LEAD)
            if trace is not None:
                trace.append(("start", st.clone()))
            reset = torch.rand(B, generator=gen, device=dev) < RESET_P
            st = torch.where(reset[:, None], net.start(B), st)
            st = hush(net, st, s - g)
            w = layout(talk, k, word, xy, g + E + TAIL, torch.full((B,), g, device=dev))
            st_end, raw = run(net, st, w["x"])
            st = st_end.detach()
            if trace is not None:
                trace.append(("end", st.clone()))
        else:
            off = torch.randint(0, LEAD + 1, (B,), generator=gen, device=dev)
            w = layout(talk, k, word, xy, LEAD + E + TAIL, off)
            _, raw = run(net, net.start(B), w["x"])
        loss, parts = loss_of(net, raw, w)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss not finite at update {u}: {parts}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append([float(loss)] + list(parts))
        if (u + 1) % eval_every == 0 or u + 1 == updates:
            net.refresh_rest()
            m = fresh_test(net, n=256)
            a = np.mean(recent, 0)
            curve.append(dict(update=u + 1, loss=round(float(a[0]), 4), reply=round(float(a[1]), 4),
                              quiet=round(float(a[2]), 4), dial=round(float(a[3]), 4),
                              words_right_pct=m["words_right_pct"], hits_pct=m["hits_pct"]))
            say(f"  {time.strftime('%H:%M:%S')} {arm} upd {u + 1:5d}/{updates} loss {a[0]:.4f} (reply {a[1]:.3f} "
                f"quiet {a[2]:.4f} dial {a[3]:.3f})  F words {m['words_right_pct']:.1f}% hits {m['hits_pct']:.1f}%"
                f"  {(time.perf_counter() - t0) / (u + 1):.3f} s/upd")
    return curve, time.perf_counter() - t0


def marks(F_, day):
    def both(a, b, slack):
        return (a["words_right_pct"] >= b["words_right_pct"] - slack) and (a["hits_pct"] >= b["hits_pct"] - slack)
    m = dict(Y6a=bool(F_["words_right_pct"] >= 90.0 and F_["hits_pct"] >= 90.0),
             Y6b=bool(both(day["last_30_min"], day["first_30_min"], 3.0)),
             Y6c=bool(both(day["after_long"], F_, 5.0)),
             Y6d=bool(both(day["after_short"], F_, 5.0)),
             Y6e=bool(day["typing"]["silent_minutes_typed_pct"] <= 1.0))
    m["Y6"] = all(m.values())
    return m


def cmd_all(a, say):
    dev = torch.device(a.device)
    net = make_net(a.arm, a.seed, dev)
    size = net.size()
    say(f"{time.strftime('%H:%M:%S')} Y6 stream {a.arm} s{a.seed}: {net.kind}, {size:,} numbers, {a.updates} updates "
        f"of {a.batch} rows on {dev}")
    curve, secs = train(net, a.arm, a.updates, a.batch, a.seed, say)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), arm=a.arm, seed=a.seed), CKPT_DIR / f"stream_{a.arm}_s{a.seed}.pt")
    net.refresh_rest()
    F_ = fresh_test(net)
    say(f"  fresh test F: {F_}")
    drift = drift_from_rest(net)
    say(f"  30 min of silence from rest: {drift}")
    day = day_test(net, rows=a.rows, seed=777, say=say)
    m = marks(F_, day)
    res = dict(arm=a.arm, seed=a.seed, network=net.kind, size=size, updates=a.updates, batch=a.batch, n_sub=N_SUB,
               train_seconds=round(secs, 1), seconds_per_update=round(secs / a.updates, 4), curve=curve,
               fresh=F_, drift_30min=drift, day=day, marks=m)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{a.arm}_s{a.seed}{a.tag}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"  day: all {day['all']}")
    say(f"       first 30 min {day['first_30_min']}  last 30 min {day['last_30_min']}")
    say(f"       after short {day['after_short']}  after long {day['after_long']}")
    say(f"       typing {day['typing']}")
    say(f"  marks {m}")
    say(f"  wrote {path.name}")


# ------------------------------------------------------------------------------------ selftest
def cmd_check(a, say):
    dev = torch.device(a.device)
    fails = []

    def check(ok, msg):
        say(f"selftest {'ok  ' if ok else 'FAIL'} {msg}")
        if not ok:
            fails.append(msg)

    # 1. a window carries the right lanes and answers
    talk = torch.tensor([True, False], device=dev)
    k = torch.tensor([3, 2], device=dev)
    word = torch.tensor([[5, 1, 7, 0], [0, 0, 0, 0]], device=dev)
    xy = torch.tensor([[0.5, 0.5], [0.3, 0.8]], device=dev)
    w = layout(talk, k, word, xy, 20, torch.tensor([2, 4], device=dev))
    x = w["x"].cpu()
    ok = (x[0, 2, 5] == 1 and x[0, 3, 1] == 1 and x[0, 4, 7] == 1 and x[0, 5, TURN] == 1 and x[0, 7, TURN] == 1
          and x[0, 8, TURN] == 0 and x[0, :2].abs().sum() == 0 and w["cls"][0, 5] == 5 and w["cls"][0, 6] == 1
          and w["cls"][0, 7] == 7 and w["cls"][0, 8] == QUIET and int(w["reply"][0].sum()) == 3)
    ok = ok and (x[1, 4, POINT] == 1 and abs(float(x[1, 6, LX]) - 0.3) < 1e-6 and abs(float(x[1, 6, LY]) - 0.8) < 1e-6
                 and x[1, 7, POINT] == 0 and x[1, 7, TURN] == 1 and x[1, 12, TURN] == 1 and x[1, 13, TURN] == 0
                 and bool(w["last"][1, 12]) and int(w["last"][1].sum()) == 1 and int(w["resp"][1].sum()) == RESP
                 and int((w["cls"][1] != QUIET).sum()) == 0)
    check(bool(ok), "a window: owner's word, your-turn beats, answers, target, pointing beats")

    # 2. the day's schedule and lanes
    rows, beats = 64, DAY
    sch = day_schedule(rows, beats, 11)
    prev = sch["prev"]
    fr = [float((prev < SHORT).mean()), float(((prev >= SHORT) & (prev < 2 * MIN + 1)).mean()),
          float((prev >= LONG).mean())]
    per_row = len(prev) / rows
    gaps_ok = True
    for r in range(3):
        sel = sch["row"] == r
        s, ln = sch["start"][sel], sch["len"][sel]
        gaps_ok &= bool(np.all(s[1:] - (s[:-1] + ln[:-1]) == prev[sel][1:])) and bool(s[-1] + E <= beats)
    check(abs(fr[0] - 0.40) < 0.04 and abs(fr[1] - 0.35) < 0.04 and abs(fr[2] - 0.25) < 0.04 and gaps_ok
          and 15 < per_row < 40,
          f"the day's silences: short {fr[0]:.3f} (0.40), medium {fr[1]:.3f} (0.35), long {fr[2]:.3f} (0.25); "
          f"{per_row:.1f} exchanges a stream; gaps match")
    X, CLS, RM, ANY, OWN, idx = day_chunk(sch, rows, 0, MIN)
    i = idx[np.argmax(sch["talk"][idx] & (sch["start"][idx] + E < MIN))]
    r0, s0, k0, w0 = sch["row"][i], sch["start"][i], sch["k"][i], sch["word"][i]
    ok = all(X[r0, s0 + j, w0[j]] == 1 for j in range(k0)) and all(
        X[r0, s0 + k0 + j, TURN] == 1 and CLS[r0, s0 + k0 + j] == w0[j] for j in range(k0))
    want = sum(sum(1 for e in range(sch["k"][j], 2 * sch["k"][j]) if sch["start"][j] + e < MIN)
               for j in idx if sch["talk"][j])
    check(bool(ok) and int(RM.sum()) == int(want),
          f"the day's lanes: a talk exchange in minute 0 is laid out right; {int(RM.sum())} reply beats in minute 0")

    # 3. scoring with stand-in players on a short day
    short_beats = 20 * MIN

    def oracle(Xc, CLSc, sch_, idx_, c0, L):
        d = np.full((Xc.shape[0], L, 2), 0.5, np.float32)
        row, st_b, talk_, xy_ = (sch_[c][idx_] for c in ("row", "start", "talk", "xy"))
        for e in range(CUE, E):
            a_ = st_b + e - c0
            s = (a_ >= 0) & (a_ < L) & ~talk_
            d[row[s], a_[s]] = xy_[s]
        return CLSc.copy(), d

    def mute(Xc, CLSc, sch_, idx_, c0, L):
        return np.full_like(CLSc, QUIET), np.full((Xc.shape[0], L, 2), 0.5, np.float32)

    def chatter(Xc, CLSc, sch_, idx_, c0, L):
        return np.zeros_like(CLSc), np.full((Xc.shape[0], L, 2), 0.5, np.float32)

    r_or = day_test(None, rows=32, beats=short_beats, seed=5, player=oracle)
    r_mu = day_test(None, rows=32, beats=short_beats, seed=5, player=mute)
    r_ch = day_test(None, rows=32, beats=short_beats, seed=5, player=chatter)
    check(r_or["all"]["words_right_pct"] == 100.0 and r_or["all"]["hits_pct"] == 100.0
          and r_or["typing"]["typed_beats_out_of_turn"] == 0 and r_or["typing"]["silent_minutes"] > 0,
          f"a perfect player: words {r_or['all']['words_right_pct']}%, hits {r_or['all']['hits_pct']}%, "
          f"no typing ({r_or['typing']['silent_minutes']} silent minutes)")
    check(r_mu["all"]["words_right_pct"] == 0.0 and r_mu["typing"]["typed_beats_out_of_turn"] == 0
          and r_mu["all"]["hits_pct"] < 15.0,
          f"a mute player: words {r_mu['all']['words_right_pct']}%, hits {r_mu['all']['hits_pct']}% (dials at 0.5), "
          f"no typing")
    check(r_ch["typing"]["silent_minutes_typed_pct"] == 100.0 and r_ch["all"]["words_right_pct"] < 5.0,
          f"a chattering player: typing in {r_ch['typing']['silent_minutes_typed_pct']}% of silent minutes, "
          f"words {r_ch['all']['words_right_pct']}%")

    # 4. every arm trains a few updates; a stream arm carries its state; timing
    timing = {}
    for arm in ARMS:
        net = make_net(arm, 1, dev)
        t0 = time.perf_counter()
        trace = []
        curve, _ = train(net, arm, 12, 64, 1, lambda m: None, eval_every=12, trace=trace)
        secs = time.perf_counter() - t0
        finite = all(math.isfinite(c["loss"]) for c in curve)
        check(finite, f"{arm} trains 12 updates with a finite loss ({curve[-1]['loss']:.3f}), {secs / 12:.3f} s/upd "
                      f"(stream arms include their silences)")
        if arm.endswith("S"):
            ends = [t for kind, t in trace if kind == "end"]
            starts = [t for kind, t in trace if kind == "start"]
            carried = len(ends) == 12 and all(torch.equal(ends[j], starts[j + 1]) for j in range(11))
            net.refresh_rest()
            moved = float((ends[-1] - net.start(64)).abs().mean())
            check(carried, f"{arm} carries its state from each update into the next (11 of 11 hand-overs exact); "
                           f"mean distance from rest after 12 updates {moved:.4f}")
        net.refresh_rest()
        t0 = time.perf_counter()
        day_test(net, rows=256, beats=MIN, seed=3, say=lambda m: None)
        timing[arm] = dict(s_per_update=round(secs / 12, 3), s_per_day_minute=round(time.perf_counter() - t0, 2))
    # silence simulated without gradients holds no graph
    net = make_net("CS", 1, dev)
    net.refresh_rest()
    st = net.start(4).clone()
    net.prepare()
    st2 = hush(net, st, 30)
    check(not st2.requires_grad, "silence simulated without gradients holds no graph")
    for arm, t in timing.items():
        est = 3000 * t["s_per_update"] + 120 * t["s_per_day_minute"]
        say(f"  timing {arm}: {t['s_per_update']} s/update, {t['s_per_day_minute']} s per day minute (256 rows): "
            f"about {est / 60:.0f} min for 3,000 updates and the 2-hour day")

    # 5. the untrained circuit in 10 minutes of silence from rest (reported)
    net = make_net("C", 1, dev)
    net.prepare()
    net.refresh_rest()
    s0 = net.start(2).clone()
    s1 = hush(net, s0, 10 * MIN)
    say(f"  untrained circuit, 10 min of silence from rest: mean |dv| {float((s1 - s0).abs().mean()):.4f}, "
        f"max {float((s1 - s0).abs().max()):.4f}")
    say("selftest PASS" if not fails else f"selftest FAIL ({len(fails)})")
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "all"))
    ap.add_argument("--arm", default="C", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True

    def say(msg):
        print(msg, flush=True)

    if a.cmd == "check":
        sys.exit(0 if cmd_check(a, say) else 1)
    cmd_all(a, say)
    say("exit=0")


if __name__ == "__main__":
    main()
