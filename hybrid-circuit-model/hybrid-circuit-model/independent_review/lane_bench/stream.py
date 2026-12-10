"""Stream practice (11 Dec, 4:40 am; the owner's idea; marks in pass_marks_stream.txt). The network lives in one
continuous flow of 20 ms ticks:
  - two lanes in, like the board: what it hears (the person's characters) and what it said itself (fed back);
  - one lane out: a character, or QUIET (saying nothing is a trained output);
  - no written cues ("Q:", "A:", line breaks): the person's message just stops, at an irregular typing rhythm;
  - it never starts from rest: 128 endless streams, each update learns from the next 1,024 ticks (20 s) of each,
    and the state (and the copy path's notes) carries on into the next update.
The network is H's (the GRU with the copy path), widened to two lanes in and QUIET out, at H's size.

  python -I stream.py probe                 # one tick at a time == training over windows with carried state
  python -I stream.py all --seed 1          # train, then every test and the transcript
  python -I stream.py test --seed 1
  python -I stream.py digest
"""
import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remember as rm  # noqa: E402  (puts the project on the path)
import answer as an  # noqa: E402
import answer_analysis as aa  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

rm.set_data("converse")
OUT = rm.OUT / "stream"
RUN = "stream"                              # --run stream32: a second run beside the first (5:02 am)
WARM = None                                 # --warm (5:30 am): test rows start from the states training ended in
LANES = "two"                               # --lanes shared (5:37 am): one set of letter inputs + who-said-it flags
RESET_P = 0.0                               # --reset p (5:37 am): each stream powers on from blank with chance p a window
NOTES, N_NOTE, LN2 = rm.NOTES, rm.N_NOTE, rm.LN2
H_TRAINABLE = 2_019_970                     # H's trainable numbers (remember.py arm H, converse text)

# timing, in ticks of 20 ms
GAP_V = np.array([0, 1, 2, 3, 4, 5])        # silent ticks before each of the person's characters
GAP_P = np.array([0.60, 0.25, 0.10, 0.02, 0.02, 0.01])
HES_P, HES = 0.15, (6, 9)                   # one hesitation after a space in 15% of messages
REPLY = (8, 16)                             # the teacher starts 160 to 320 ms after the person's last character
NEXT_TURN = (25, 150)                       # 0.5 to 3 s from the end of an answer to the next message
NEW_CONV = (100, 750)                       # 2 to 15 s of nothing between conversations
MAX_ANSWER = 150                            # practised answers at most this long (the tests cut at 200)
# tests
TEST_REPLY = 12                             # the teacher's answer starts 240 ms after the question (M1's bits)
TEST_HES = 8                                # K2: one 160 ms hesitation mid-sentence
FRESH = 250                                 # "fresh" = 5 s of nothing heard (it never practised a cold start)
END_QUIET = 50                              # an answer is over after 1 s of quiet; the person then speaks
GIVE_UP = 250                               # no answer after 5 s: the person goes on
MAX_CHARS = an.ANSWER_CHARS                 # 200


# ------------------------------------------------------------------------------------ the stream
class Source:
    """Conversations of 1 to 12 turns from the training part of the text (half of later turns follow-ups, as
    turns.py), turned into ticks."""

    def __init__(self, vocab):
        train_text, held_text = split_text(load_text(rm.TEXT))
        self.turns = tn.Turns(train_text, vocab, 160, 1, rm.SIL, max_turns=12, max_heard=10**9)
        self.held = [(m.group(1), m.group(2)) for m in aa.REC.finditer(held_text)]
        self.held = [(q, a) for q, a in self.held if len(a) <= MAX_ANSWER]
        self.vocab, self.V = vocab, vocab.size
        self.n_records = len(self.turns.recs)
        self._enc = {}

    def enc(self, s):
        e = self._enc.get(s)
        if e is None:
            e = self._enc[s] = np.asarray(self.vocab.encode(s), dtype=np.int64)
        return e

    def person(self, q, rng, hesitate=None):
        """The ticks of the person typing q: heard character or -1. hesitate: None = as practised (15% of messages),
        or a number of ticks for one hesitation after the middle space."""
        qi = self.enc(q)
        n = len(qi)
        gaps = rng.choice(GAP_V, size=n, p=GAP_P)
        gaps[0] = 0
        sp = [j for j in range(1, n) if q[j - 1] == " "]
        if hesitate is None:
            if sp and rng.random() < HES_P:
                gaps[sp[int(rng.integers(len(sp)))]] = int(rng.integers(HES[0], HES[1] + 1))
        elif sp:
            gaps[min(sp, key=lambda j: abs(j - n // 2))] = hesitate
        ticks = np.full(n + int(gaps.sum()), -1, dtype=np.int64)
        ticks[np.cumsum(gaps + 1) - 1] = qi
        return ticks

    def turn(self, q, a, rng, before):
        """before ticks of nothing, the person's message, the reply delay, the answer. Returns heard, said (V =
        QUIET)."""
        p = self.person(q, rng)
        ai = self.enc(a)
        r = int(rng.integers(REPLY[0], REPLY[1] + 1))
        T = before + len(p) - 1 + r + len(ai)
        heard = np.full(T, -1, dtype=np.int64)
        said = np.full(T, self.V, dtype=np.int64)
        heard[before:before + len(p)] = p
        s0 = before + len(p) - 1 + r
        said[s0:s0 + len(ai)] = ai
        return heard, said

    def conversation(self, rng):
        for _ in range(100):
            _, turns_said = self.turns.one(rng)
            keep = []
            for q, a, _f in turns_said:
                if len(a) > MAX_ANSWER:
                    break
                keep.append((q, a))
            if keep:
                break
        return self._ticks(keep, rng)

    def held_conversation(self, rng):
        return self._ticks([self.held[int(rng.integers(len(self.held)))]], rng)

    def _ticks(self, conv, rng):
        hs, ss = [], []
        for k, (q, a) in enumerate(conv):
            h, s = self.turn(q, a, rng, 0 if k == 0 else int(rng.integers(NEXT_TURN[0], NEXT_TURN[1] + 1)))
            hs.append(h)
            ss.append(s)
        n = int(rng.integers(NEW_CONV[0], NEW_CONV[1] + 1))
        hs.append(np.full(n, -1, dtype=np.int64))
        ss.append(np.full(n, self.V, dtype=np.int64))
        return np.concatenate(hs), np.concatenate(ss), len(conv)


class Stream:
    """One endless stream (one row of the batch)."""

    def __init__(self, src, rng, held=False):
        self.src, self.rng, self.held = src, rng, held
        self.h = np.zeros(0, dtype=np.int64)
        self.s = np.zeros(0, dtype=np.int64)
        self.last, self.turns = -1, 0

    def take(self, W):
        while len(self.h) < W + 1:
            h, s, n = (self.src.held_conversation if self.held else self.src.conversation)(self.rng)
            self.h, self.s = np.concatenate([self.h, h]), np.concatenate([self.s, s])
            self.turns += n
        h, s, last = self.h[:W + 1].copy(), self.s[:W].copy(), self.last
        self.h, self.s = self.h[W:], self.s[W:]
        self.last = int(s[-1]) if s[-1] < self.src.V else -1
        return h, s, last

    def state(self):
        return dict(rng=self.rng.bit_generator.state, h=self.h, s=self.s, last=self.last, turns=self.turns)

    def restore(self, d):
        self.rng.bit_generator.state = d["rng"]
        self.h, self.s, self.last, self.turns = d["h"], d["s"], d["last"], d["turns"]


def window(streams, W, V):
    """The next W ticks of every stream: heard, own (what it said the tick before), target (char or QUIET), and the
    character heard next tick (-1 if none)."""
    B = len(streams)
    xh, xo, y, z = (np.full((B, W), -1, dtype=np.int64) for _ in range(4))
    for i, st in enumerate(streams):
        h, s, last = st.take(W)
        xh[i], y[i], z[i] = h[:W], s, h[1:W + 1]
        xo[i, 0] = last
        xo[i, 1:] = np.where(s[:-1] < V, s[:-1], -1)
    return xh, xo, y, z


# ------------------------------------------------------------------------------------ the network
def in_width(V, lanes):
    return 2 * V if lanes == "two" else V + 2


def trainable(V, H, lanes="two"):
    return 3 * (in_width(V, lanes) * H + H * H + 2 * H) + (H + 1) * (V + 1) + (H + 1) * V + 2 * (H + 1) * N_NOTE + 2


def matched_width(V, lanes="two"):
    H = 8
    while trainable(V, H + 1, lanes) <= H_TRAINABLE:
        H += 1
    return H


class StreamNet(nn.Module):
    """H's GRU and copy path, with two lanes in (heard, own) and QUIET out, and a second output that predicts the next
    heard character."""

    def __init__(self, V, seed, dev, H=None, lanes="two"):
        super().__init__()
        torch.manual_seed(seed)
        self.V, self.lanes, self.H = V, lanes, H or matched_width(V, lanes)
        self.gru = nn.GRU(in_width(V, lanes), self.H, batch_first=True).to(dev)
        self.out = nn.Linear(self.H, V + 1).to(dev)
        self.hear = nn.Linear(self.H, V).to(dev)
        self.wk = nn.Linear(self.H, N_NOTE).to(dev)
        self.wq = nn.Linear(self.H, N_NOTE).to(dev)
        self.log_sharp_copy = nn.Parameter(torch.tensor(math.log(4.0), device=dev))
        self.log_copy_k = nn.Parameter(torch.tensor(math.log(4.0), device=dev))

    def _inp(self, xh, xo):
        a = F.one_hot(xh.clamp(min=0), self.V).float() * (xh >= 0).float()[..., None]
        b = F.one_hot(xo.clamp(min=0), self.V).float() * (xo >= 0).float()[..., None]
        if self.lanes == "two":
            return torch.cat([a, b], -1)
        # shared: the same letter inputs whoever said it, and two flags: heard, said
        return torch.cat([a + b, (xh >= 0).float()[..., None], (xo >= 0).float()[..., None]], -1)

    def _add_copy(self, lg, cp):
        return torch.cat([lg[..., :self.V] + self.log_copy_k.exp() * cp, lg[..., self.V:]], -1)

    # one tick at a time (the tests), notes in a ring as remember.GRUNet.char
    def start(self, B):
        dev = self.out.weight.device
        return dict(h=torch.zeros(B, self.H, device=dev), keys=torch.zeros(B, NOTES, N_NOTE, device=dev),
                    valid=torch.zeros(B, NOTES, dtype=torch.bool, device=dev),
                    nxt=torch.full((B, NOTES), -1, dtype=torch.long, device=dev),
                    pos=torch.zeros(B, dtype=torch.long, device=dev))

    def tick(self, st, xh, xo):
        o, h = self.gru(self._inp(xh, xo)[:, None], st["h"][None].contiguous())
        o = o[:, 0]
        ev = torch.where(xh >= 0, xh, xo)                      # a note for every character, heard or said
        B, ring = ev.shape[0], st["keys"].shape[1]
        sil = ev < 0
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ev.clamp(min=0)[:, None]), st["nxt"])
        w = ~sil
        idx = (st["pos"] % ring)[:, None]
        keys = st["keys"].scatter(1, idx[:, :, None].expand(B, 1, N_NOTE), rm.q8(torch.sigmoid(self.wk(o)))[:, None])
        keys = torch.where(w[:, None, None], keys, st["keys"])
        valid = torch.where(w[:, None], st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool)), st["valid"])
        nxt = torch.where(w[:, None], nxt.scatter(1, idx, torch.full_like(idx, -1)), nxt)
        cp = rm.copy_read(torch.sigmoid(self.wq(o)), keys, valid, nxt, self.log_sharp_copy.exp(), self.V)
        return dict(h=h[0], keys=keys, valid=valid, nxt=nxt, pos=st["pos"] + w.long(),
                    lg=self._add_copy(self.out(o), cp), hear=self.hear(o))

    # a window of ticks at once (training), carrying on from the window before
    def blank(self, B):
        dev = self.out.weight.device
        return dict(h=torch.zeros(B, self.H, device=dev), keys=torch.zeros(B, NOTES, N_NOTE, device=dev),
                    nxt=torch.full((B, NOTES), -1, dtype=torch.long, device=dev),
                    valid=torch.zeros(B, NOTES, dtype=torch.bool, device=dev))

    def seq(self, xh, xo, carry):
        """carry: h, and the last NOTES notes in order (empty ones first, newest last): keys, nxt (-1: its next
        character not heard yet), valid. Returns logits (B, T, V+1), hearing logits (B, T, V), the new carry
        (detached: learning looks back one window, the state flows on)."""
        B, T = xh.shape
        dev = xh.device
        o, hT = self.gru(self._inp(xh, xo), carry["h"][None].contiguous())
        ev = torch.where(xh >= 0, xh, xo)
        heard = ev >= 0
        keys = rm.q8(torch.sigmoid(self.wk(o)))
        q = torch.sigmoid(self.wq(o))
        t_idx = torch.arange(T, device=dev)
        at = torch.where(heard, t_idx[None].expand(B, T), torch.full_like(ev, T))
        nxt_at = torch.cat([at[:, 1:], torch.full_like(at[:, :1], T)], 1).flip(1).cummin(1).values.flip(1)
        nxt_ch = torch.where(nxt_at < T, ev.gather(1, nxt_at.clamp(max=T - 1)), torch.full_like(ev, -1))
        first_at = at.min(1).values
        first_ch = torch.where(first_at < T, ev.gather(1, first_at.clamp(max=T - 1)[:, None])[:, 0],
                               torch.full_like(first_at, -1))
        kp, np_, vp = carry["keys"], carry["nxt"], carry["valid"]
        M = kp.shape[1]
        pend = vp & (np_ < 0)
        np_eff = torch.where(pend, first_ch[:, None].expand(B, M), np_)
        at_p = torch.where(pend, first_at[:, None].expand(B, M), torch.full_like(np_, -1))
        rank = torch.arange(M - 1, -1, -1, device=dev)
        c = heard.long().cumsum(1)
        use_p = ((vp & (np_eff >= 0))[:, None, :] & (at_p[:, None, :] <= t_idx[None, :, None])
                 & ((c[:, :, None] + rank[None, None, :]) < NOTES))
        use_w = (heard[:, None, :] & (nxt_at[:, None, :] <= t_idx[None, :, None])
                 & ((c[:, :, None] - c[:, None, :]) < NOTES))
        K = torch.cat([kp, keys], 1)
        use = torch.cat([use_p, use_w], 2)
        sc = self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, K - 0.5)
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
        w = torch.softmax(sc, -1)[:, :, 1:]
        nx = torch.cat([np_eff, nxt_ch], 1)
        cp = torch.bmm(w, F.one_hot(nx.clamp(min=0), self.V).to(w.dtype))
        lg = self._add_copy(self.out(o), cp)
        allv = torch.cat([vp, heard], 1)
        score = torch.where(allv, torch.arange(M + T, device=dev)[None].expand(B, M + T),
                            torch.full((B, M + T), -1, dtype=torch.long, device=dev))
        top = score.topk(NOTES, 1).indices.flip(1)
        new = dict(h=hT[0].detach(), keys=K.detach().gather(1, top[..., None].expand(B, NOTES, N_NOTE)),
                   nxt=nx.gather(1, top), valid=allv.gather(1, top))
        return lg, self.hear(o), new


def ckpt_path(seed):
    return rm.WORK / f"{RUN}_H_s{seed}.pt"


def tag(seed):
    return f"{RUN}_H_s{seed}"


def load(seed, dev):
    saved = torch.load(ckpt_path(seed), map_location=dev, weights_only=False)
    vocab = rm.vocab_of_text()
    net = StreamNet(vocab.size, seed, dev, saved["config"]["H"], saved["config"].get("lanes", "two"))
    net.load_state_dict(saved["model"])
    net.eval()
    return net, vocab, saved


# ------------------------------------------------------------------------------------ training
def held_bits(net, src, dev, rows=64, windows=4, W=1024, chunk=8):
    """Held-out records (single turns, the same timing), 64 streams of 4 windows from rest: bits per answer
    character, per quiet tick, per heard character."""
    streams = [Stream(src, np.random.default_rng([4242, i]), held=True) for i in range(rows)]
    carry = net.blank(rows)
    tot = dict(answer=0.0, n_answer=0, quiet=0.0, n_quiet=0, heard=0.0, n_heard=0)
    with torch.no_grad():
        for _ in range(windows):
            XH, XO, Y, Z = (torch.from_numpy(a).to(dev) for a in window(streams, W, net.V))
            parts = []
            for i in range(0, rows, chunk):
                sl = slice(i, i + chunk)
                xh, xo, y, z = XH[sl], XO[sl], Y[sl], Z[sl]
                lg, hl, nc = net.seq(xh, xo, {k: v[sl] for k, v in carry.items()})
                parts.append(nc)
                ce = F.cross_entropy(lg.reshape(-1, net.V + 1), y.reshape(-1), reduction="none").view_as(y)
                ch, zm = y < net.V, z >= 0
                ceh = F.cross_entropy(hl.reshape(-1, net.V), z.clamp(min=0).reshape(-1), reduction="none").view_as(z)
                tot["answer"] += float(ce[ch].sum()); tot["n_answer"] += int(ch.sum())
                tot["quiet"] += float(ce[~ch].sum()); tot["n_quiet"] += int((~ch).sum())
                tot["heard"] += float(ceh[zm].sum()); tot["n_heard"] += int(zm.sum())
                del lg, hl, ce, ceh
            carry = {k: torch.cat([c_[k] for c_ in parts], 0) for k in parts[0]}
    return {k: round(tot[k] / max(1, tot["n_" + k]) / LN2, 4) for k in ("answer", "quiet", "heard")}


def train(seed, dev, passes=10.0, batch=128, W=1024, chunk=32, lr0=0.002, max_updates=0):
    vocab = rm.vocab_of_text()
    V = vocab.size
    src = Source(vocab)
    net = StreamNet(V, seed, dev, lanes=LANES)
    rng = np.random.default_rng(12345)
    tt = tn_ = 0
    for _ in range(400):
        h, _s, n = src.conversation(rng)
        tt, tn_ = tt + len(h), tn_ + n
    per_turn = tt / tn_
    planned = int(math.ceil(passes * src.n_records * per_turn / (batch * W)))
    total = min(planned, max_updates) if max_updates else planned
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    config = dict(kind="stream", arm="H", seed=seed, V=V, H=net.H, batch=batch, window=W, passes=passes, lr=lr0,
                  timing=dict(gaps=GAP_V.tolist(), gap_p=GAP_P.tolist(), hesitation=[HES_P, HES], reply=REPLY,
                              next_turn=NEXT_TURN, new_conversation=NEW_CONV, max_answer=MAX_ANSWER),
                  text=str(rm.TEXT.name), planned=planned)
    if LANES != "two" or RESET_P:
        config.update(lanes=LANES, reset=RESET_P)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    streams = [Stream(src, np.random.default_rng([seed, i, 77])) for i in range(batch)]
    carry = net.blank(batch)
    state = dict(update=0, seconds=0.0, history=[], log=[], skipped=0)
    ck = ckpt_path(seed)
    ck.parent.mkdir(parents=True, exist_ok=True)
    if ck.exists():
        saved = torch.load(ck, map_location=dev, weights_only=False)
        if saved["config"] == config:
            net.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            state = saved["state"]
            for s_, d in zip(streams, saved["streams"]):
                s_.restore(d)
            carry = {k: v.to(dev) for k, v in saved["carry"].items()}
            print(f"carrying on from update {state['update']}", flush=True)
        else:
            print("the checkpoint was made with other settings: starting again", flush=True)
    print(f"{RUN} H s{seed}: hidden {net.H}, {n_train:,} trainable (H: {H_TRAINABLE:,}); {src.n_records:,} training "
          f"records; {per_turn:.0f} ticks a turn; {planned} updates of {batch} x {W} ticks planned ({passes} passes), "
          f"{total} this run; lr {lr0}", flush=True)

    def save(finished=False):
        torch.save(dict(config=config, model=net.state_dict(), opt=opt.state_dict(), state=state,
                        streams=[s_.state() for s_ in streams], carry={k: v.cpu() for k, v in carry.items()}),
                   ck.with_suffix(".tmp"))
        ck.with_suffix(".tmp").replace(ck)
        (OUT / "train").mkdir(parents=True, exist_ok=True)
        (OUT / "train" / f"{tag(seed)}.json").write_text(json.dumps(dict(
            config=config, trainable=n_train, history=state["history"], log=state["log"], updates=state["update"],
            seconds=state["seconds"], finished=finished, turns_seen=sum(s_.turns for s_ in streams),
            peak_GB=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None), indent=1))

    clock = last_save = time.perf_counter()
    recent = []
    while state["update"] < total:
        u = state["update"]
        xh, xo, y, z = (torch.from_numpy(a).to(dev) for a in window(streams, W, V))
        if RESET_P:                                 # power-on: these streams start this window from blank
            on = torch.from_numpy(np.random.default_rng([seed, u, 99]).random(batch) < RESET_P).to(dev)
            if bool(on.any()):
                b0 = net.blank(batch)
                carry = {k: torch.where(on.view(-1, *([1] * (v.dim() - 1))), b0[k], v) for k, v in carry.items()}
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, u / max(1, planned)))))
        opt.zero_grad(set_to_none=True)
        n_all = float((y < V).sum() + (z >= 0).sum())
        parts = dict(answer=0.0, n_answer=0, quiet=0.0, n_quiet=0, heard=0.0, n_heard=0)
        new_carry, ok = [], True
        for i in range(0, batch, chunk):
            sl = slice(i, i + chunk)
            lg, hl, nc = net.seq(xh[sl], xo[sl], {k: v[sl] for k, v in carry.items()})
            yy, zz = y[sl], z[sl]
            ce = F.cross_entropy(lg.reshape(-1, V + 1), yy.reshape(-1), reduction="none").view_as(yy)
            ceh = F.cross_entropy(hl.reshape(-1, V), zz.clamp(min=0).reshape(-1), reduction="none").view_as(zz)
            ch, zm = yy < V, zz >= 0
            loss = (ce.sum() + (ceh * zm).sum()) / (n_all * LN2)
            if not torch.isfinite(loss):
                ok = False
                break
            loss.backward()
            new_carry.append(nc)
            parts["answer"] += float(ce[ch].sum()); parts["n_answer"] += int(ch.sum())
            parts["quiet"] += float(ce[~ch].sum()); parts["n_quiet"] += int((~ch).sum())
            parts["heard"] += float(ceh[zm].sum()); parts["n_heard"] += int(zm.sum())
        if ok:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            carry = {k: torch.cat([c_[k] for c_ in new_carry], 0) for k in new_carry[0]}
            recent.append({k: parts[k] / max(1, parts["n_" + k]) / LN2 for k in ("answer", "quiet", "heard")})
        else:
            opt.zero_grad(set_to_none=True)
            carry = net.blank(batch)
            state["skipped"] += 1
            if state["skipped"] > 20:
                save()
                print("FAILED: the loss stopped being a number more than 20 times", flush=True)
                return 1
        state["update"] += 1
        now = time.perf_counter()
        state["seconds"] += now - clock
        clock = now
        if state["update"] % 25 == 0 or state["update"] == total:
            m = {k: round(float(np.mean([r[k] for r in recent])), 4) for k in ("answer", "quiet", "heard")} if recent else {}
            state["log"].append(dict(update=state["update"], **m))
            print(f"{time.strftime('%H:%M:%S')} update {state['update']:5d}/{total}  answer {m.get('answer', 0):.3f} "
                  f"bits/char  quiet {m.get('quiet', 0):.4f} bits/tick  heard {m.get('heard', 0):.3f} bits/char  "
                  f"{state['seconds'] / state['update']:.2f} s/update {state['seconds'] / 60:6.1f} min  turns seen "
                  f"{sum(s_.turns for s_ in streams):,}", flush=True)
            recent = []
        if state["update"] in (total // 2, total):
            hb = held_bits(net, src, dev)
            clock = time.perf_counter()
            state["history"].append(dict(update=state["update"], **hb))
            print(f"  held out: {json.dumps(hb)}", flush=True)
            save(state["update"] >= planned)
            last_save = time.perf_counter()
        elif time.perf_counter() - last_save > 600:
            save()
            last_save = time.perf_counter()
    save(state["update"] >= planned)
    print("trained", flush=True)
    return 0


# ------------------------------------------------------------------------------------ live, one tick at a time
class Live:
    """B rows of the stream, one tick at a time. Rows not active are held as they are (as if that row were alone and
    the others' timing did not exist)."""

    def __init__(self, net, B, dev, temp, gen):
        self.net, self.dev, self.temp, self.gen, self.B, self.V = net, dev, temp, gen, B, net.V
        self.st = net.start(B)
        self.own = torch.full((B,), -1, dtype=torch.long, device=dev)

    @torch.no_grad()
    def tick(self, xh, active, forced=None):
        new = self.net.tick(self.st, xh, self.own)
        lg = new.pop("lg")
        new.pop("hear")
        self.st = {k: torch.where(active.view(-1, *([1] * (t.dim() - 1))), t, self.st[k]) for k, t in new.items()}
        if forced is None:
            said = torch.multinomial(torch.softmax(lg / self.temp, -1), 1, generator=self.gen)[:, 0]
        else:
            said = forced
        said = torch.where(active, said, torch.full_like(said, self.V))
        self.own = torch.where(active, torch.where(said < self.V, said, torch.full_like(said, -1)), self.own)
        return lg, said

    def all_rows(self):
        return torch.ones(self.B, dtype=torch.bool, device=self.dev)

    def nothing(self):
        return torch.full((self.B,), -1, dtype=torch.long, device=self.dev)

    def idle(self, n, forced_quiet=False, active=None):
        """n ticks of nothing heard. Returns the number of characters each row said."""
        a = self.all_rows() if active is None else active
        q = torch.full((self.B,), self.V, dtype=torch.long, device=self.dev) if forced_quiet else None
        said = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        for _ in range(n):
            _, s = self.tick(self.nothing(), a, q)
            said += (s < self.V).long()
        return said.cpu().numpy()

    def hear(self, src, qs, hesitate=0, forced_quiet=False):
        """The person types each row's line (end-aligned: shorter lines start later, the row held until then), with
        the practised rhythm fixed per line, and no hesitation (hesitate=0) or one of hesitate ticks mid-sentence.
        Returns what each row said while the person was typing (talking over them)."""
        sched = [src.person(q, np.random.default_rng(zlib.crc32(q.encode())), hesitate) for q in qs]
        L = max(len(s) for s in sched)
        start = np.array([L - len(s) for s in sched])
        grid = np.full((self.B, L), -1, dtype=np.int64)
        for i, s in enumerate(sched):
            grid[i, start[i]:] = s
        grid = torch.from_numpy(grid).to(self.dev)
        startt = torch.from_numpy(start).to(self.dev)
        q = torch.full((self.B,), self.V, dtype=torch.long, device=self.dev) if forced_quiet else None
        during = [[] for _ in range(self.B)]
        for j in range(L):
            act = startt <= j
            _, s = self.tick(grid[:, j], act, q)
            for i in torch.nonzero(s < self.V)[:, 0].tolist():
                during[i].append(int(s[i]))
        return during

    def respond(self, during=None):
        """Free running until every row has answered and been quiet for 1 s (then held), or gave nothing for 5 s, or
        said 200 characters. Returns per row dict(answer, finished, onset in ticks (None: never started),
        talked_over)."""
        B, V = self.B, self.V
        during = during or [[] for _ in range(B)]
        chars = [list(d) for d in during]
        started = torch.tensor([len(d) > 0 for d in during], device=self.dev)
        quiet = torch.zeros(B, dtype=torch.long, device=self.dev)
        n = torch.tensor([len(d) for d in during], dtype=torch.long, device=self.dev)
        onset = torch.full((B,), -1, dtype=torch.long, device=self.dev)
        done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        fin = torch.zeros(B, dtype=torch.bool, device=self.dev)
        t = 0
        while not bool(done.all()) and t < GIVE_UP + 4 * MAX_CHARS:
            act = ~done
            _, s = self.tick(self.nothing(), act)
            t += 1
            isc = act & (s < V)
            onset = torch.where(isc & (onset < 0) & ~started, torch.full_like(onset, t), onset)
            started = started | isc
            quiet = torch.where(isc, torch.zeros_like(quiet), quiet + 1)
            n = n + isc.long()
            for i in torch.nonzero(isc)[:, 0].tolist():
                chars[i].append(int(s[i]))
            ended = act & started & (quiet >= END_QUIET)
            fin = fin | ended
            done = done | ended | (act & ~started & (t >= GIVE_UP)) | (act & (n >= MAX_CHARS))
        vocab_dec = self.net._vocab.decode
        return [dict(answer=vocab_dec(c).strip(), finished=bool(f), onset=(int(o) if o >= 0 else None),
                     talked_over=len(d) > 0)
                for c, f, o, d in zip(chars, fin.tolist(), onset.tolist(), during)]


def warm_start(lv):
    """--warm: each row takes one of the states the network was in when training ended (the copy notes kept, in the
    ring's order: oldest first, the next note written over the oldest)."""
    if WARM is None:
        return
    idx = torch.arange(lv.B) % WARM["h"].shape[0]
    lv.st = dict(h=WARM["h"][idx].to(lv.dev).clone(), keys=WARM["keys"][idx].to(lv.dev).clone(),
                 valid=WARM["valid"][idx].to(lv.dev).clone(), nxt=WARM["nxt"][idx].to(lv.dev).clone(),
                 pos=torch.full((lv.B,), NOTES, dtype=torch.long, device=lv.dev))


def fresh(net, B, dev, temp, gen):
    lv = Live(net, B, dev, temp, gen)
    warm_start(lv)
    lv.idle(FRESH)
    return lv


# ------------------------------------------------------------------------------------ the tests
@torch.no_grad()
def answer_bits(net, src, dev, qs, answers, gen):
    """M1: bits on the teacher's answer and on the QUIET that ends it, the person's question typed as in the
    tests, the answer starting 240 ms after it (teacher forced throughout; 5 s of nothing first)."""
    B, V = len(qs), net.V
    lv = Live(net, B, dev, 1.0, gen)
    warm_start(lv)
    lv.idle(FRESH, forced_quiet=True)
    lv.hear(src, qs, forced_quiet=True)
    lv.idle(TEST_REPLY - 1, forced_quiet=True)
    tg = [list(src.enc(a)) + [V] for a in answers]
    T = max(len(t) for t in tg)
    tgt = torch.full((B, T), V, dtype=torch.long, device=dev)
    for r, t in enumerate(tg):
        tgt[r, :len(t)] = torch.tensor(t, device=dev)
    lens = torch.tensor([len(t) for t in tg], device=dev)
    bits = torch.zeros(B, T, dtype=torch.float64, device=dev)
    for j in range(T):
        act = lens > j
        lg, _ = lv.tick(lv.nothing(), act, tgt[:, j])
        lp = torch.log_softmax(lg.double(), -1)
        bits[:, j] = -lp.gather(1, tgt[:, j:j + 1])[:, 0] / LN2 * act
    return [b[:len(t)] for b, t in zip(bits.cpu().numpy(), tg)]


def compare(T, own, oth):
    t_own, t_oth = np.array([b.sum() for b in own]), np.array([b.sum() for b in oth])
    lens = np.array([len(b) for b in own])
    sav = []
    for it, bo, bt in zip(T, own, oth):
        sp = aa.span(it["answer"], it.get("words"))
        if sp:
            sl = slice(sp[0], sp[1])
            sav.append(float(bt[sl].sum()) - float(bo[sl].sum()))
    return dict(own_cheaper_pct=rm.pct(t_own < t_oth), bits_per_char_own=round(float(np.mean(t_own / lens)), 4),
                bits_per_char_other=round(float(np.mean(t_oth / lens)), 4),
                subject_saving_bits=round(float(np.mean(sav)), 3) if sav else None, n_subject=len(sav))


def ask(net, src, dev, qs, temp, gen, hesitate=0):
    lv = fresh(net, len(qs), dev, temp, gen)
    return lv.respond(lv.hear(src, qs, hesitate))


def timing(rs):
    on = [r["onset"] for r in rs if r["onset"] is not None]
    return dict(onset_in_window_pct=rm.pct([r["onset"] is not None and 5 <= r["onset"] <= 50 for r in rs]),
                onset_median_ms=(float(np.median(on)) * 20 if on else None),
                no_answer_pct=rm.pct([r["onset"] is None and not r["talked_over"] for r in rs]),
                talked_over_pct=rm.pct([r["talked_over"] for r in rs]),
                finished_pct=rm.pct([r["finished"] for r in rs]))


@torch.no_grad()
def conversation(net, src, dev, lines, takes, temp, gen, lv=None):
    """lines, one after another in one unbroken stream (fresh first): each turn the person types the line, then it
    answers (or not) until 1 s of quiet. Returns [[result per take] per line], the Live."""
    lv = lv or fresh(net, takes, dev, temp, gen)
    out = []
    for q in lines:
        out.append(lv.respond(lv.hear(src, [q] * takes)))
    return out, lv


def run_tests(seed, dev, temp=an.ANSWER_TEMP):
    global WARM
    net, vocab, saved = load(seed, dev)
    net._vocab = vocab
    if WARM is True:
        WARM = saved["carry"]
    src = Source(vocab)
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    res = dict(name=tag(seed), seed=seed, config=saved["config"], temperature=temp, start="warm" if WARM is not None else "cold",
               held_out=saved["state"]["history"][-1] if saved["state"]["history"] else None, sets={})
    words = {q["q"]: q["words"] for q in an.all_questions()}
    for sname in ("new pairing", "new subject"):
        T = [q for q in tests if q["set"] == sname]
        A = [q["answer"] for q in T]
        own = answer_bits(net, src, dev, [q["q"] for q in T], A, gen)
        oth = answer_bits(net, src, dev, [q["other_subject_q"] for q in T], A, gen)
        got = ask(net, src, dev, [q["q"] for q in T], temp, gen)
        ctl = ask(net, src, dev, [q["other_subject_q"] for q in T], temp, gen)
        a = [r["answer"] for r in got]
        res["sets"][sname] = dict(
            n=len(T), **compare(T, own, oth),
            names_subject_pct=rm.pct([an.mentions(x, q["words"]) for x, q in zip(a, T)]),
            names_subject_when_asked_about_another_pct=rm.pct([an.mentions(r["answer"], q["words"])
                                                               for r, q in zip(ctl, T)]),
            names_the_other_subject_when_asked_about_it_pct=rm.pct([an.mentions(r["answer"], q["other_subject_words"])
                                                                    for r, q in zip(ctl, T)]),
            real_words_pct=rm.real_words_pct(a), answer_chars_median=float(np.median([len(x) for x in a])),
            timing=timing(got),
            examples=[dict(q=q["q"], said=r["answer"], onset_ms=(r["onset"] or 0) * 20, teacher=q["answer"])
                      for q, r in zip(T[:15], got[:15])])
        print(f"[stream s{seed}] {sname}: " + json.dumps({k: v for k, v in res["sets"][sname].items()
                                                          if k != "examples"}), flush=True)
    # K2: one 160 ms hesitation mid-sentence
    T = [q for q in tests if q["set"] == "new pairing"]
    hes = ask(net, src, dev, [q["q"] for q in T], temp, gen, hesitate=TEST_HES)
    res["hesitation"] = dict(timing(hes), names_subject_pct=rm.pct([an.mentions(r["answer"], q["words"])
                                                                    for r, q in zip(hes, T)]))
    print(f"[stream s{seed}] hesitation: " + json.dumps(res["hesitation"]), flush=True)
    # T1: follow-ups
    res["followup"] = {}
    for sname in ("new pairing", "new subject"):
        T = [q for q in tests if q["set"] == sname and q.get("cat") in tn.FOLLOW]
        fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T]
        got = {}
        for cond, first in (("about it", [q["other_pattern_q"] for q in T]),
                            ("about another", [q["other_subject_q"] for q in T])):
            lv = fresh(net, len(T), dev, temp, gen)
            a1 = lv.respond(lv.hear(src, first))
            got[cond] = (a1, lv.respond(lv.hear(src, fq)))
        a2 = [r["answer"] for r in got["about it"][1]]
        c2 = [r["answer"] for r in got["about another"][1]]
        res["followup"][sname] = dict(
            n=len(T), names_subject_pct=rm.pct([an.mentions(x, q["words"]) for x, q in zip(a2, T)]),
            names_subject_when_turn_before_was_another_pct=rm.pct([an.mentions(x, q["words"]) for x, q in zip(c2, T)]),
            names_the_other_subject_then_pct=rm.pct([an.mentions(x, q["other_subject_words"]) for x, q in zip(c2, T)]),
            first_answer_names_subject_pct=rm.pct([an.mentions(r["answer"], q["words"])
                                                   for r, q in zip(got["about it"][0], T)]),
            real_words_pct=rm.real_words_pct(a2), timing=timing(got["about it"][1]),
            examples=[dict(first=q["other_pattern_q"], said_first=r1["answer"], follow=f, said=r2["answer"])
                      for q, f, r1, r2 in list(zip(T, fq, got["about it"][0], got["about it"][1]))[:15]])
        print(f"[stream followup s{seed}] {sname}: " + json.dumps({k: v for k, v in res["followup"][sname].items()
                                                                   if k != "examples"}), flush=True)
    # S2 (and S1's measures on the same takes), then K3: 60 s of nothing
    takes = 16
    sess, lv = conversation(net, src, dev, rm.SESSION, takes, temp, gen)
    subj = [(i, q) for i, q in enumerate(rm.SESSION) if q in words]
    rest = {q: ask(net, src, dev, [q] * takes, temp, gen) for _, q in subj}
    in_s = [an.mentions(r["answer"], words[q]) for i, q in subj for r in sess[i]]
    fr = [an.mentions(r["answer"], words[q]) for _, q in subj for r in rest[q]]
    flat = [r for t in sess for r in t]
    quiet = lv.idle(3000)
    res["session"] = dict(
        takes=takes, turns=len(rm.SESSION), subject_lines=len(subj), names_subject_in_session_pct=rm.pct(in_s),
        names_subject_fresh_pct=rm.pct(fr), loops_pct=rm.pct([rm.loops(r["answer"]) for r in flat]),
        loops_fresh_pct=rm.pct([rm.loops(r["answer"]) for v in rest.values() for r in v]),
        real_words_pct=rm.real_words_pct([r["answer"] for r in flat]), timing=timing(flat),
        quiet_60s_pct=rm.pct(quiet == 0), chars_said_in_60s_mean=float(quiet.mean()))
    print(f"[stream session s{seed}] " + json.dumps(res["session"]), flush=True)
    # 60 turns in one stream (reported): the session five times
    long, _ = conversation(net, src, dev, rm.SESSION * 5, takes, temp, gen)
    per_round = []
    for k in range(5):
        rr = long[k * len(rm.SESSION):(k + 1) * len(rm.SESSION)]
        per_round.append(dict(
            names_subject_pct=rm.pct([an.mentions(r["answer"], words[q]) for i, q in subj for r in rr[i]]),
            loops_pct=rm.pct([rm.loops(r["answer"]) for t in rr for r in t]),
            real_words_pct=rm.real_words_pct([r["answer"] for t in rr for r in t]),
            finished_pct=rm.pct([r["finished"] for t in rr for r in t])))
    res["sixty_turns"] = per_round
    print(f"[stream 60 turns s{seed}] " + json.dumps(per_round), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (("test_H_s%d" % seed if RUN == "stream" else f"test_{tag(seed)}") + ("_warm" if WARM is not None else "") + ".json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    transcript(net, src, dev, seed, temp, gen, tests)
    print("tested", flush=True)


def transcript(net, src, dev, seed, temp, gen, tests):
    held = {q["q"] for q in tests}
    lines = [f"Stream network H (seed {seed}, run {RUN}, " + ("warm start: each take begins from a state training ended in" if WARM is not None else "cold start: each take begins from a blank state") + f"), temperature {temp}. One continuous stream of 20 ms ticks: no 'Q:' or "
             "'A:', the person's message just stops; the network decides when to talk (the time after the person's "
             "last character is shown), and when it has finished (it goes quiet). The person speaks again after 1 s "
             "of its quiet. [held out] = a test question.", "",
             "PART 2: one unbroken conversation, two takes side by side.", ""]
    sess, _ = conversation(net, src, dev, rm.SESSION, 2, temp, gen)
    said = []
    for take in range(2):
        for q, rs in zip(rm.SESSION, sess):
            r = rs[take]
            lines.append(f"you:      {q}" + ("   [held out]" if q in held else ""))
            when = "never answered" if r["onset"] is None else f"after {r['onset'] * 20} ms"
            lines.append(f"stream:   {r['answer']}   ({when}" + ("" if r["finished"] or r["onset"] is None
                                                                  else "; still talking at 200 characters") +
                         ("; talked while you typed" if r["talked_over"] else "") + ")")
            said.append(r)
        lines.append("")
    lines += ["PART 3: follow-ups (\"it\" or \"they\" for the subject of the line before).", ""]
    for first, follow, full in rm.FOLLOW_TALK:
        out, _ = conversation(net, src, dev, [first, follow], 2, temp, gen)
        for take in range(2):
            lines.append(f"you:      {first}" + ("   [held out]" if first in held else ""))
            lines.append(f"stream:   {out[0][take]['answer']}")
            lines.append(f"you:      {follow}" + (f"   [held out: {full}]" if full in held else ""))
            lines.append(f"stream:   {out[1][take]['answer']}")
            lines.append("")
    s1 = dict(session_real_words_pct=rm.real_words_pct([r["answer"] for r in said]),
              session_finished_pct=rm.pct([r["finished"] for r in said]), session_answers=len(said))
    lines.append("PART 2 measures: " + json.dumps(s1))
    (rm.OUT / "conversation").mkdir(parents=True, exist_ok=True)
    (rm.OUT / "conversation" / f"{tag(seed)}{'_warm' if WARM is not None else ''}.json").write_text(json.dumps(s1, indent=1), encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (rm.OUT / "conversation" / f"{tag(seed)}{'_warm' if WARM is not None else ''}.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


# ------------------------------------------------------------------------------------ checks
def probe(dev):
    """Training over windows with the carried state and notes == stepping one tick at a time, over 1,200 ticks
    (more than the 256-note ring), small network."""
    vocab = rm.vocab_of_text()
    V = vocab.size
    src = Source(vocab)
    net = StreamNet(V, 3, dev, H=48, lanes=LANES)
    with torch.no_grad():
        net.log_sharp_copy.fill_(math.log(12.0))
    streams = [Stream(src, np.random.default_rng([9, i])) for i in range(3)]
    Ws = [300, 300, 300, 300]
    xs = [window(streams, W, V) for W in Ws]
    xh = torch.from_numpy(np.concatenate([a[0] for a in xs], 1)).to(dev)
    xo = torch.from_numpy(np.concatenate([a[1] for a in xs], 1)).to(dev)
    y = np.concatenate([a[2] for a in xs], 1)
    ok_own = bool((xo[:, 1:].cpu().numpy() == np.where(y[:, :-1] < V, y[:, :-1], -1)).all())
    with torch.no_grad():
        carry, a = net.blank(3), []
        t0 = 0
        for W in Ws:
            lg, _, carry = net.seq(xh[:, t0:t0 + W], xo[:, t0:t0 + W], carry)
            a.append(lg)
            t0 += W
        a = torch.cat(a, 1)
        st, b = net.start(3), []
        for t in range(xh.shape[1]):
            st = net.tick(st, xh[:, t], xo[:, t])
            b.append(st["lg"])
        b = torch.stack(b, 1)
    events = int(((xh >= 0) | (xo >= 0)).sum(1).min())
    d = float((a - b).abs().max())
    whole, _, _ = net.seq(xh, xo, net.blank(3))
    d_whole = float((whole - b).abs().max())
    # timing of the practice stream
    rng = np.random.default_rng(5)
    convs = [src.conversation(rng) for _ in range(300)]
    ticks = sum(len(h) for h, _, _ in convs)
    turns = sum(n for _, _, n in convs)
    said = sum(int((s < V).sum()) for _, s, _ in convs)
    heard = sum(int((h >= 0).sum()) for h, _, _ in convs)
    print(json.dumps(dict(events_per_row_min=events, own_lane_is_said_before=ok_own, windows_vs_ticks_max_diff=d,
                          one_window_vs_ticks_max_diff=d_whole, hidden=matched_width(V, LANES), lanes=LANES,
                          trainable=trainable(V, matched_width(V, LANES), LANES), ticks_per_turn=round(ticks / turns, 1),
                          answer_char_share=round(said / ticks, 3), heard_char_share=round(heard / ticks, 3),
                          turns_per_conversation=round(turns / len(convs), 2))), flush=True)
    print("PASS" if d < 1e-4 and ok_own and events > NOTES else "FAIL", flush=True)
    # an example: the first 400 ticks of one stream, as text (_ = nothing; heard / said)
    h, s, _ = convs[0]
    show = lambda arr, isq: "".join(("_" if (c < 0 or c >= V) else vocab.decode([int(c)])) for c in arr)  # noqa: E731
    print("heard: " + show(h[:300], False))
    print("said:  " + show(s[:300], True))


def chat(seed, dev, temp):
    """Talk to it: each line you type reaches it at the practised typing rhythm, then it runs freely, tick by tick,
    until it has been quiet for 1 s (or 5 s of nothing). Its answer is shown with when it started. The state carries
    on from line to line, like one unbroken stream; an empty line ends."""
    global WARM
    net, vocab, saved = load(seed, dev)
    net._vocab = vocab
    if WARM is True:
        WARM = saved["carry"]
    src = Source(vocab)
    gen = torch.Generator(device=dev).manual_seed(int(time.time()))
    lv = fresh(net, 1, dev, temp, gen)
    print(f"{tag(seed)} ({'warm' if WARM is not None else 'cold'} start). Type a line and press Enter; an empty line ends.")
    while True:
        try:
            line = input("you:    ").strip()
        except EOFError:
            break
        if not line:
            break
        r = lv.respond(lv.hear(src, [line]))[0]
        when = "said nothing" if r["onset"] is None and not r["talked_over"] else (
            "started while you were typing" if r["talked_over"] else f"started {r['onset'] * 20} ms after you stopped")
        print(f"stream: {r['answer']}   ({when})")


def digest():
    rows = []
    for f in sorted(OUT.glob("test_H_s*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append(r)
    print(json.dumps(rows, indent=1)[:4000])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("probe", "train", "test", "all", "digest", "chat"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--passes", type=float, default=10.0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--gpu-mem-gb", type=float, default=0.0)
    p.add_argument("--run", default="stream")
    p.add_argument("--warm", action="store_true", help="test from the states training ended in")
    p.add_argument("--lanes", default="two", choices=("two", "shared"))
    p.add_argument("--reset", type=float, default=0.0)
    o = p.parse_args()
    global RUN, WARM, LANES, RESET_P
    RUN, LANES, RESET_P = o.run, o.lanes, o.reset
    WARM = True if o.warm else None
    if o.gpu_mem_gb and o.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.what == "probe":
        probe(o.device)
    elif o.what == "digest":
        digest()
    elif o.what == "chat":
        chat(o.seed, o.device, an.ANSWER_TEMP)
    else:
        if o.what in ("train", "all"):
            if train(o.seed, o.device, o.passes, o.batch, o.window, o.chunk, max_updates=o.max_updates):
                sys.exit(1)
        if o.what in ("test", "all"):
            run_tests(o.seed, o.device)
        print("exit=0", flush=True)


if __name__ == "__main__":
    main()
