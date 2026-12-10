"""Can the circuit learn to use a memory? Stage 1 of proposal_answer_fix.txt (10 December 2026).
Marks and predictions, written before this script: pass_marks_remember.txt.

Five versions learn the answering task (answer.py's text and tests) the same new way: each question-and-answer
record from rest, the learning signal reaching back through the whole record, and on half the records a silence of
up to 1 s between the question and the answer.
  A  today's circuit (lang/circuit_lm.py's CircuitLM, 1,024 nodes), no memory part
  B  High-Z working memory: 64 inner nodes whose own links are gated only by the inputs, a 64-node write bus and
     themselves; read by every node through its gates (no current drawn)
  C  a notebook: a note (32 key and 32 value voltages, 8-bit) after every character heard; 32 query nodes look the
     notes up by content every character, and the blend is pushed as current into 32 recall lanes
  D  held letters (control): one lane per symbol, lit from when the symbol is read in the question line until the
     next question
  G  the GRU of lang/baselines.py, as many trainable numbers as the 1,024-node circuit
Added overnight (10-11 December, pass_marks_converse.txt), for the short-answer text of converse.py (--data converse):
  E  C plus a copy path: each note also keeps the character heard next; 32 copy-query nodes look the notes up after
     every character and the blend of those next characters is added to the output lanes (a pointer, as in pointer
     networks / induction heads), so the circuit can say a word it heard in the question
  H  G plus the same copy path (keys and queries from the GRU's state)

usage:
  python -I -B -u remember.py selftest
  python -I -B -u remember.py timing [--batch 128]
  python -I -B -u remember.py all --arm A --seed 1            (train, then test, then speak; carries on if stopped)
  python -I -B -u remember.py train|test|speak --arm A --seed 1
  python -I -B    remember.py digest
"""
import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402  (puts the project on the path)
import answer_analysis as aa  # noqa: E402
import talk  # noqa: E402
import lang.baselines as bl  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

WORK = an.WORK / "remember"                 # networks: beside the repository
OUT = HERE / "results" / "remember"
ARMS = ("A", "B", "C", "D", "G", "E", "H")
DATA_NAME, TEXT, TESTSET, TAG = "answer", an.TEXT, an.TESTSET, ""
BUCKET = False                              # phase 2: batches of similar length (set by --bucket)
CHUNK = 0                                   # rows a pass at a time inside one update (--chunk; 0: the whole batch)
TURNS_SHAPE = {"turns": (3, 256),           # runs of 1..3 turns, at most 256 characters heard (10 Dec)
               "turns12": (12, 1536)}       # 11 Dec, 2:30 am: runs of 1..12 turns, as long as the 12-turn session
INIT_FROM = ""                              # --init-from conv_E_s1: start from that trained network
LR_OVERRIDE = 0.0                           # --lr: the starting learning rate instead of LR[kind]
GRAPH = False                               # --graph (11 Dec, 7:45 am): circuits' updates recorded once and replayed
SEG = 0                                     # --seg K (11 Dec, 8:05 am): circuits keep every K-th state for learning


def set_data(name):
    """answer: the pilot's text (answer.py). converse: the short-answer text (converse.py), same held-out tests."""
    global DATA_NAME, TEXT, TESTSET, TAG
    if name in ("converse",) + tuple(TURNS_SHAPE):   # turns: the same text practised as runs of turns (turns.py)
        import converse as cv
        DATA_NAME, TEXT, TESTSET, TAG = name, cv.TEXT, cv.TESTSET, ("conv_" if name == "converse" else name + "_")
    else:
        DATA_NAME, TEXT, TESTSET, TAG = "answer", an.TEXT, an.TESTSET, ""


def vocab_of_text():
    from lang.chars import Vocab
    return Vocab.build(split_text(load_text(TEXT))[0], talk.VOCAB)
NODES = 1024
CUT = 128                                   # characters of each record after its leading line break
SIL_MAX = 50                                # practice silences: 1..50 characters of 20 ms
TEST_SIL = (50, 100, 250)                   # 1, 2 and 5 s
SIL = -1                                    # a character's time with no input at all
N_MEM = N_BUS = 64
N_NOTE = 32                                 # key, value, query and recall lanes each
NOTES = 256
CAP_LO, CAP_HI = 0.002, 10.0
LANE_DRIVE = 0.3 / 16                       # all lanes together start about as strong as one character
LR = dict(circuit=0.02, G=0.002)
LN2 = math.log(2.0)


# ------------------------------------------------------------------------------------ the text
def vocab_ids(vocab):
    return int(vocab.encode("\n")[0]), int(vocab.encode("Q")[0])


def records(vocab):
    """Encoded "\n" + record, cut to CUT + 1 symbols, for the training text and the held-out text."""
    train_text, held_text = split_text(load_text(TEXT))
    enc = lambda t: [vocab.encode("\n" + m.group(0))[:CUT + 1] for m in aa.REC.finditer(t)]  # noqa: E731
    return enc(train_text), enc(held_text)


def make_batch(rows, rng, NL, silences=True):
    """rows: encoded records. Half get a silence of 1..SIL_MAX characters after the question's line break.
    Returns x (inputs, SIL for silence and padding), y (targets), m (1 where the loss counts)."""
    seqs = []
    for ids in rows:
        if silences and rng.random() < 0.5:
            k = int(rng.integers(1, SIL_MAX + 1))
            nl = 1 + int(np.nonzero(ids[1:] == NL)[0][0])          # the question's own line break
            ids = np.concatenate([ids[:nl + 1], np.full(k, SIL), ids[nl + 1:]])
        seqs.append(ids)
    T = max(len(s) for s in seqs) - 1
    x = np.full((len(seqs), T), SIL, dtype=np.int64)
    y = np.zeros((len(seqs), T), dtype=np.int64)
    m = np.zeros((len(seqs), T), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = len(s) - 1
        x[i, :L] = s[:-1]
        y[i, :L] = np.maximum(s[1:], 0)
        m[i, :L] = s[1:] != SIL
    return x, y, m


# ------------------------------------------------------------------------------------ the networks
def q8(x):
    """Stored as an 8-bit number; learning passes straight through the rounding."""
    x = x.clamp(0.0, 1.0)
    return x + (torch.round(x * 255.0) / 255.0 - x).detach()


def attend(q, keys, vals, valid, sharp):
    """Blend of the notes' values by how well their keys match the query (centred dot product), with one empty note
    that recalls nothing."""
    sc = sharp * torch.einsum("bd,bmd->bm", q - 0.5, keys - 0.5)
    sc = sc.masked_fill(~valid, float("-inf"))
    sc = torch.cat([torch.zeros_like(sc[:, :1]), sc], 1)
    w = torch.softmax(sc, -1)[:, 1:]
    return torch.einsum("bm,bmd->bd", w, vals)


def copy_read(q, keys, valid, nxt, sharp, V):
    """The copy path: blend of the characters that followed the notes whose keys match the query (notes whose next
    character is not known yet, or not written, take no part; one empty note copies nothing)."""
    use = valid & (nxt >= 0)
    sc = sharp * torch.einsum("bd,bmd->bm", q - 0.5, keys - 0.5)
    sc = sc.masked_fill(~use, float("-inf"))
    sc = torch.cat([torch.zeros_like(sc[:, :1]), sc], 1)
    w = torch.softmax(sc, -1)[:, 1:]
    return torch.zeros(q.shape[0], V, dtype=w.dtype, device=w.device).scatter_add(1, nxt.clamp(min=0), w)


def lanes_update(lit, inq, prev, ch, NL, Q):
    """D's lanes: a question line starts at a "Q" after a line break; its symbols light their lanes, which stay lit
    until the next question starts."""
    sil = ch < 0
    c = ch.clamp(min=0)
    start = ~sil & (prev == NL) & (c == Q)
    lit = torch.where(start[:, None], torch.zeros_like(lit), lit)
    inq = inq | start
    end = ~sil & (c == NL)
    light = (~sil & inq & ~end).to(lit.dtype)
    lit = torch.maximum(lit, F.one_hot(c, lit.shape[1]).to(lit.dtype) * light[:, None])
    return lit, inq & ~end, torch.where(sil, prev, c)


class CircuitNet(nn.Module):
    def __init__(self, arm, V, seed, NL, Q, dev):
        super().__init__()
        self.arm, self.V, self.NL, self.Q = arm, V, NL, Q
        torch.manual_seed(seed)
        lm = CircuitLM(V, NODES, seed=seed, device=dev)
        self.lm = lm
        gc, n = lm.gc, NODES
        pick = torch.Generator().manual_seed(seed + 7700)
        inner = (V + torch.randperm(n - 2 * V, generator=pick)).to(dev)
        g = torch.Generator(device=dev).manual_seed(seed + 7701)

        def randn(*shape, dtype=torch.float32):
            return torch.randn(*shape, generator=g, device=dev, dtype=dtype)

        empty = torch.zeros(0, dtype=torch.long, device=dev)
        self.register_buffer("lanes", empty)
        self.register_buffer("mem", empty)
        self.register_buffer("bus", empty)
        self.register_buffer("key", empty)
        self.register_buffer("val", empty)
        self.register_buffer("qry", empty)
        with torch.no_grad():
            if arm == "B":
                self.mem, self.bus = inner[:N_MEM], inner[N_MEM:N_MEM + N_BUS]
                M = gc.mask_up.expand(n, n).clone()
                cols = torch.cat([torch.arange(V, device=dev), self.bus, self.mem])
                M[self.mem] = 0.0
                M[self.mem[:, None], cols[None, :]] = 1.0
                gc.mask_up, gc.mask_dn = M, M.clone()
                gc.w_up[self.mem] -= 1.8
                gc.w_dn[self.mem] -= 1.8
                gc.w_bias[self.mem] = -12.0
                gc.w_leak[self.mem] = -12.0
                g_rest, _ = self.conductance()
                tau = torch.exp(math.log(1.0) + torch.rand(N_MEM, generator=g, device=dev, dtype=torch.float64)
                                * math.log(9.0))
                self.c_mem = nn.Parameter(torch.log((tau * g_rest[self.mem]).clamp(CAP_LO, CAP_HI)))
            if arm in ("C", "E"):
                self.lanes = inner[:N_NOTE]
                self.key, self.val, self.qry = (inner[N_NOTE:2 * N_NOTE], inner[2 * N_NOTE:3 * N_NOTE],
                                                inner[3 * N_NOTE:4 * N_NOTE])
                self.log_sharp = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float64, device=dev))
            if arm == "E":
                self.register_buffer("cqry", inner[4 * N_NOTE:5 * N_NOTE].clone())
                self.log_sharp_copy = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float64, device=dev))
                self.copy_gain = nn.Parameter(torch.tensor(-1.0, dtype=torch.float64, device=dev))
            if arm == "D":
                self.lanes = inner[:V]
            if arm in ("C", "D", "E"):              # lanes built like input nodes: quick, a strong leak, ungated
                rows = gc.mask_up.clone()
                rows[self.lanes] = 0.0
                gc.mask_up, gc.mask_dn = rows, rows.clone()
                gc.c[self.lanes] = -8.0
                gc.w_leak[self.lanes] = _logit(0.9)
                gc.bias_on[self.lanes] = 0.0
                gc.a[self.lanes] = 12.0
                gc.b[self.lanes] = -6.0
                for w in (gc.w_up, gc.w_dn):
                    w[:, self.lanes] = _logit(LANE_DRIVE) + randn(n, len(self.lanes)).to(w.dtype)
                self.lane_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))

    # -- physics
    def physical(self):
        P = self.lm.gc.physical(state_dtype=torch.float32)
        if self.arm == "B":
            C = P.C.index_put((self.mem,), self.c_mem.exp().clamp(CAP_LO, CAP_HI).float())
            P = dataclasses.replace(P, C=C, neg_inv_C=-1.0 / C)
        return P

    @torch.no_grad()
    def conductance(self, v=None):
        """Each node's total conductance at state v (default: rest), and with input 0 present."""
        gc, n = self.lm.gc, NODES
        P = gc.physical(state_dtype=torch.float64)
        v = self.lm.rest_state(1, dtype=torch.float64) if v is None else v
        out = []
        for vv in (v, v.clone().index_fill_(1, torch.tensor([0], device=v.device), 1.1)):
            s = torch.sigmoid(P.b + P.a * vv)
            G = s @ P.W.T.double() + P.g0
            out.append((G[0, :n] + G[0, n:]))
        return out

    def k_in(self):
        return (K_MAX * torch.sigmoid(self.lm.in_gain)).float()

    def start(self, B, ring=NOTES):
        v = self.lm.rest_state(B)
        dev = v.device
        if len(self.lanes):                    # (11 Dec) index_fill, not v[:, lanes] = 0.0: the same numbers, and
            v = v.index_fill(1, self.lanes, 0.0)  # no copy from the processor, which a recorded update cannot hold
        st = dict(v=v)
        if self.arm in ("C", "E"):
            st.update(keys=torch.zeros(B, ring, N_NOTE, device=dev), vals=torch.zeros(B, ring, N_NOTE, device=dev),
                      valid=torch.zeros(B, ring, dtype=torch.bool, device=dev),
                      pos=torch.zeros(B, dtype=torch.long, device=dev))
        if self.arm == "E":
            st.update(nxt=torch.full((B, ring), -1, dtype=torch.long, device=dev),
                      copy=torch.zeros(B, self.V, device=dev))
        if self.arm == "D":
            st.update(lit=torch.zeros(B, self.V, device=dev), inq=torch.zeros(B, dtype=torch.bool, device=dev),
                      prev=torch.full((B,), self.NL, dtype=torch.long, device=dev))
        return st

    def _run(self, v, I, S, dt, P):
        for _ in range(S):
            v = self.lm.gc.step(v, I, dt, P)
        return v

    def char(self, st, ch, S, dt, P, ckpt=False):
        """One character's time: ch (B,) a symbol, or SIL for silence."""
        v = st["v"]
        B = v.shape[0]
        sil = ch < 0
        I = F.one_hot(ch.clamp(min=0), NODES).to(v.dtype) * (self.k_in() * (~sil).to(v.dtype))[:, None]
        new = dict(st)
        lane_k = (K_MAX * torch.sigmoid(self.lane_gain)).float() if len(self.lanes) else None
        if self.arm in ("C", "E"):
            rec = attend(v[:, self.qry], st["keys"], st["vals"], st["valid"], self.log_sharp.exp().float())
            I = I.index_add(1, self.lanes, rec * lane_k)
        if self.arm == "E":                         # the latest note learns which character came after it
            ring = st["keys"].shape[1]
            last = ((st["pos"] - 1) % ring)[:, None]
            fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
            new["nxt"] = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch.clamp(min=0)[:, None]), st["nxt"])
        if self.arm == "D":
            lit, inq, prev = lanes_update(st["lit"], st["inq"], st["prev"], ch, self.NL, self.Q)
            new.update(lit=lit, inq=inq, prev=prev)
            I = I.index_add(1, self.lanes, lit * lane_k)
        if ckpt:
            v = checkpoint(lambda a, b: self._run(a, b, S, dt, P), v, I, use_reentrant=False)
        else:
            v = self._run(v, I, S, dt, P)
        new["v"] = v
        if self.arm in ("C", "E"):
            w = ~sil
            idx = (st["pos"] % st["keys"].shape[1])[:, None, None].expand(B, 1, N_NOTE)
            keys = st["keys"].scatter(1, idx, q8(v[:, self.key])[:, None])
            vals = st["vals"].scatter(1, idx, q8(v[:, self.val])[:, None])
            valid = st["valid"].scatter(1, idx[:, :, 0], torch.ones_like(idx[:, :, 0], dtype=torch.bool))
            new.update(keys=torch.where(w[:, None, None], keys, st["keys"]),
                       vals=torch.where(w[:, None, None], vals, st["vals"]),
                       valid=torch.where(w[:, None], valid, st["valid"]), pos=st["pos"] + w.long())
            if self.arm == "E":
                nxt = new["nxt"].scatter(1, idx[:, :, 0], torch.full_like(idx[:, :, 0], -1))
                new["nxt"] = torch.where(w[:, None], nxt, new["nxt"])
                new["copy"] = copy_read(v[:, self.cqry], new["keys"], new["valid"], new["nxt"],
                                        self.log_sharp_copy.exp().float(), self.V)
        return new

    def logits(self, st):
        out = st["v"][:, -self.V:]
        if self.arm == "E":
            out = out + (K_MAX * torch.sigmoid(self.copy_gain)).float() * st["copy"]
        return self.lm.beta.float() * out

    def seq_loss(self, x, y, m, S, dt, ckpt=True, want_logits=False):
        """Bits per counted character over whole records from rest."""
        P = self.physical()
        # (11 Dec, 7:45 am) the ring the circuit has when talking: at most NOTES notes. Runs that write at most NOTES
        # notes (all circuit training before this) give the same numbers; longer runs now match talking.
        st = self.start(x.shape[0], ring=min(x.shape[1], NOTES))
        if ckpt and SEG and not want_logits:
            return self._seg_loss(x, y, m, S, dt, P, st)
        total, lgs = 0.0, []
        for t in range(x.shape[1]):
            st = self.char(st, x[:, t], S, dt, P, ckpt)
            lg = self.logits(st)
            if want_logits:
                lgs.append(lg.detach())
            total = total + (F.cross_entropy(lg, y[:, t], reduction="none") * m[:, t]).sum()
        bits = total / (m.sum() * LN2)
        return (bits, torch.stack(lgs, 1)) if want_logits else bits


    def _seg_loss(self, x, y, m, S, dt, P, st):
        """--seg K (11 Dec, 8:05 am): the same loss, keeping for learning only the state at every K-th character and
        working the K characters in between out again when learning needs them. The notebook is copied at every
        character, and keeping all those copies held most of the card."""
        names = sorted(st)
        T = x.shape[1]
        total = None
        for t0 in range(0, T, SEG):
            def part(*flat, t0=t0, t1=min(t0 + SEG, T)):
                s = dict(zip(names, flat))
                tot = None
                for t in range(t0, t1):
                    s = self.char(s, x[:, t], S, dt, P)
                    c = (F.cross_entropy(self.logits(s), y[:, t], reduction="none") * m[:, t]).sum()
                    tot = c if tot is None else tot + c
                return (tot,) + tuple(s[k] for k in names)
            out = checkpoint(part, *(st[k] for k in names), use_reentrant=False)
            total = out[0] if total is None else total + out[0]
            st = dict(zip(names, out[1:]))
        return total / (m.sum() * LN2)


class GRUNet(nn.Module):
    """G: lang/baselines.py's GRU. H (copy=True): the same with E's copy path, keys and queries read from its state
    (two 32-wide maps, about 2.5% more numbers)."""

    def __init__(self, V, seed, dev, copy=False):
        super().__init__()
        self.arm, self.V, self.copy = ("H" if copy else "G"), V, copy
        torch.manual_seed(seed)
        self.H = bl.matched_hidden(V, CircuitLM.trainable_count(V, NODES))
        self.m = bl.GRULM(V, self.H).to(dev)
        if copy:
            self.wk = nn.Linear(self.H, N_NOTE).to(dev)
            self.wq = nn.Linear(self.H, N_NOTE).to(dev)
            self.log_sharp_copy = nn.Parameter(torch.tensor(math.log(4.0), device=dev))
            self.log_copy_k = nn.Parameter(torch.tensor(math.log(4.0), device=dev))

    def physical(self):
        return None

    def start(self, B, ring=NOTES):
        dev = self.m.out.weight.device
        st = dict(h=torch.zeros(B, self.H, device=dev), lg=torch.zeros(B, self.V, device=dev))
        if self.copy:
            st.update(keys=torch.zeros(B, ring, N_NOTE, device=dev), valid=torch.zeros(B, ring, dtype=torch.bool, device=dev),
                      nxt=torch.full((B, ring), -1, dtype=torch.long, device=dev),
                      pos=torch.zeros(B, dtype=torch.long, device=dev))
        return st

    def _inp(self, x):
        return F.one_hot(x.clamp(min=0), self.V).float() * (x >= 0).float()[..., None]

    def char(self, st, ch, S=None, dt=None, P=None, ckpt=False):
        o, h = self.m.gru(self._inp(ch)[:, None], st["h"][None].contiguous())
        o = o[:, 0]
        new = dict(st, h=h[0], lg=self.m.out(o))
        if self.copy:
            B, ring = ch.shape[0], st["keys"].shape[1]
            sil = ch < 0
            last = ((st["pos"] - 1) % ring)[:, None]
            fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
            nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch.clamp(min=0)[:, None]), st["nxt"])
            w = ~sil
            idx = (st["pos"] % ring)[:, None]
            keys = st["keys"].scatter(1, idx[:, :, None].expand(B, 1, N_NOTE), q8(torch.sigmoid(self.wk(o)))[:, None])
            keys = torch.where(w[:, None, None], keys, st["keys"])
            valid = torch.where(w[:, None], st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool)), st["valid"])
            nxt = torch.where(w[:, None], nxt.scatter(1, idx, torch.full_like(idx, -1)), nxt)
            cp = copy_read(torch.sigmoid(self.wq(o)), keys, valid, nxt, self.log_sharp_copy.exp(), self.V)
            new.update(keys=keys, valid=valid, nxt=nxt, pos=st["pos"] + w.long(), lg=new["lg"] + self.log_copy_k.exp() * cp)
        return new

    def logits(self, st):
        return st["lg"]

    def seq_copy(self, x, o):
        """The copy path over whole records at once (the same as char() one character at a time)."""
        B, T = x.shape
        heard = x >= 0
        keys = q8(torch.sigmoid(self.wk(o)))                          # (B, T, 32): note i, written after char i
        q = torch.sigmoid(self.wq(o))
        t_idx = torch.arange(T, device=x.device)
        # for each note i: the next heard character after i, and when it arrives
        nxt_at = torch.full((B, T), T, dtype=torch.long, device=x.device)
        nxt_ch = torch.full((B, T), -1, dtype=torch.long, device=x.device)
        run_at = torch.full((B,), T, dtype=torch.long, device=x.device)
        run_ch = torch.full((B,), -1, dtype=torch.long, device=x.device)
        for i in range(T - 1, -1, -1):
            nxt_at[:, i], nxt_ch[:, i] = run_at, run_ch
            run_at = torch.where(heard[:, i], torch.full_like(run_at, i), run_at)
            run_ch = torch.where(heard[:, i], x[:, i], run_ch)
        use = heard[:, None, :] & (nxt_at[:, None, :] <= t_idx[None, :, None])     # (B, t, i)
        # (11 Dec, 2:30 am) only the notes still in the stepping ring: the last NOTES heard characters. Runs of
        # at most NOTES heard characters (all training before 11 Dec) are unchanged by this.
        c = heard.long().cumsum(1)
        if int(c[:, -1].max()) > NOTES:
            use = use & ((c[:, :, None] - c[:, None, :]) < NOTES)
        sc = self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, keys - 0.5)
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
        w = torch.softmax(sc, -1)[:, :, 1:]
        # (10:45 pm) a product with one-hot rows instead of scatter_add over a (B, T, T) 64-bit index: the same
        # numbers, without the index (it took about 3 GB of the card on runs of turns 600 steps long)
        cp = torch.bmm(w, F.one_hot(nxt_ch.clamp(min=0), self.V).to(w.dtype))
        return self.log_copy_k.exp() * cp

    def seq_loss(self, x, y, m, S=None, dt=None, ckpt=True, want_logits=False):
        o, _ = self.m.gru(self._inp(x))
        lg = self.m.out(o)
        if self.copy:
            lg = lg + self.seq_copy(x, o)
        ce = F.cross_entropy(lg.reshape(-1, self.V), y.reshape(-1), reduction="none").view_as(m)
        bits = (ce * m).sum() / (m.sum() * LN2)
        return (bits, lg.detach()) if want_logits else bits


def build(arm, vocab, seed, dev):
    NL, Q = vocab_ids(vocab)
    if arm in ("G", "H"):
        return GRUNet(vocab.size, seed, dev, copy=arm == "H")
    return CircuitNet(arm, vocab.size, seed, NL, Q, dev)


class Stepper:
    """One character at a time, as answer.py's tests and talk.py's loop need (4 steps of 5 ms a character)."""

    def __init__(self, net, B, dev, temp=an.ANSWER_TEMP):
        self.net, self.temp = net, temp
        with torch.no_grad():
            self.P = net.physical()
            self.st = net.start(B)

    @torch.no_grad()
    def feed(self, ch, mask=None):
        S = talk.LM_STEPS
        new = self.net.char(self.st, ch, S, talk.CHAR_S / S, self.P)
        if mask is not None:
            new = {k: torch.where(mask.view(-1, *([1] * (t.dim() - 1))), t, self.st[k]) for k, t in new.items()}
        self.st = new

    def silence(self, n):
        B = next(iter(self.st.values())).shape[0]
        dev = next(iter(self.st.values())).device
        for _ in range(n):
            self.feed(torch.full((B,), SIL, dtype=torch.long, device=dev))

    @torch.no_grad()
    def logits(self):
        return self.net.logits(self.st)

    def probs(self):
        return torch.softmax(self.logits() / self.temp, dim=-1)


# ------------------------------------------------------------------------------------ training
def ckpt_path(arm, seed):
    return WORK / f"remember_{TAG}{arm}_s{seed}.pt"


def train_json(arm, seed):
    return OUT / "train" / f"{TAG}{arm}_s{seed}.json"


def batch_rows(tr, seed, u, per_pass, batch):
    """The records of update u. With BUCKET, each run of 20 batches is cut from records of similar length (less
    padding); the order of records and of batches is still random."""
    p, i = divmod(u, per_pass)
    order = np.random.default_rng(seed * 1000 + p).permutation(len(tr))
    if not BUCKET:
        return [tr[j] for j in order[i * batch:(i + 1) * batch]]
    G = 20 * batch
    g0 = (i * batch) // G * G
    grp = order[g0:g0 + G]
    grp = grp[np.argsort([len(tr[j]) for j in grp], kind="stable")]
    n_b = len(grp) // batch
    perm = np.random.default_rng(seed * 1000 + p + 7 * g0 + 1).permutation(n_b)
    k = perm[(i * batch - g0) // batch % n_b]
    return [tr[j] for j in grp[k * batch:(k + 1) * batch]]


@torch.no_grad()
def held_bits(net, held, dev, NL, B=256):
    bits, n = 0.0, 0.0
    for i in range(0, len(held), B):
        x, y, m = (torch.from_numpy(a).to(dev) for a in make_batch(held[i:i + B], None, NL, silences=False))
        b = net.seq_loss(x, y, m, talk.LM_STEPS, talk.CHAR_S / talk.LM_STEPS, ckpt=False)
        bits += float(b) * float(m.sum())
        n += float(m.sum())
    return bits / n


class Replay:
    """--graph: a circuit's update recorded once and replayed (CUDA graphs). A circuit update is thousands of small
    steps one after another, so the card waits on launching them, not on the arithmetic; replayed, it does not.
    (11 Dec, 7:45 am) The first version recorded each whole update, once per (rows, length, steps a character); a
    dozen such recordings held 8 GB of the computer's memory and the run stalled (8:17 am). (11 Dec, 8:35 am) Now
    one piece of PIECE characters is recorded twice per (rows, steps a character): forward only, and forward with
    learning given the gradient arriving at its end. An update runs the pieces forward keeping the state at each
    piece's start, then goes back through them, each passing the gradient of its starting state to the one before:
    the same gradients as learning through the whole run (probes_10_11_dec/piece_check.py). The notebook always has
    the NOTES notes it has when talking (empty notes take no part, so the numbers do not change). Rows are padded at
    the end with silence that counts for nothing. Gradients add into the parameters' own .grad, which must not be
    replaced."""

    PIECE = 64

    def __init__(self, net):
        self.net = net
        self.params = [p for p in net.parameters() if p.requires_grad]
        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.graphs, self.pool = {}, None

    def zero(self):
        torch._foreach_zero_([p.grad for p in self.params])

    def _capture(self, R, S, dev):
        net, L, dt = self.net, self.PIECE, talk.CHAR_S / S
        st0 = net.start(R, ring=NOTES)
        names = sorted(st0)
        fl = [k for k in names if st0[k].is_floating_point()]
        g = dict(names=names, fl=fl, s_in={k: st0[k].clone() for k in names},
                 sx=torch.full((R, L), SIL, dtype=torch.long, device=dev),
                 sy=torch.zeros((R, L), dtype=torch.long, device=dev),
                 sm=torch.zeros((R, L), dtype=torch.float32, device=dev), sc=torch.zeros((), device=dev))
        g["g_out"] = {k: torch.zeros_like(st0[k]) for k in fl}

        def fwd():
            with torch.no_grad():
                P = net.physical()
                s = dict(g["s_in"])
                for t in range(L):
                    s = net.char(s, g["sx"][:, t], S, dt, P)
                return s

        def bwd():
            leaves = {k: (g["s_in"][k].detach().requires_grad_(True) if k in fl else g["s_in"][k]) for k in names}
            P = net.physical()
            s, tot = dict(leaves), None
            for t in range(L):
                s = net.char(s, g["sx"][:, t], S, dt, P, ckpt=True)
                c = (F.cross_entropy(net.logits(s), g["sy"][:, t], reduction="none") * g["sm"][:, t]).sum()
                tot = c if tot is None else tot + c
            obj = tot * g["sc"]
            for k in fl:
                obj = obj + (s[k] * g["g_out"][k]).sum()
            gs = torch.autograd.grad(obj, [leaves[k] for k in fl] + self.params, allow_unused=True)
            gp = [(p.grad, d) for p, d in zip(self.params, gs[len(fl):]) if d is not None]
            torch._foreach_add_([a for a, _ in gp], [d for _, d in gp])
            return tot.detach(), {k: (d if d is not None else torch.zeros_like(g["s_in"][k]))
                                  for k, d in zip(fl, gs[:len(fl)])}

        kept = [p.grad.clone() for p in self.params]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):               # warm-up runs, as recording requires
            for _ in range(2):
                fwd()
                bwd()
        torch.cuda.current_stream().wait_stream(side)
        g["fwd"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g["fwd"], pool=self.pool):
            g["s_out"] = fwd()
        if self.pool is None:
            self.pool = g["fwd"].pool()
        g["bwd"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g["bwd"], pool=self.pool):
            g["tot"], g["g_in"] = bwd()
        for p, k in zip(self.params, kept):
            p.grad.copy_(k)
        print(f"  recorded a piece: {R} rows x {L} characters, {S} steps a character", flush=True)
        return g

    def run(self, x, y, m, S, w):
        """Adds w x the gradient of bits per counted character over these rows; returns those bits."""
        R, T = x.shape
        L = self.PIECE
        if (R, S) not in self.graphs:
            self.graphs[(R, S)] = self._capture(R, S, x.device)
        g = self.graphs[(R, S)]
        n = -(-T // L)
        xp = torch.full((R, n * L), SIL, dtype=x.dtype, device=x.device)
        yp = torch.zeros((R, n * L), dtype=y.dtype, device=y.device)
        mp = torch.zeros((R, n * L), dtype=m.dtype, device=m.device)
        xp[:, :T], yp[:, :T], mp[:, :T] = x, y, m
        st = self.net.start(R, ring=NOTES)
        for k in g["names"]:
            g["s_in"][k].copy_(st[k])
        starts = []
        for i in range(n):                          # forward, keeping each piece's starting state
            starts.append({k: g["s_in"][k].clone() for k in g["names"]})
            if i < n - 1:
                g["sx"].copy_(xp[:, i * L:(i + 1) * L])
                g["fwd"].replay()
                for k in g["names"]:
                    g["s_in"][k].copy_(g["s_out"][k])
        norm = m.sum() * LN2
        g["sc"].copy_(w / norm)
        for k in g["fl"]:
            g["g_out"][k].zero_()
        tot = torch.zeros((), device=x.device)
        for i in reversed(range(n)):                # back through the pieces
            for k in g["names"]:
                g["s_in"][k].copy_(starts[i][k])
            g["sx"].copy_(xp[:, i * L:(i + 1) * L])
            g["sy"].copy_(yp[:, i * L:(i + 1) * L])
            g["sm"].copy_(mp[:, i * L:(i + 1) * L])
            g["bwd"].replay()
            tot = tot + g["tot"]
            for k in g["fl"]:
                g["g_out"][k].copy_(g["g_in"][k])
        return tot / norm


def train(arm, seed, dev, batch=128, passes=10.0, max_updates=0):
    vocab = vocab_of_text()
    NL, _ = vocab_ids(vocab)
    tr, held = records(vocab)
    net = build(arm, vocab, seed, dev)
    kind = "G" if arm in ("G", "H") else "circuit"
    lr0 = LR_OVERRIDE or LR[kind]
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    per_pass = len(tr) // batch
    planned = int(round(passes * per_pass))
    total = min(planned, max_updates) if max_updates else planned
    steps = (2, 4)
    pick = np.random.default_rng(seed).integers(0, len(steps), planned + 1)
    config = dict(arm=arm, seed=seed, batch=batch, passes=passes, cut=CUT, sil_max=SIL_MAX, lr=lr0, steps=steps,
                  nodes=NODES if arm != "G" else None, hidden=getattr(net, "H", None), records=len(tr))
    if DATA_NAME != "answer":                     # keys added only off the pilot's settings, so its checkpoints match
        config["data"] = DATA_NAME
    if BUCKET:
        config["bucket"] = True
    if arm == "H":
        config["nodes"] = None
    if INIT_FROM:                                 # go on from a trained network (new optimiser, new schedule)
        config["init_from"] = INIT_FROM
    if GRAPH and kind == "circuit" and dev == "cuda":
        config["graph"] = True
    if SEG and kind == "circuit":
        config["seg"] = SEG
    rp = Replay(net) if config.get("graph") else None
    runs = None
    if DATA_NAME in TURNS_SHAPE:
        import turns as tn
        mt, mh = TURNS_SHAPE[DATA_NAME]
        runs = tn.Turns(split_text(load_text(TEXT))[0], vocab, CUT, SIL_MAX, SIL, max_turns=mt, max_heard=mh)
        config["turns"] = dict(max_turns=mt, follow_share=tn.FOLLOW_SHARE, max_heard=mh, group=tn.GROUP)
    WORK.mkdir(parents=True, exist_ok=True)
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    ck = ckpt_path(arm, seed)
    state = dict(update=0, history=[], seconds=0.0, skipped=0, log=[])
    if ck.exists():
        saved = torch.load(ck, map_location=dev, weights_only=False)
        if saved["config"] == config:
            net.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            state = saved["state"]
            print(f"carrying on from update {state['update']}", flush=True)
        else:
            print("the checkpoint was made with other settings: starting again", flush=True)
    if INIT_FROM and state["update"] == 0:
        src = torch.load(WORK / f"remember_{INIT_FROM}.pt", map_location=dev, weights_only=False)
        net.load_state_dict(src["model"])
        print(f"starting from the trained network {INIT_FROM} (its held-out "
              f"{src['state']['history'][-1]['held_out_bits']:.4f} bits/char)", flush=True)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"{arm} s{seed}: {n_train:,} trainable; {len(tr):,} training records, {len(held):,} held out; "
          f"{per_pass} updates a pass, {total} planned; lr {lr0}", flush=True)

    def results(finished):
        return dict(config=config, trainable=n_train, history=state["history"], log=state["log"],
                    updates=state["update"], planned=planned, seconds=state["seconds"], skipped=state["skipped"],
                    finished=finished, peak_GB=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None,
                    held_out_bits=state["history"][-1]["held_out_bits"] if state["history"] else None)

    def save(finished=False):
        torch.save(dict(config=config, model=net.state_dict(), opt=opt.state_dict(), state=state), ck.with_suffix(".tmp"))
        ck.with_suffix(".tmp").replace(ck)
        train_json(arm, seed).write_text(json.dumps(results(finished), indent=1))

    clock = last_save = time.perf_counter()
    recent = []
    while state["update"] < total:
        u = state["update"]
        if runs is None:
            rows = batch_rows(tr, seed, u, per_pass, batch)
            x, y, m = (torch.from_numpy(a).to(dev) for a in make_batch(rows, np.random.default_rng(seed * 10**6 + u), NL))
        else:                                       # runs of turns carry their own silences
            x, y, m = (torch.from_numpy(a).to(dev) for a in make_batch(runs.batch(seed, u, batch), None, NL, False))
        S = steps[int(pick[u])]
        for grp in opt.param_groups:
            grp["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, u / max(1, planned)))))
        if rp is not None:                          # the same update, replayed (CHUNK rows at a time if set)
            rp.zero()
            R = CHUNK or x.shape[0]
            bits, msum = 0.0, m.sum()
            for i in range(0, x.shape[0], R):
                mc = m[i:i + R]
                Tc = int(mc.sum(0).nonzero().max()) + 1
                w = float(mc.sum() / msum)
                part = rp.run(x[i:i + R, :Tc], y[i:i + R, :Tc], mc[:, :Tc], S, w) * w
                if not torch.isfinite(part):
                    bits = part
                    break
                bits = bits + part
            if not torch.isfinite(bits):
                rp.zero()
        elif not CHUNK or x.shape[0] <= CHUNK:
            opt.zero_grad(set_to_none=True)
            bits = net.seq_loss(x, y, m, S, talk.CHAR_S / S)
            if torch.isfinite(bits):
                bits.backward()
        else:                                       # the same update, CHUNK rows at a time (less memory)
            opt.zero_grad(set_to_none=True)
            bits, msum = 0.0, m.sum()
            for i in range(0, x.shape[0], CHUNK):
                mc = m[i:i + CHUNK]
                Tc = int(mc.sum(0).nonzero().max()) + 1
                b = net.seq_loss(x[i:i + CHUNK, :Tc], y[i:i + CHUNK, :Tc], mc[:, :Tc], S, talk.CHAR_S / S)
                part = b * (mc.sum() / msum)
                if not torch.isfinite(part):
                    bits = part.detach()
                    break
                part.backward()
                bits = bits + part.detach()
            if not torch.isfinite(bits):
                opt.zero_grad(set_to_none=True)
        if torch.isfinite(bits):
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            recent.append(float(bits.detach()))
        else:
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
            b = sum(recent) / max(1, len(recent))
            state["log"].append(dict(update=state["update"], train_bits=round(b, 4)))
            print(f"{time.strftime('%H:%M:%S')} update {state['update']:5d}/{total}  pass {state['update'] / per_pass:5.2f}  "
                  f"train {b:.3f} bits/char  {state['seconds'] / state['update']:.2f} s/update  "
                  f"{state['seconds'] / 60:6.1f} min", flush=True)
            recent = []
        if state["update"] in (total // 2, total):
            hb = held_bits(net, held, dev, NL)
            clock = time.perf_counter()                            # evaluation is not training time
            state["history"].append(dict(update=state["update"], passes=state["update"] / per_pass, held_out_bits=hb))
            print(f"  held out: {hb:.4f} bits/char", flush=True)
            save(state["update"] >= planned)
            last_save = time.perf_counter()
        elif time.perf_counter() - last_save > 600:
            save()
            last_save = time.perf_counter()
    save(state["update"] >= planned)
    print("trained", flush=True)
    return 0


def load(arm, seed, dev):
    vocab = vocab_of_text()
    net = build(arm, vocab, seed, dev)
    saved = torch.load(ckpt_path(arm, seed), map_location=dev, weights_only=False)
    net.load_state_dict(saved["model"])
    net.eval()
    return net, vocab, saved


# ------------------------------------------------------------------------------------ the tests
def feed_lines(st, vocab, strings, dev, lead=True):
    """Each row hears one line break then its own string, from rest, as in training. Shorter rows wait at rest (state
    held, nothing heard) until their line break, so every row ends on the same step and a batch answers exactly as
    each row alone. Until 10 Dec, 9:45 pm the shorter rows heard a run of extra line breaks instead (an.left_pad),
    which no record ever starts with; it cut H's naming of the subject from 84% to 18% (pass_marks_converse.txt).
    lead=False: no line break first (a later turn: rows wait, state held, wherever they are)."""
    ids = an.left_pad(vocab, strings, dev)
    first = torch.tensor([ids.shape[1] - len(s) - (1 if lead else 0) for s in strings], device=dev)
    for j in range(ids.shape[1]):
        st.feed(ids[:, j], mask=first <= j)


def feed_question(st, vocab, qs, dev, sil):
    feed_lines(st, vocab, ["Q: " + q + "\n" for q in qs], dev)
    st.silence(sil)
    for c in vocab.encode("A:"):
        st.feed(torch.full((len(qs),), int(c), dtype=torch.long, device=dev))


@torch.no_grad()
def char_bits(mk, vocab, qs, answers, dev, sil=0, batch=512):
    """Bits on every character of " " + answer + newline after "Q: q\\n", sil silent characters, then "A:"."""
    out = []
    for i in range(0, len(qs), batch):
        Qs, A = qs[i:i + batch], answers[i:i + batch]
        st = mk(len(Qs))
        feed_question(st, vocab, Qs, dev, sil)
        tg = [vocab.encode(" " + a + "\n") for a in A]
        T = max(len(t) for t in tg)
        tgt = torch.zeros(len(tg), T, dtype=torch.long, device=dev)
        msk = torch.zeros(len(tg), T, dtype=torch.float64, device=dev)
        for r, t in enumerate(tg):
            tgt[r, :len(t)] = torch.from_numpy(t).to(dev)
            msk[r, :len(t)] = 1.0
        bits = torch.zeros(len(tg), T, dtype=torch.float64, device=dev)
        for j in range(T):
            lp = torch.log_softmax(st.logits().double(), -1)
            bits[:, j] = -lp.gather(1, tgt[:, j:j + 1])[:, 0] / LN2 * msk[:, j]
            st.feed(tgt[:, j])
        out += [b[:len(t)] for b, t in zip(bits.cpu().numpy(), tg)]
    return out


@torch.no_grad()
def generate(mk, vocab, qs, dev, gen, sil=0, n_chars=an.ANSWER_CHARS):
    st = mk(len(qs))
    feed_question(st, vocab, qs, dev, sil)
    nl = int(vocab.encode("\n")[0])
    out = torch.full((len(qs), n_chars), nl, dtype=torch.long, device=dev)
    done = torch.zeros(len(qs), dtype=torch.bool, device=dev)
    for j in range(n_chars):
        ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
        ch = torch.where(done, torch.full_like(ch, nl), ch)
        out[:, j] = ch
        done = done | (ch == nl)
        if bool(done.all()):
            break
        st.feed(ch, ~done)
    return [vocab.decode(row.tolist()).split("\n")[0].strip() for row in out.cpu()]


def compare(T, own, oth):
    """M1's comparison and the bits saved on the answer's subject word (as answer_analysis.a3)."""
    t_own, t_oth = np.array([b.sum() for b in own]), np.array([b.sum() for b in oth])
    lens = np.array([len(b) for b in own])
    sav = []
    for it, bo, bt in zip(T, own, oth):
        sp = aa.span(it["answer"], it.get("words"))
        if sp:
            sl = slice(sp[0] + 1, sp[1] + 1)
            sav.append(float(bt[sl].sum()) - float(bo[sl].sum()))
    return dict(own_cheaper_pct=round(100.0 * float(np.mean(t_own < t_oth)), 2),
                bits_per_char_own=round(float(np.mean(t_own / lens)), 4),
                bits_per_char_other=round(float(np.mean(t_oth / lens)), 4),
                subject_saving_bits=round(float(np.mean(sav)), 3) if sav else None, n_subject=len(sav))


def pct(xs):
    return round(100.0 * float(np.mean(xs)), 2)


_WORDS = {}


def real_words_pct(answers):
    """Share of the words in the answers that the teacher used anywhere in the training text."""
    import re
    if TEXT not in _WORDS:
        _WORDS[TEXT] = set(re.findall(r"[a-z']+", split_text(load_text(TEXT))[0].lower()))
    ws = [w for a in answers for w in re.findall(r"[a-z']+", a.lower())]
    return round(100.0 * float(np.mean([w in _WORDS[TEXT] for w in ws])), 2) if ws else None


def run_test(arm, seed, dev):
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    net, vocab, saved = load(arm, seed, dev)
    mk = lambda B: Stepper(net, B, dev)  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    res = dict(name=f"remember_{arm}_s{seed}", arm=arm, seed=seed, config=saved["config"],
               held_out_bits=saved["state"]["history"][-1]["held_out_bits"] if saved["state"]["history"] else None,
               temperature=an.ANSWER_TEMP, sets={}, silence={})
    for sname in ("new pairing", "new subject"):
        T = [q for q in tests if q["set"] == sname]
        A = [q["answer"] for q in T]
        own = char_bits(mk, vocab, [q["q"] for q in T], A, dev)
        oth = char_bits(mk, vocab, [q["other_subject_q"] for q in T], A, dev)
        opa = char_bits(mk, vocab, [q["other_pattern_q"] for q in T], A, dev)
        got = generate(mk, vocab, [q["q"] for q in T], dev, gen)
        ctl = generate(mk, vocab, [q["other_subject_q"] for q in T], dev, gen)
        res["sets"][sname] = dict(
            n=len(T), **compare(T, own, oth),
            own_cheaper_than_other_pattern_pct=pct([a.sum() < b.sum() for a, b in zip(own, opa)]),
            names_subject_pct=pct([an.mentions(a, q["words"]) for a, q in zip(got, T)]),
            names_subject_when_asked_about_another_pct=pct([an.mentions(a, q["words"]) for a, q in zip(ctl, T)]),
            names_the_other_subject_when_asked_about_it_pct=pct([an.mentions(a, q["other_subject_words"])
                                                                 for a, q in zip(ctl, T)]),
            real_words_pct=real_words_pct(got), answer_chars_median=float(np.median([len(a) for a in got])),
            examples=[dict(q=q["q"], said=a, teacher=q["answer"]) for q, a in zip(T[:15], got[:15])])
        print(f"[{arm} s{seed}] {sname}: " + json.dumps({k: v for k, v in res["sets"][sname].items()
                                                        if k != "examples"}), flush=True)
    T = [q for q in tests if q["set"] == "new pairing"]
    A = [q["answer"] for q in T]
    for sil in TEST_SIL:
        own = char_bits(mk, vocab, [q["q"] for q in T], A, dev, sil)
        oth = char_bits(mk, vocab, [q["other_subject_q"] for q in T], A, dev, sil)
        got = generate(mk, vocab, [q["q"] for q in T], dev, gen, sil)
        ctl = generate(mk, vocab, [q["other_subject_q"] for q in T], dev, gen, sil)
        key = f"{sil * talk.CHAR_S:g} s"
        res["silence"][key] = dict(**compare(T, own, oth), names_subject_pct=pct([an.mentions(a, q["words"])
                                                                                  for a, q in zip(got, T)]),
                                   names_subject_when_asked_about_another_pct=pct(
                                       [an.mentions(a, q["words"]) for a, q in zip(ctl, T)]),
                                   examples=[dict(q=q["q"], said=a) for q, a in zip(T[:5], got[:5])])
        print(f"[{arm} s{seed}] new pairing, {key} of silence: " + json.dumps(
            {k: v for k, v in res["silence"][key].items() if k != "examples"}), flush=True)
    talks = [q for q in tests if q["set"] == "small talk new"]
    lines = [dict(q=s, practised=True) for s in an.SMALL_TALK[:8]] + [dict(q=q["q"], practised=False, teacher=q["answer"])
                                                                      for q in talks]
    for x, a in zip(lines, generate(mk, vocab, [x["q"] for x in lines], dev, gen)):
        x["said"] = a
    res["small_talk"] = lines
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"{TAG}{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for e in res["sets"]["new pairing"]["examples"][:5]:
        print(f"  Q: {e['q']}\n  A: {e['said']}", flush=True)
    print("tested", flush=True)


def run_speak(arm, seed, dev):
    talk.LAYOUT = "skip_top"
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    net, vocab, _ = load(arm, seed, dev)
    _, typist = talk.load_typist("circuit", seed if talk.typist_path("circuit", seed).exists() else 1, dev)
    rows = [q for q in tests if q["set"] == "new pairing"][:24] + [q for q in tests if q["set"] == "small talk new"]
    st = Stepper(net, len(rows), dev)
    feed_lines(st, vocab, [an.context(q["q"]) for q in rows], dev)      # the prompt, each row from rest
    gen = torch.Generator(device=dev).manual_seed(7300 + seed)
    r = talk.closed_loop(st, typist, torch.zeros(len(rows), 0, dtype=torch.long, device=dev), an.SPEAK_BEATS, dev, gen)
    sc = talk.score_loop(r, an.SPEAK_BEATS)
    keys = r["keys"].cpu().numpy()
    out = []
    for i, q in enumerate(rows):
        typed = vocab.decode([talk.char_of(int(k)) for k in keys[i] if k >= 0])
        nl = typed.find("\n")
        ans = (typed[:nl] if nl >= 0 else typed).strip()
        out.append(dict(q=q["q"], set=q["set"], typed_answer=ans, answer_finished=nl >= 0,
                        names_subject=bool(q["words"]) and an.mentions(ans, q["words"])))
    res = dict(name=f"speak_{arm}_s{seed}", layout=talk.LAYOUT, score=sc,
               answers_finished_pct=pct([o["answer_finished"] for o in out]),
               names_subject_pct=pct([o["names_subject"] for o in out if o["set"] == "new pairing"]), rows=out)
    (OUT / "speak").mkdir(parents=True, exist_ok=True)
    (OUT / "speak" / f"{TAG}{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[speak {arm} s{seed}] {json.dumps(sc)}  names the subject {res['names_subject_pct']}%", flush=True)
    for o in out[:3]:
        print(f"  Q: {o['q']}\n  typed: {o['typed_answer']}", flush=True)
    print("spoken", flush=True)


# ------------------------------------------------------------------------------------ conversation
TALK_LINES = [
    "Hello!", "How are you?", "What is your name?", "What does a cat eat?", "Where does a tiger live?",
    "What sound does a cow make?", "Can a duck swim?", "What color is a banana?", "Is an apple good for you?",
    "What is a hammer for?", "What does a doctor do?", "Who works at the bakery?", "Why is the sun important?",
    "Tell me about elephants.", "What color is a zebra?", "What does a farmer do?", "Where do you keep a toothbrush?",
    "What is cheese made from?", "Good night!", "Thank you!",
    # held out of all practice (test questions: new pairings and new subjects)
    "What does a penguin eat?", "What color is a parrot?", "What is a guitar for?", "Tell me about the airport.",
    "Is a pineapple a fruit or a vegetable?", "What does a librarian do?", "I drew a picture today!",
    "Do you like rain?"]


@torch.no_grad()
def answer_once(net, vocab, dev, q, temp, gen, sil=0):
    """One turn, from rest, as trained: "Q: q" line, sil silent characters, "A:", then its own characters to the
    line break."""
    st = Stepper(net, 1, dev, temp)
    feed_question(st, vocab, [q], dev, sil)
    nl, said = int(vocab.encode("\n")[0]), []
    for _ in range(an.ANSWER_CHARS):
        ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
        if int(ch) == nl:
            break
        said.append(int(ch))
        st.feed(ch)
    return vocab.decode(said).strip()


SESSION = ["Hello!", "What does a cat eat?", "What color is a parrot?", "Where does a tiger live?",
           "What does a librarian do?", "Can a duck swim?", "What is a guitar for?", "Tell me about elephants.",
           "What sound does a cow make?", "Is a pineapple a fruit or a vegetable?", "Thank you!", "Good night!"]


@torch.no_grad()
def say(st, vocab, dev, gen, n_chars=an.ANSWER_CHARS):
    """Each row's own answer, sampled to its line break, which it hears; rows that have finished wait (state held),
    so every row goes on exactly as if alone. A row still talking after n_chars characters is given the line break.
    Returns [(answer, finished with its own line break)]."""
    B = next(iter(st.st.values())).shape[0]
    nl = int(vocab.encode("\n")[0])
    out = torch.full((B, n_chars), nl, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for j in range(n_chars):
        ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
        ch = torch.where(done, torch.full_like(ch, nl), ch)
        out[:, j] = ch
        st.feed(ch, ~done)
        done = done | (ch == nl)
        if bool(done.all()):
            break
    finished = done.clone()
    st.feed(torch.full((B,), nl, dtype=torch.long, device=dev), ~done)
    return [(vocab.decode(row.tolist()).split("\n")[0].strip(), bool(f)) for row, f in zip(out.cpu(), finished.cpu())]


def next_turn(st, vocab, qs, dev, pause=50):
    """After an answer: the blank line that ends a record, pause silent characters (1 s), then the next question
    (rows wait, state held, until their own question starts), "A:"."""
    B = len(qs)
    st.feed(torch.full((B,), int(vocab.encode("\n")[0]), dtype=torch.long, device=dev))
    st.silence(pause)
    feed_lines(st, vocab, ["Q: " + q + "\n" for q in qs], dev, lead=False)
    for c in vocab.encode("A:"):
        st.feed(torch.full((B,), int(c), dtype=torch.long, device=dev))


@torch.no_grad()
def session(net, vocab, dev, lines, temp, gen, pause=50):
    """One unbroken conversation: the state carries from turn to turn (practised only by the turns version, and only
    up to 3 turns). Each turn: "Q: line", the line break, "A:", its own characters to the line break, the blank line
    that ends a record, then pause silent characters (1 s) before the next question. Returns [(answer, finished)]."""
    st = Stepper(net, 1, dev, temp)
    # every practised record starts with a line break; from rest without one the networks fall into printing the
    # "other" symbol for ever (found 10 Dec, 9:30 pm: the first PART 2 transcripts were all "?")
    feed_question(st, vocab, [lines[0]], dev, 0)
    out = [say(st, vocab, dev, gen)[0]]
    for q in lines[1:]:
        next_turn(st, vocab, [q], dev, pause)
        out.append(say(st, vocab, dev, gen)[0])
    return out


FOLLOW_TALK = [  # (first turn, follow-up, the follow-up's full question)
    ("What does a cat eat?", "Where does it live?", "Where does a cat live?"),
    ("Tell me about elephants.", "What color is it?", "What color is an elephant?"),
    ("Who works at the bakery?", "What can you see there?", "What can you see at the bakery?"),
    ("What does a farmer do?", "What do they wear?", "What does a farmer wear?"),
    ("Is an apple good for you?", "What color is it?", "What color is an apple?"),
    ("What is a hammer for?", "Who uses it?", "Who uses a hammer?"),
    ("Tell me about penguins.", "What does it eat?", "What does a penguin eat?"),
    ("Tell me about parrots.", "What color is it?", "What color is a parrot?"),
    ("Tell me about guitars.", "What is it for?", "What is a guitar for?"),
    ("What does a librarian wear?", "What do they do?", "What does a librarian do?")]


def loops(a, k=4):
    """An answer that says one word (3 letters or more) k times or more ("the toy the toy the toy the toy")."""
    import re
    import collections
    c = collections.Counter(w for w in re.findall(r"[a-z']+", a.lower()) if len(w) >= 3)
    return bool(c) and max(c.values()) >= k


@torch.no_grad()
def session_measure(net, vocab, dev, temp, gen, takes=16, pause=50):
    """S2 (added 10:50 pm, before any turns result): the 12-turn SESSION, 16 takes side by side. For the 9 lines
    about a subject: how often the answer names it, against the same lines each from rest (16 answers each).
    Also: answers that loop, real words, answers that end with their own line break."""
    words = {q["q"]: q["words"] for q in an.all_questions()}
    st = Stepper(net, takes, dev, temp)
    feed_question(st, vocab, [SESSION[0]] * takes, dev, 0)
    turns_said = [say(st, vocab, dev, gen)]
    for q in SESSION[1:]:
        next_turn(st, vocab, [q] * takes, dev, pause)
        turns_said.append(say(st, vocab, dev, gen))
    mk = lambda B: Stepper(net, B, dev, temp)  # noqa: E731
    subj = [(i, q) for i, q in enumerate(SESSION) if q in words]
    rest = {q: generate(mk, vocab, [q] * takes, dev, gen) for _, q in subj}
    in_session = [an.mentions(a, words[q]) for i, q in subj for a, _ in turns_said[i]]
    from_rest = [an.mentions(a, words[q]) for _, q in subj for a in rest[q]]
    flat = [a for t in turns_said for a, _ in t]
    return dict(takes=takes, turns=len(SESSION), subject_lines=len(subj),
                names_subject_in_session_pct=pct(in_session), names_subject_from_rest_pct=pct(from_rest),
                loops_pct=pct([loops(a) for a in flat]), loops_from_rest_pct=pct([loops(a) for v in rest.values() for a in v]),
                real_words_pct=real_words_pct(flat), finished_pct=pct([f for t in turns_said for _, f in t]),
                examples=[dict(q=q, said=turns_said[i][0][0]) for i, q in enumerate(SESSION)])


@torch.no_grad()
def run_followup(arm, seed, dev, temp=an.ANSWER_TEMP):
    """T1: a turn about a subject, its own answer, 1 s of quiet, then a follow-up that says "it" or "they" for the
    subject and is a held-out pairing (or a held-out subject). Does the answer name the subject of the turn before?
    Control: the turn before was about another subject (same kind, the follow-up's own question pattern)."""
    import turns as tn
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    net, vocab, _ = load(arm, seed, dev)
    gen = torch.Generator(device=dev).manual_seed(9500 + seed)
    res = dict(name=f"followup_{arm}_s{seed}", arm=arm, seed=seed, data=DATA_NAME, temperature=temp, sets={})
    for sname in ("new pairing", "new subject"):
        T = [q for q in tests if q["set"] == sname and q.get("cat") in tn.FOLLOW]
        fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T]
        got = {}
        for cond, first in (("about it", [q["other_pattern_q"] for q in T]),
                            ("about another", [q["other_subject_q"] for q in T])):
            st = Stepper(net, len(T), dev, temp)
            feed_question(st, vocab, first, dev, 0)
            a1 = say(st, vocab, dev, gen)
            next_turn(st, vocab, fq, dev, 50)
            got[cond] = (a1, say(st, vocab, dev, gen))
        a2 = [a for a, _ in got["about it"][1]]
        c2 = [a for a, _ in got["about another"][1]]
        res["sets"][sname] = dict(
            n=len(T),
            names_subject_pct=pct([an.mentions(a, q["words"]) for a, q in zip(a2, T)]),
            names_subject_when_turn_before_was_another_pct=pct([an.mentions(a, q["words"]) for a, q in zip(c2, T)]),
            names_the_other_subject_then_pct=pct([an.mentions(a, q["other_subject_words"]) for a, q in zip(c2, T)]),
            first_answer_names_subject_pct=pct([an.mentions(a, q["words"]) for (a, _), q in zip(got["about it"][0], T)]),
            real_words_pct=real_words_pct(a2), finished_pct=pct([f for _, f in got["about it"][1]]),
            examples=[dict(first=q["other_pattern_q"], said_first=s1[0], follow=f, said=s2[0], full_question=q["q"])
                      for q, f, s1, s2 in list(zip(T, fq, got["about it"][0], got["about it"][1]))[:15]])
        print(f"[followup {arm} s{seed}] {sname}: " + json.dumps({k: v for k, v in res["sets"][sname].items()
                                                                   if k != "examples"}), flush=True)
    res["session"] = session_measure(net, vocab, dev, temp, gen)
    print(f"[session {arm} s{seed}] " + json.dumps({k: v for k, v in res["session"].items() if k != "examples"}),
          flush=True)
    (OUT / "followup").mkdir(parents=True, exist_ok=True)
    (OUT / "followup" / f"{TAG}{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for e in res["sets"]["new pairing"]["examples"][:4]:
        print(f"  Q: {e['first']}\n  A: {e['said_first']}\n  Q: {e['follow']}\n  A: {e['said']}", flush=True)
    print("followed", flush=True)


def run_converse(arm, seed, dev, temp=an.ANSWER_TEMP, samples=2):
    net, vocab, _ = load(arm, seed, dev)
    gen = torch.Generator(device=dev).manual_seed(4100 + seed)
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    held = {q["q"] for q in tests}
    who = "GRU:    " if arm in ("G", "H") else "circuit:"
    lines = [f"Conversation with {arm} (seed {seed}, data {DATA_NAME}), temperature {temp}.",
             "[held out] = a test question: never practised (a new subject, or a new pairing of question and subject).",
             "", "PART 1: every turn from rest, as trained; two answers to each line.", ""]
    for q in TALK_LINES:
        lines.append(f"you:      {q}" + ("   [held out]" if q in held else ""))
        for _ in range(samples):
            lines.append(f"{who} {answer_once(net, vocab, dev, q, temp, gen)}")
        lines.append("")
    lines += ["PART 2: one unbroken conversation; the state carries from turn to turn with 1 s of quiet between "
              "turns (" + (f"practised in runs of up to {TURNS_SHAPE[DATA_NAME][0]} turns" if DATA_NAME in TURNS_SHAPE
                           else "never practised") + ").", ""]
    said = []
    for take in range(2):
        for q, (a, fin) in zip(SESSION, session(net, vocab, dev, SESSION, temp, gen)):
            lines.append(f"you:      {q}" + ("   [held out]" if q in held else ""))
            lines.append(f"{who} {a}" + ("" if fin else "   [no line break: cut at 200 characters]"))
            said.append((a, fin))
        lines.append("")
    lines += ["PART 3: follow-ups; the second line says \"it\" or \"they\" for the subject of the first "
              "([held out] on a follow-up: its full question is a test question).", ""]
    for first, follow, full in FOLLOW_TALK:
        for take in range(samples):
            out = session(net, vocab, dev, [first, follow], temp, gen)
            lines.append(f"you:      {first}" + ("   [held out]" if first in held else ""))
            lines.append(f"{who} {out[0][0]}")
            lines.append(f"you:      {follow}" + (f"   [held out: {full}]" if full in held else ""))
            lines.append(f"{who} {out[1][0]}")
            lines.append("")
    s1 = dict(session_real_words_pct=real_words_pct([a for a, _ in said]),
              session_finished_pct=pct([f for _, f in said]), session_answers=len(said))
    lines.append("PART 2 measures: " + json.dumps(s1))
    (OUT / "conversation").mkdir(parents=True, exist_ok=True)
    (OUT / "conversation" / f"{TAG}{arm}_s{seed}.json").write_text(json.dumps(s1, indent=1), encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (OUT / "conversation").mkdir(parents=True, exist_ok=True)
    (OUT / "conversation" / f"{TAG}{arm}_s{seed}.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


@torch.no_grad()
def chat(arm, seed, dev, temp):
    """Talk back and forth (11 Dec): the state carries from turn to turn, as in the 12-turn session (one line break
    first, then each question, "A:", its answer to its own line break, the blank line, 1 s of quiet). "/new" starts
    again from rest; an empty line ends."""
    net, vocab, _ = load(arm, seed, dev)
    gen = torch.Generator(device=dev).manual_seed(int(time.time()))
    print(f"Talking with {TAG}{arm} (seed {seed}), temperature {temp}. The conversation carries on from turn to turn;"
          f" '/new' starts afresh, an empty line ends.")
    st = None
    while True:
        try:
            q = input("you: ").strip()
        except EOFError:
            break
        if not q:
            break
        if q == "/new":
            st = None
            print("(starting afresh)")
            continue
        if st is None:
            st = Stepper(net, 1, dev, temp)
            feed_question(st, vocab, [q], dev, 0)
        else:
            next_turn(st, vocab, [q], dev)
        a, fin = say(st, vocab, dev, gen)[0]
        print("it:  " + a + ("" if fin else " ..."))


# ------------------------------------------------------------------------------------ checks
def selftest(dev):
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    vocab = vocab_of_text()
    NL, Q = vocab_ids(vocab)
    tr, held = records(vocab)
    lens = np.array([len(r) - 1 for r in tr])
    check("records read from the training text, each from a line break", len(tr) > 15000 and all(r[0] == NL for r in tr[:200]),
          f"({len(tr)} training records, {len(held)} held out; {pct(lens >= CUT)}% cut at {CUT})")
    rec = vocab.encode("\nQ: Is a cat big?\nA: A cat is small.\n\n")
    rng = np.random.default_rng(3)
    while True:
        x, y, m = make_batch([rec], rng, NL)
        if (x == SIL).any():
            break
    xs, k = x[0], int((x[0] == SIL).sum())
    q_end = len("\nQ: Is a cat big?\n") - 1
    check("the silence sits right after the question's line break, before \"A:\"",
          xs[q_end] == NL and (xs[q_end + 1:q_end + 1 + k] == SIL).all() and xs[q_end + 1 + k] == vocab.encode("A")[0],
          f"({k} characters)")
    check("no loss on predicting the silence, loss on everything else",
          m[0][q_end:q_end + k].sum() == 0 and m[0][q_end + k] == 1 and m[0].sum() == len(rec) - 1)

    B, rows = 6, tr[:6]
    xb, yb, mb = (torch.from_numpy(a).to(dev) for a in make_batch(rows, np.random.default_rng(1), NL))
    xn, yn, mn = (torch.from_numpy(a).to(dev) for a in make_batch(rows, None, NL, silences=False))
    nets = {arm: build(arm, vocab, 1, dev) for arm in ARMS}

    # A is lang/circuit_lm.py's circuit, stepped its own way
    A = nets["A"]
    L = int(mn.sum(1).min())
    with torch.no_grad():
        mine = A.seq_loss(xn[:, :L], yn[:, :L], mn[:, :L], 2, 0.01, ckpt=False)
        theirs, _ = A.lm.chunk_loss(xn[:, :L], yn[:, :L], A.lm.rest_state(B), 2, 0.01)
    check("A's training stepping is CircuitLM.chunk_loss's", abs(float(mine) - float(theirs)) < 1e-5,
          f"({float(mine):.6f} vs {float(theirs):.6f})")
    c_train = None
    for arm, net in nets.items():
        with torch.no_grad():
            _, lg = net.seq_loss(xb, yb, mb, 4, 0.005, ckpt=False, want_logits=True)
        st = Stepper(net, B, dev)
        diff = 0.0
        for t in range(xb.shape[1]):
            st.feed(xb[:, t])
            diff = max(diff, float((st.logits() - lg[:, t]).abs().max()))
        check(f"{arm}: stepping one character at a time (with silences) gives the training's own outputs", diff < 1e-3,
              f"(largest difference {diff:.2e})")
        if arm in ("E", "H"):
            net.zero_grad()
            net.seq_loss(xb, yb, mb, 2, 0.01, ckpt=False).backward()
            gp = net.copy_gain.grad if arm == "E" else net.log_copy_k.grad
            gs = net.log_sharp_copy.grad
            check(f"{arm}: learning reaches the copy path", gp is not None and float(gp.abs()) > 0 and gs is not None
                  and float(gs.abs()) > 0, f"(gradients {float(gp.abs()):.1e}, {float(gs.abs()):.1e})")
            net.zero_grad()
        if arm not in ("G", "H"):
            bits = net.seq_loss(xb, yb, mb, 2, 0.01, ckpt=True)
            bits.backward()
            g_ck = {n_: p.grad.clone() for n_, p in net.named_parameters() if p.grad is not None}
            net.zero_grad()
            bits2 = net.seq_loss(xb, yb, mb, 2, 0.01, ckpt=False)
            bits2.backward()
            gd = max(float((p.grad - g_ck[n_]).abs().max()) for n_, p in net.named_parameters() if p.grad is not None)
            check(f"{arm}: recomputing each character in the backward pass changes no gradient", gd < 1e-4,
                  f"(largest difference {gd:.2e})")
            if arm == "C":
                c_train = float(net.log_sharp.grad.abs()) if net.log_sharp.grad is not None else 0.0
            net.zero_grad()
        mask = torch.tensor([True, False] * (B // 2), device=dev)
        st2 = Stepper(net, B, dev)
        before = {k_: t.clone() for k_, t in st2.st.items()}
        st2.feed(xb[:, 1], mask)
        st2.feed(torch.full((B,), SIL, dtype=torch.long, device=dev), mask)
        still = all(torch.equal(st2.st[k_][~mask], before[k_][~mask]) for k_ in before)
        check(f"{arm}: rows left out of a step do not move", still)
        qs3 = ["Hi!", "What does a cat eat?", "Is a pineapple a fruit or a vegetable?"]
        st3 = Stepper(net, 3, dev)
        feed_question(st3, vocab, qs3, dev, 3)
        alone = []
        for q in qs3:
            s1 = Stepper(net, 1, dev)
            feed_question(s1, vocab, [q], dev, 3)
            alone.append(s1.logits()[0])
        bd = float((st3.logits() - torch.stack(alone)).abs().max())
        check(f"{arm}: questions of different lengths in one batch are answered as each alone (one line break, "
              f"from rest)", bd < 1e-3, f"(largest difference {bd:.2e})")

    # practice in turns (turns.py)
    import turns as tn
    import converse as cv
    runs = tn.Turns(split_text(load_text(TEXT))[0], vocab, CUT, SIL_MAX, SIL)
    made = [runs.one(np.random.default_rng(5000 + i)) for i in range(3000)]
    _, new_pair, new_subj, _, held_words = cv.questions()
    test_q = {q["q"] for q in new_pair + new_subj} | set(an.SMALL_TALK_NEW)
    qs_made = [q for _, said in made for q, _, _ in said]
    check("turns: no test question and no held-out subject among the questions of 3000 runs",
          all(q not in test_q and not an.mentions(q, held_words) for q in qs_made), f"({len(qs_made)} turns)")
    later = [t for _, said in made for t in said[1:]]
    fol = {q for v in tn.FOLLOW.values() for q in v}
    check("turns: 1 to 3 turns a run, each from one line break, at most 256 characters heard",
          {len(s) for _, s in made} <= {1, 2, 3} and all(s[0] == NL and int((s != SIL).sum()) <= tn.MAX_HEARD
                                                        for s, _ in made),
          f"(runs of 1/2/3 turns: {[sum(len(s) == k for _, s in made) for k in (1, 2, 3)]})")
    fshare = pct([f for _, _, f in later])
    check("turns: follow-ups are 25 to 50% of later turns and say no subject's name",
          25 <= fshare <= 50 and all(q in fol for q, _, f in later if f), f"({fshare}%)")
    xt, yt, mt = (torch.from_numpy(a).to(dev) for a in make_batch([s for s, _ in made[:4]], None, NL, False))
    for arm in ("G", "H", "E"):
        with torch.no_grad():
            _, lg = nets[arm].seq_loss(xt, yt, mt, 4, 0.005, ckpt=False, want_logits=True)
        st = Stepper(nets[arm], 4, dev)
        diff = 0.0
        for t in range(xt.shape[1]):
            st.feed(xt[:, t])
            diff = max(diff, float((st.logits() - lg[:, t]).abs().max()))
        check(f"{arm}: stepping through runs of turns gives the training's own outputs", diff < 1e-3,
              f"(largest difference {diff:.2e} over {xt.shape[1]} steps)")
    st_b = Stepper(nets["H"], 2, dev)
    feed_question(st_b, vocab, ["Hi!", "What does a cat eat?"], dev, 0)
    next_turn(st_b, vocab, ["What is it for?", "Who uses it?"], dev, 7)
    two = []
    for q1, q2 in (("Hi!", "What is it for?"), ("What does a cat eat?", "Who uses it?")):
        s1 = Stepper(nets["H"], 1, dev)
        feed_question(s1, vocab, [q1], dev, 0)
        next_turn(s1, vocab, [q2], dev, 7)
        two.append(s1.logits()[0])
    td = float((st_b.logits() - torch.stack(two)).abs().max())
    check("H: a second turn in a batch (questions of different lengths) goes on as each row alone", td < 1e-3,
          f"(largest difference {td:.2e})")

    # A: silence is no input at all
    st = Stepper(A, 2, dev)
    st.feed(torch.tensor([Q, Q], device=dev))
    st.silence(25)
    check("silence pushes no current into the input nodes", float(st.st["v"][:, :vocab.size].abs().max()) < 1e-3,
          f"(input nodes at most {float(st.st['v'][:, :vocab.size].abs().max()):.1e} V after 0.5 s)")

    # B: the memory part
    Bn = nets["B"]
    M = Bn.lm.gc.mask_up
    allowed = torch.zeros(NODES, dtype=torch.bool, device=dev)
    allowed[:vocab.size], allowed[Bn.bus], allowed[Bn.mem] = True, True, True
    check("B: a memory node's links are gated only by the inputs, the write bus and the memory nodes",
          bool((M[Bn.mem][:, ~allowed] == 0).all()) and bool((M[Bn.mem][:, allowed] == 1).all())
          and bool((Bn.lm.gc.mask_dn == M).all()), f"({int(allowed.sum())} gates each)")
    others = torch.ones(NODES, dtype=torch.bool, device=dev)
    others[:vocab.size] = False
    others[Bn.mem] = False
    check("B: every other node can read the memory nodes", bool((M[others][:, Bn.mem] == 1).all()))
    g_rest, g_char = Bn.conductance()
    C = Bn.c_mem.detach().exp()
    tr_ =(C / g_rest[Bn.mem]).cpu().numpy()
    tw = (C / g_char[Bn.mem]).cpu().numpy()
    check("B: untrained, at rest, the memory time constants spread over 1 to 9 s",
          tr_.min() > 0.99 and tr_.max() < 9.01, f"(median {np.median(tr_):.2f} s; with a character present "
                                                 f"{np.median(tw):.2f} s; leak {float(torch.sigmoid(Bn.lm.gc.w_leak.detach()[Bn.mem]).max()):.1e})")
    with torch.no_grad():
        C_all = Bn.physical().C
    tau_other = (C_all / g_rest.float())[others & ~torch.isin(torch.arange(NODES, device=dev), Bn.mem)]
    print(f"           (the other nodes at rest: median {float(tau_other.median()) * 1000:.1f} ms)", flush=True)

    # C: the notebook
    Cn = nets["C"]
    st = Stepper(Cn, 2, dev)
    with torch.no_grad():
        r0 = attend(st.st["v"][:, Cn.qry], st.st["keys"], st.st["vals"], st.st["valid"], 4.0)
    check("C: with no notes, nothing is recalled", float(r0.abs().max()) == 0.0)
    for c in vocab.encode("\nQ: cat?\n"):
        st.feed(torch.tensor([int(c)] * 2, device=dev))
    n_before = st.st["pos"].clone()
    st.silence(10)
    keys = st.st["keys"][:, :int(n_before[0])]
    check("C: one note per character heard, none in silence", bool((n_before == 9).all())
          and torch.equal(st.st["pos"], n_before))
    check("C: notes are stored as 8-bit numbers", bool(torch.allclose(keys * 255, torch.round(keys * 255), atol=1e-4)))
    check("C: learning reaches the notebook's sharpness", c_train is not None and c_train > 0, f"(gradient {c_train:.2e})")

    # D: the held letters
    Dn = nets["D"]
    st = Stepper(Dn, 1, dev)
    q_line = "Q: Is a cat big?"
    for c in vocab.encode("\n" + q_line + "\n"):
        st.feed(torch.tensor([int(c)], device=dev))
    lit_q = st.st["lit"].clone()
    want = torch.zeros_like(lit_q)
    want[0, torch.from_numpy(vocab.encode(q_line)).to(dev)] = 1.0
    st.silence(20)
    for c in vocab.encode("A: A dog is big.\n\n"):
        st.feed(torch.tensor([int(c)], device=dev))
    held_through = torch.equal(st.st["lit"], lit_q)
    for c in vocab.encode("Q: Hi"):
        st.feed(torch.tensor([int(c)], device=dev))
    want2 = torch.zeros_like(lit_q)
    want2[0, torch.from_numpy(vocab.encode("Q: Hi")).to(dev)] = 1.0
    check("D: the question's symbols are lit, and stay lit through the silence and the answer",
          torch.equal(lit_q, want) and held_through, f"({int(lit_q.sum())} lanes)")
    check("D: the next question starts afresh", torch.equal(st.st["lit"], want2))
    for arm in ("E", "H"):
        st = Stepper(nets[arm], 1, dev)
        heard = vocab.encode("\nQ: cat?\n")
        for c in heard:
            st.feed(torch.tensor([int(c)], device=dev))
        n = len(heard)
        first = st.st["nxt"][0, :n].tolist()
        st.silence(7)
        same = st.st["nxt"][0, :n].tolist() == first
        st.feed(torch.tensor([int(vocab.encode("A")[0])], device=dev))
        check(f"{arm}: each note keeps the character heard after it (silence skipped)",
              first == heard[1:].tolist() + [-1] and same and int(st.st["nxt"][0, n - 1]) == int(vocab.encode("A")[0])
              and float(st.st["copy" if arm == "E" else "lg"].abs().sum()) > 0)
    check("G: the same size rule as lang/baselines.py", nets["G"].H == bl.matched_hidden(
        vocab.size, CircuitLM.trainable_count(vocab.size, NODES)), f"(H = {nets['G'].H})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing(dev, batch, arms=ARMS):
    """Seconds per update and card memory for the longest batches (no results are looked at)."""
    vocab = vocab_of_text()
    NL, _ = vocab_ids(vocab)
    tr, _ = records(vocab)
    longest = sorted(tr, key=len)[-batch:]
    x, y, m = (torch.from_numpy(a).to(dev) for a in make_batch(longest, np.random.default_rng(0), NL))
    x = torch.cat([x, torch.full((batch, SIL_MAX), SIL, device=dev)], 1)       # the longest silence on top
    y = torch.cat([y, torch.zeros(batch, SIL_MAX, dtype=torch.long, device=dev)], 1)
    m = torch.cat([m, torch.zeros(batch, SIL_MAX, device=dev)], 1)
    per_pass = len(tr) // batch
    for arm in arms:
        net = build(arm, vocab, 1, dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        torch.cuda.reset_peak_memory_stats()
        out = {}
        for S in (2, 4):
            ts = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                bits = net.seq_loss(x, y, m, S, talk.CHAR_S / S)
                opt.zero_grad()
                bits.backward()
                opt.step()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            out[S] = min(ts[1:])
        hours = 10 * per_pass * (out[2] + out[4]) / 2 / 3600
        print(f"{arm}: {x.shape[1]} characters x {batch} records: {out[2]:.2f} s/update at 2 steps, {out[4]:.2f} at 4; "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; 10 passes ({10 * per_pass} updates) at most "
              f"{hours:.2f} h alone", flush=True)
        del net, opt
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------ digest
def digest():
    S = (1, 2, 3)
    tests = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "test").glob("*.json"))}
    speaks = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "speak").glob("*.json"))}
    trains = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "train").glob("*.json"))}
    names = dict(A="A today's circuit", B="B High-Z memory", C="C notebook", D="D held letters", G="G GRU",
                 E="E notebook + copy", H="H GRU + copy")
    lines = []
    say = lines.append
    say("Can the circuit learn to use a memory? (pass_marks_remember.txt)" if not TAG else
        "Conversation, short-answer text (pass_marks_converse.txt)")
    say("M1: own question cheaper than another subject's in >= 75% of new pairings.  M2: names the subject in >= 50% "
        "and >= 3x the control.")
    m1 = {}
    for arm in ARMS:
        for s in S:
            r = tests.get(f"{TAG}{arm}_s{s}")
            if not r:
                continue
            np_ = r["sets"]["new pairing"]
            ns = r["sets"]["new subject"]
            a = np_["own_cheaper_pct"]
            n_, c_ = np_["names_subject_pct"], np_["names_subject_when_asked_about_another_pct"]
            m1[(arm, s)] = a >= 75
            tj = trains.get(f"{TAG}{arm}_s{s}", {})
            say(f"\n{names[arm]}, seed {s}: held-out {r.get('held_out_bits') or tj.get('held_out_bits')} bits/char; "
                f"{(tj.get('seconds') or 0) / 60:.0f} min of training; {tj.get('skipped', 0)} updates skipped")
            say(f"  M1 {a}% -> {'PASS' if a >= 75 else 'FAIL'};  M2 {n_}% vs {c_}% -> "
                f"{'PASS' if n_ >= 50 and n_ >= 3 * c_ else 'FAIL'};  subject word saves {np_['subject_saving_bits']} bits")
            if np_.get("real_words_pct") is not None:
                say(f"  answers: {np_['real_words_pct']}% real words (C1, mark 90%), median {np_['answer_chars_median']} "
                    f"characters")
            say(f"  new subjects: own cheaper {ns['own_cheaper_pct']}%, named {ns['names_subject_pct']}%;  "
                f"other pattern: own cheaper {np_['own_cheaper_than_other_pattern_pct']}%")
            say("  silence before \"A:\": " + "; ".join(
                f"{k}: M1 {v['own_cheaper_pct']}%, named {v['names_subject_pct']}%, saves {v['subject_saving_bits']} bits"
                for k, v in r["silence"].items()))
            sp = speaks.get(f"{TAG}{arm}_s{s}")
            if sp:
                say(f"  typed through the line: {sp['score']['keys_as_chosen_pct']}% keys as chosen, "
                    f"{sp['score']['keys_per_second']} keys/s, {sp['answers_finished_pct']}% finished, "
                    f"subject named in {sp['names_subject_pct']}%")
            for e in np_["examples"][:3]:
                say(f"    Q: {e['q']}  ->  {e['said']}")
    s1 = {arm: m1.get((arm, 1)) for arm in ARMS[:5]}
    if not TAG and all(v is not None for v in s1.values()):
        say("\nWhat seed 1 decides (rule fixed in pass_marks_remember.txt):")
        if not s1["D"] and not s1["G"]:
            say("  1. D and G both fail M1: the training cannot teach copying. Fix the training first.")
        elif s1["G"] and not s1["D"]:
            say("  2. G passes, D fails: the circuit cannot use even a signal held in front of it.")
        if s1["C"] and not s1["B"]:
            say("  3. C passes, B fails: the notebook is the way; stage 2 builds the tiers on it.")
        if s1["B"]:
            say("  4. B passes: capacitors are enough for working memory; keep both.")
        if not s1["B"] and not s1["C"] and s1["D"]:
            say("  5. Neither memory version passes, D does: one written revision round of the memory parts.")
        if s1["B"] or s1["C"]:
            say("  6. A memory version passes at seed 1: seeds 2 and 3 for all five.")
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{TAG}digest.txt").write_text(text + "\n", encoding="utf-8")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "timing", "all", "train", "test", "speak", "digest", "converse", "chat",
                                    "followup"))
    ap.add_argument("--data", default="answer", choices=("answer", "converse") + tuple(TURNS_SHAPE))
    ap.add_argument("--bucket", action="store_true", help="batches of records of similar length")
    ap.add_argument("--temp", type=float, default=an.ANSWER_TEMP)
    ap.add_argument("--arm", default="A", choices=ARMS)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--passes", type=float, default=10.0)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--device", default="cuda")  # asking the card only when it is wanted: --device cpu never waits on it
    ap.add_argument("--gpu-mem-gb", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=0, help="rows at a time inside one update (the same update)")
    ap.add_argument("--init-from", default="", help="e.g. conv_E_s1: start from that saved network")
    ap.add_argument("--lr", type=float, default=0.0, help="starting learning rate (default: the version's own)")
    ap.add_argument("--graph", action="store_true", help="circuits: record each update once and replay it (card)")
    ap.add_argument("--seg", type=int, default=0, help="circuits: keep every K-th state for learning (less memory)")
    ap.add_argument("--tag", default="", help="a name inside the run's name, so a new recipe keeps the old files")
    o = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    dev = o.device if (o.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if o.gpu_mem_gb and dev == "cuda":            # a hard cap: past it this job fails, instead of filling the card
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    global BUCKET, CHUNK, INIT_FROM, LR_OVERRIDE, GRAPH, TAG, SEG
    BUCKET, CHUNK, INIT_FROM, LR_OVERRIDE, GRAPH, SEG = o.bucket, o.chunk, o.init_from, o.lr, o.graph, o.seg
    set_data(o.data)
    if o.tag:
        TAG = TAG + o.tag + "_"
    if o.cmd == "chat":
        return chat(o.arm, o.seed, dev, o.temp) or 0
    if o.cmd == "converse":
        return run_converse(o.arm, o.seed, dev, o.temp) or 0
    if o.cmd == "followup":
        return run_followup(o.arm, o.seed, dev, o.temp) or 0
    if o.cmd == "selftest":
        return selftest(dev)
    if o.cmd == "timing":
        return timing(dev, o.batch, o.arms.split(","))
    if o.cmd == "digest":
        return digest()
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} {o.arm} seed {o.seed}", flush=True)
    if o.cmd in ("all", "train"):
        rc = train(o.arm, o.seed, dev, o.batch, o.passes, o.max_updates)
        if rc:
            return rc
    if o.cmd in ("all", "test"):
        run_test(o.arm, o.seed, dev)
    if o.cmd in ("all", "speak"):
        run_speak(o.arm, o.seed, dev)
    if o.cmd == "all" and TAG:
        run_converse(o.arm, o.seed, dev)
        run_followup(o.arm, o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
