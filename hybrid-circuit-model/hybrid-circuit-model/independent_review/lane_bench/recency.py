"""A2 Step 2: Note-age recency fix for stream_shared, H-dt, and H (12 Dec 2026; pass_marks_recency.txt).
Imports remember.py, stream.py, timing.py, and notebook_tests.py unchanged.

Adds a query-conditioned recency penalty to every copy-path attention score:
    score_i = sharp * (q - 0.5) . (k_i - 0.5) - lambda(o) * (age_i / 256.0)
where:
    age_i  = number of written notes since note i (character count, invariant to silence length)
    lambda = softplus(w_age(o)), initialized at ~1.0 (w_age.weight=0, bias=log(e - 1)).

Usage (from lane_bench/):
  python -I -B -u recency.py selftest
  python -I -B -u recency.py run --arm stream --seed 1 --gpu-mem-gb 2.0
  python -I -B -u recency.py run --arm Hdt --seed 1 --gpu-mem-gb 2.0
  python -I -B -u recency.py run --arm H --seed 1 --gpu-mem-gb 2.0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import notebook_tests as nt  # noqa: E402
import remember as rm  # noqa: E402
import stream as sm  # noqa: E402
import timing as tm  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "recency"
WORK = rm.WORK
INIT_BIAS = math.log(math.e - 1.0)  # softplus(INIT_BIAS) == 1.0


def copy_read_age(q, keys, valid, nxt, sharp, V, age, lam):
    """Exact copy_read with per-query recency penalty -lam * (age / 256.0)."""
    use = valid & (nxt >= 0)
    sc = sharp * torch.einsum("bd,bnd->bn", q - 0.5, keys - 0.5) - lam * (age.to(q.dtype) / float(rm.NOTES))
    sc = sc.masked_fill(~use, float("-inf"))
    sc = torch.cat([torch.zeros_like(sc[:, :1]), sc], 1)
    w = torch.softmax(sc, -1)[:, 1:]
    return torch.bmm(w[:, None], F.one_hot(nxt.clamp(min=0), V).to(w.dtype))[:, 0]


# ------------------------------------------------------------------------------------ 1. StreamAgeNet
class StreamAgeNet(sm.StreamNet):
    def __init__(self, V, seed, dev, H=None, lanes="shared"):
        super().__init__(V, seed, dev, H=H, lanes=lanes)
        self.w_age = nn.Linear(self.H, 1).to(dev)
        with torch.no_grad():
            self.w_age.weight.zero_()
            self.w_age.bias.fill_(INIT_BIAS)

    def start(self, B):
        st = super().start(B)
        st["written_at"] = torch.zeros(B, sm.NOTES, dtype=torch.long, device=self.out.weight.device)
        return st

    def tick(self, st, xh, xo):
        o, h = self.gru(self._inp(xh, xo)[:, None], st["h"][None].contiguous())
        o = o[:, 0]
        ev = torch.where(xh >= 0, xh, xo)
        B, ring = ev.shape[0], st["keys"].shape[1]
        sil = ev < 0
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ev.clamp(min=0)[:, None]), st["nxt"])
        w = ~sil
        idx = (st["pos"] % ring)[:, None]
        keys = st["keys"].scatter(1, idx[:, :, None].expand(B, 1, sm.N_NOTE), rm.q8(torch.sigmoid(self.wk(o)))[:, None])
        keys = torch.where(w[:, None, None], keys, st["keys"])
        valid = torch.where(w[:, None], st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool)), st["valid"])
        nxt = torch.where(w[:, None], nxt.scatter(1, idx, torch.full_like(idx, -1)), nxt)
        wat = torch.where(w[:, None], st["written_at"].scatter(1, idx, st["pos"][:, None]), st["written_at"])
        new_pos = st["pos"] + w.long()
        age = (new_pos[:, None] - 1 - wat).clamp(min=0)
        lam = F.softplus(self.w_age(o))  # (B, 1)
        cp = copy_read_age(torch.sigmoid(self.wq(o)), keys, valid, nxt, self.log_sharp_copy.exp(), self.V, age, lam)
        return dict(h=h[0], keys=keys, valid=valid, nxt=nxt, written_at=wat, pos=new_pos,
                    lg=self._add_copy(self.out(o), cp), hear=self.hear(o))

    def seq(self, xh, xo, carry):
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
        age_p = (c[:, :, None] + rank[None, None, :]).clamp(min=0)           # (B, T, M)
        age_w = (c[:, :, None] - c[:, None, :]).clamp(min=0)                 # (B, T, T)
        age_all = torch.cat([age_p, age_w], 2).to(q.dtype)                   # (B, T, M + T)
        use_p = ((vp & (np_eff >= 0))[:, None, :] & (at_p[:, None, :] <= t_idx[None, :, None])
                 & ((c[:, :, None] + rank[None, None, :]) < sm.NOTES))
        use_w = (heard[:, None, :] & (nxt_at[:, None, :] <= t_idx[None, :, None])
                 & ((c[:, :, None] - c[:, None, :]) < sm.NOTES))
        K = torch.cat([kp, keys], 1)
        use = torch.cat([use_p, use_w], 2)
        lam = F.softplus(self.w_age(o))                                      # (B, T, 1)
        sc = (self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, K - 0.5)
              - lam * (age_all / float(sm.NOTES)))
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
        w = torch.softmax(sc, -1)[:, :, 1:]
        nx = torch.cat([np_eff, nxt_ch], 1)
        cp = torch.bmm(w, F.one_hot(nx.clamp(min=0), self.V).to(w.dtype))
        lg = self._add_copy(self.out(o), cp)
        allv = torch.cat([vp, heard], 1)
        score = torch.where(allv, torch.arange(M + T, device=dev)[None].expand(B, M + T),
                            torch.full((B, M + T), -1, dtype=torch.long, device=dev))
        top = score.topk(sm.NOTES, 1).indices.flip(1)
        new = dict(h=hT[0].detach(), keys=K.detach().gather(1, top[..., None].expand(B, sm.NOTES, sm.N_NOTE)),
                   nxt=nx.gather(1, top), valid=allv.gather(1, top))
        return lg, self.hear(o), new


# ------------------------------------------------------------------------------------ 2. HdtAgeNet
class HdtAgeNet(tm.HDeltaT):
    def __init__(self, V, seed, dev, H=None):
        super().__init__(V, seed, dev, H=H)
        self.w_age = nn.Linear(self.H, 1).to(dev)
        with torch.no_grad():
            self.w_age.weight.zero_()
            self.w_age.bias.fill_(INIT_BIAS)

    def start(self, B, ring=rm.NOTES):
        st = super().start(B, ring=ring)
        st["written_at"] = torch.zeros(B, ring, dtype=torch.long, device=self.out.weight.device)
        return st

    def char_dt(self, st, ch, dt_log):
        B, ring = ch.shape[0], st["keys"].shape[1]
        inp = torch.cat([F.one_hot(ch, self.V).float(), dt_log[:, None]], -1)[:, None]
        o, h = self.gru(inp, st["h"][None].contiguous())
        o = o[:, 0]
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch[:, None]), st["nxt"])
        idx = (st["pos"] % ring)[:, None]
        keys = st["keys"].scatter(1, idx[:, :, None].expand(B, 1, rm.N_NOTE), rm.q8(torch.sigmoid(self.wk(o)))[:, None])
        valid = st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool))
        nxt = nxt.scatter(1, idx, torch.full_like(idx, -1))
        wat = st["written_at"].scatter(1, idx, st["pos"][:, None])
        new_pos = st["pos"] + 1
        age = (new_pos[:, None] - 1 - wat).clamp(min=0)
        lam = F.softplus(self.w_age(o))
        cp = copy_read_age(torch.sigmoid(self.wq(o)), keys, valid, nxt, self.log_sharp_copy.exp(), self.V, age, lam)
        return dict(h=h[0], lg=self.out(o) + self.log_copy_k.exp() * cp,
                    keys=keys, valid=valid, nxt=nxt, written_at=wat, pos=new_pos)

    def seq_loss(self, x, y, m, S=None, dt=None, ckpt=True, want_logits=False):
        xc, dt_log, yc, mc = self.compress_batch(x, y, m)
        B, Tc = xc.shape
        inp = torch.cat([F.one_hot(xc, self.V).float(), dt_log[..., None]], -1)
        o, _ = self.gru(inp)
        lg = self.out(o)
        keys = rm.q8(torch.sigmoid(self.wk(o)))
        q = torch.sigmoid(self.wq(o))
        t_idx = torch.arange(Tc, device=x.device)
        nxt_ch = torch.cat([xc[:, 1:], torch.full((B, 1), -1, dtype=torch.long, device=x.device)], 1)
        diff = t_idx[None, :, None] - t_idx[None, None, :]
        use = (diff >= 1) & (diff < rm.NOTES)
        lam = F.softplus(self.w_age(o))
        sc = (self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, keys - 0.5)
              - lam * (diff.clamp(min=0).to(q.dtype) / float(rm.NOTES)))
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
        w = torch.softmax(sc, -1)[:, :, 1:]
        cp = torch.bmm(w, F.one_hot(nxt_ch.clamp(min=0), self.V).to(w.dtype))
        lg = lg + self.log_copy_k.exp() * cp
        ce = F.cross_entropy(lg.reshape(-1, self.V), yc.reshape(-1), reduction="none").view_as(mc)
        bits = (ce * mc).sum() / (mc.sum().clamp(min=1.0) * rm.LN2)
        return (bits, lg.detach()) if want_logits else bits


# ------------------------------------------------------------------------------------ 3. HAgeNet
class HAgeNet(rm.GRUNet):
    def __init__(self, V, seed, dev):
        super().__init__(V, seed, dev, copy=True)
        self.w_age = nn.Linear(self.H, 1).to(dev)
        with torch.no_grad():
            self.w_age.weight.zero_()
            self.w_age.bias.fill_(INIT_BIAS)

    def start(self, B, ring=rm.NOTES):
        st = super().start(B, ring=ring)
        st["written_at"] = torch.zeros(B, ring, dtype=torch.long, device=self.m.out.weight.device)
        return st

    def char(self, st, ch, S=None, dt=None, P=None, ckpt=False):
        o, h = self.m.gru(self._inp(ch)[:, None], st["h"][None].contiguous())
        o = o[:, 0]
        B, ring = ch.shape[0], st["keys"].shape[1]
        sil = ch < 0
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch.clamp(min=0)[:, None]), st["nxt"])
        w = ~sil
        idx = (st["pos"] % ring)[:, None]
        keys = st["keys"].scatter(1, idx[:, :, None].expand(B, 1, rm.N_NOTE), rm.q8(torch.sigmoid(self.wk(o)))[:, None])
        keys = torch.where(w[:, None, None], keys, st["keys"])
        valid = torch.where(w[:, None], st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool)), st["valid"])
        nxt = torch.where(w[:, None], nxt.scatter(1, idx, torch.full_like(idx, -1)), nxt)
        wat = torch.where(w[:, None], st["written_at"].scatter(1, idx, st["pos"][:, None]), st["written_at"])
        new_pos = st["pos"] + w.long()
        age = (new_pos[:, None] - 1 - wat).clamp(min=0)
        lam = F.softplus(self.w_age(o))
        cp = copy_read_age(torch.sigmoid(self.wq(o)), keys, valid, nxt, self.log_sharp_copy.exp(), self.V, age, lam)
        return dict(h=h[0], keys=keys, valid=valid, nxt=nxt, written_at=wat, pos=new_pos,
                    lg=self.m.out(o) + self.log_copy_k.exp() * cp)

    def seq_copy(self, x, o):
        B, T = x.shape
        dev = x.device
        heard = x >= 0
        keys = rm.q8(torch.sigmoid(self.wk(o)))
        q = torch.sigmoid(self.wq(o))
        t_idx = torch.arange(T, device=dev)
        at = torch.where(heard, t_idx[None].expand(B, T), torch.full_like(x, T))
        nxt_at = torch.cat([at[:, 1:], torch.full_like(at[:, :1], T)], 1).flip(1).cummin(1).values.flip(1)
        nxt_ch = torch.where(nxt_at < T, x.gather(1, nxt_at.clamp(max=T - 1)), torch.full_like(x, -1))
        c = heard.long().cumsum(1)
        age = (c[:, :, None] - c[:, None, :]).clamp(min=0).to(q.dtype)
        use = heard[:, None, :] & (nxt_at[:, None, :] <= t_idx[None, :, None]) & ((c[:, :, None] - c[:, None, :]) < rm.NOTES)
        lam = F.softplus(self.w_age(o))
        sc = (self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, keys - 0.5)
              - lam * (age / float(rm.NOTES)))
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
        w = torch.softmax(sc, -1)[:, :, 1:]
        return self.log_copy_k.exp() * torch.bmm(w, F.one_hot(nxt_ch.clamp(min=0), self.V).to(w.dtype))


# ------------------------------------------------------------------------------------ runners & evals
def run_stream_age(seed, dev, updates=400, batch=32, W=1024, chunk=16, lr0=0.0005):
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    V = vocab.size
    base_ck = WORK / f"stream_shared_H_s{seed}.pt"
    sv = torch.load(base_ck, map_location=dev, weights_only=False)
    net = StreamAgeNet(V, seed, dev, H=sv["config"]["H"], lanes="shared")
    missing, unexpected = net.load_state_dict(sv["model"], strict=False)
    assert set(missing) == {"w_age.weight", "w_age.bias"} and not unexpected
    src = sm.Source(vocab)
    streams = [sm.Stream(src, np.random.default_rng([seed * 77 + 1, i])) for i in range(batch)]
    carry = net.blank(batch)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    t0 = time.perf_counter()
    print(f"[recency stream s{seed}] fine-tuning +400 upd from {base_ck.name}", flush=True)
    for u in range(updates):
        lr = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        for g in opt.param_groups:
            g["lr"] = lr
        reset = np.random.default_rng(10000 + seed * 1000 + u).random(batch) < 0.05
        for i in np.nonzero(reset)[0]:
            streams[i] = sm.Stream(src, np.random.default_rng([seed * 91, u, int(i)]))
        if reset.any():
            keep = torch.from_numpy(~reset).to(dev)
            carry = {k: torch.where(keep.view(-1, *([1] * (v.dim() - 1))), v,
                                    net.blank(batch)[k]) for k, v in carry.items()}
        XH, XO, Y, Z = (torch.from_numpy(a).to(dev) for a in sm.window(streams, W, V))
        n_all = float(Y.numel() + (Z >= 0).sum())
        opt.zero_grad(set_to_none=True)
        new_carry = []
        tot_loss = 0.0
        for i in range(0, batch, chunk):
            sl = slice(i, i + chunk)
            lg, hl, nc = net.seq(XH[sl], XO[sl], {k: v[sl] for k, v in carry.items()})
            yy, zz = Y[sl], Z[sl]
            ce = F.cross_entropy(lg.reshape(-1, V + 1), yy.reshape(-1), reduction="none").view_as(yy)
            ceh = F.cross_entropy(hl.reshape(-1, V), zz.clamp(min=0).reshape(-1), reduction="none").view_as(zz)
            zm = zz >= 0
            loss = (ce.sum() + (ceh * zm).sum()) / (n_all * rm.LN2)
            loss.backward()
            tot_loss += float(loss.item())
            new_carry.append(nc)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        carry = {k: torch.cat([c_[k] for c_ in new_carry], 0) for k in new_carry[0]}
        if (u + 1) % 50 == 0 or u + 1 == updates:
            print(f"  upd {u+1:4d}/{updates} loss={tot_loss:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    ck_out = WORK / f"recency_stream_shared_s{seed}.pt"
    torch.save(dict(model=net.state_dict(), config=dict(H=net.H, lanes="shared")), ck_out)

    # Evaluate with stream.py's exact test primitives (M2, C1, T1, S2, K1-K3, 60-turn)!
    net.eval()
    net._vocab = vocab
    sm.WARM = None
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    words = {q["q"]: q["words"] for q in an.all_questions()}
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    T_p = [q for q in tests if q["set"] == "new pairing"]
    got = sm.ask(net, src, dev, [q["q"] for q in T_p], an.ANSWER_TEMP, gen)
    a_p = [r["answer"] for r in got]
    tm_p = sm.timing(got)
    hes = sm.ask(net, src, dev, [q["q"] for q in T_p], an.ANSWER_TEMP, gen, hesitate=sm.TEST_HES)
    tm_hes = sm.timing(hes)
    # T1 follow-up
    T_f = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_f]
    lv_f = sm.fresh(net, len(T_f), dev, an.ANSWER_TEMP, gen)
    lv_f.respond(lv_f.hear(src, [q["other_pattern_q"] for q in T_f]))
    a_fol = [r["answer"] for r in lv_f.respond(lv_f.hear(src, fq))]
    # S2 12-turn session + K3 60 s quiet
    takes = 16
    sess, lv_s = sm.conversation(net, src, dev, rm.SESSION, takes, an.ANSWER_TEMP, gen)
    subj = [(i, q) for i, q in enumerate(rm.SESSION) if q in words]
    rest = {q: sm.ask(net, src, dev, [q] * takes, an.ANSWER_TEMP, gen) for _, q in subj}
    in_s = [an.mentions(r["answer"], words[q]) for i, q in subj for r in sess[i]]
    fr = [an.mentions(r["answer"], words[q]) for _, q in subj for r in rest[q]]
    flat = [r for t in sess for r in t]
    quiet = lv_s.idle(3000)
    s2_in = rm.pct(in_s)
    s2_fr = rm.pct(fr)
    res = dict(
        arm="stream_age", seed=seed, updates=updates, seconds=round(time.perf_counter() - t0, 1),
        M2_pct=rm.pct([an.mentions(x, q["words"]) for x, q in zip(a_p, T_p)]),
        C1_pct=rm.real_words_pct(a_p),
        T1_pct=rm.pct([an.mentions(x, q["words"]) for x, q in zip(a_fol, T_f)]),
        S2_in_pct=s2_in, S2_fresh_pct=s2_fr,
        S2_ratio_pct=round(100.0 * s2_in / max(1e-6, s2_fr), 1),
        S2_loops_pct=rm.pct([rm.loops(r["answer"]) for r in flat]),
        S1_words_pct=rm.real_words_pct([r["answer"] for r in flat]),
        K1_onset_in_window_pct=tm_p["onset_in_window_pct"],
        K1_onset_median_ms=tm_p["onset_median_ms"],
        K2_hes_talked_over_pct=tm_hes["talked_over_pct"],
        K3_quiet_60s_pct=rm.pct(quiet == 0),
        mean_lam_probe=round(float(F.softplus(net.w_age.bias).item()), 3),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"recency_stream_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[recency stream s{seed} DONE] M2={res['M2_pct']}% T1={res['T1_pct']}% "
          f"S2={s2_in}/{s2_fr} ({res['S2_ratio_pct']}%) loops={res['S2_loops_pct']}% "
          f"K1={res['K1_onset_in_window_pct']}% K2={res['K2_hes_talked_over_pct']}% "
          f"K3={res['K3_quiet_60s_pct']}%", flush=True)
    return res


def eval_turn_model(net, vocab, dev, seed, is_hdt=False):
    """Full remember.py conversation marks + 60-turn plain-ring crowding + 60 s pause (for Hdt)."""
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    words = {q["q"]: q["words"] for q in an.all_questions()}
    T_p = [q for q in tests if q["set"] == "new pairing"]
    T_s = [q for q in tests if q["set"] == "new subject"]
    T_f = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]

    if is_hdt:
        mk = lambda B: tm.TimingStepper(net, B, dev, an.ANSWER_TEMP)  # noqa: E731
    else:
        mk = lambda B: rm.Stepper(net, B, dev, an.ANSWER_TEMP)  # noqa: E731

    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    got_p = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen)
    got_s = rm.generate(mk, vocab, [q["q"] for q in T_s], dev, gen)
    m2 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_p, T_p)])
    c1 = rm.real_words_pct(got_p)
    ns = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_s, T_s)])

    # T1 follow-up
    st_f = mk(len(T_f))
    rm.feed_question(st_f, vocab, [q["other_pattern_q"] for q in T_f], dev, 0)
    rm.say(st_f, vocab, dev, gen)
    rm.next_turn(st_f, vocab, [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_f], dev)
    a_fol = [a for a, _ in rm.say(st_f, vocab, dev, gen)]
    t1 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(a_fol, T_f)])

    # S2 12-turn session & 60-turn 5-round session (16 takes)
    sess = rm.SESSION
    subj = [(i, q) for i, q in enumerate(sess) if q in words]
    st_s = mk(16)
    rounds = []
    loops_n = 0
    tot_ans = 0
    words_r1 = []
    fin_r1 = []
    for rd in range(5):
        rd_hits = []
        for idx_t, q in enumerate(sess):
            w = words.get(q)
            if rd == 0 and idx_t == 0:
                rm.feed_question(st_s, vocab, [q] * 16, dev, 0)
            else:
                rm.next_turn(st_s, vocab, [q] * 16, dev)
            outs = rm.say(st_s, vocab, dev, gen)
            for a, fin in outs:
                if rd == 0:
                    tot_ans += 1
                    if rm.loops(a):
                        loops_n += 1
                    words_r1.append(a)
                    fin_r1.append(fin)
                if w:
                    rd_hits.append(an.mentions(a, w))
        rounds.append(rm.pct(rd_hits))
    # Fresh baseline for S2
    fresh_hits = []
    for _, q in subj:
        w = words[q]
        ans = rm.generate(mk, vocab, [q] * 16, dev, gen)
        fresh_hits.extend([an.mentions(a, w) for a in ans])
    s2_fresh = rm.pct(fresh_hits)
    s2_in = rounds[0]
    res = dict(
        M2=m2, C1=c1, new_subj=ns, T1=t1,
        S2_in=s2_in, S2_fresh=s2_fresh, S2_ratio=round(100.0 * s2_in / max(1e-6, s2_fresh), 1),
        loops=round(100.0 * loops_n / max(1, tot_ans), 2),
        S1_words=rm.real_words_pct(words_r1),
        S1_fin=rm.pct(fin_r1),
        rounds_60turn=rounds,
        mean_lam_probe=round(float(F.softplus(net.w_age.bias).item()), 3),
    )
    if is_hdt:
        gen60 = torch.Generator(device=dev).manual_seed(9100 + seed)
        got60 = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen60, sil=int(round(60.0 / tm.CHAR_S)))
        res["pause_60s_M2"] = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got60, T_p)])
    return res


def run_turns_age(arm, seed, dev, updates=350, chunk=8, lr0=0.0005):
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    V = vocab.size
    is_hdt = (arm == "Hdt")
    if is_hdt:
        base_ck = WORK / f"timing_turns12_Hdt_s{seed}.pt"
        sv = torch.load(base_ck, map_location=dev, weights_only=False)
        net = HdtAgeNet(V, seed, dev, H=sv.get("H"))
        missing, unexpected = net.load_state_dict(sv["model"], strict=False)
    else:
        base_ck = WORK / f"remember_turns12_H_s{seed}.pt"
        sv = torch.load(base_ck, map_location=dev, weights_only=False)
        net = HAgeNet(V, seed, dev)
        missing, unexpected = net.load_state_dict(sv["model"], strict=False)
    assert set(missing) == {"w_age.weight", "w_age.bias"} and not unexpected

    train_text, _ = split_text(load_text(rm.TEXT))
    recs = rm.parse_records(train_text, vocab)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    rng = np.random.default_rng(7700 + seed)
    t0 = time.perf_counter()
    print(f"[recency {arm} s{seed}] fine-tuning +{updates} upd turns12 from {base_ck.name}", flush=True)
    B = 128
    for u in range(updates):
        lr = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        for g in opt.param_groups:
            g["lr"] = lr
        order = rng.integers(0, len(recs), size=B)
        batch_recs = [recs[i] for i in order]
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        n_chunks = (B + chunk - 1) // chunk
        for i in range(0, B, chunk):
            sub = batch_recs[i:i + chunk]
            x, y, m = rm.make_batch(sub, dev)
            loss = net.seq_loss(x, y, m) / n_chunks
            loss.backward()
            tot_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (u + 1) % 50 == 0 or u + 1 == updates:
            print(f"  upd {u+1:4d}/{updates} bpc={tot_loss:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    ck_out = WORK / f"recency_{arm}_turns12_s{seed}.pt"
    torch.save(dict(model=net.state_dict(), arm=arm, H=net.H, seed=seed), ck_out)
    net.eval()
    res = eval_turn_model(net, vocab, dev, seed, is_hdt=is_hdt)
    res.update(arm=f"{arm}_age", seed=seed, updates=updates, seconds=round(time.perf_counter() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"recency_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[recency {arm} s{seed} DONE] M2={res['M2']}% T1={res['T1']}% S2={res['S2_in']}/{res['S2_fresh']} "
          f"({res['S2_ratio']}%) loops={res['loops']}% 60turn={res['rounds_60turn']} "
          f"p60s={res.get('pause_60s_M2')}", flush=True)
    return res


def selftest():
    print("=== recency.py selftest (CPU) ===", flush=True)
    dev = "cpu"
    V = 32
    torch.manual_seed(1)
    # 1. StreamAgeNet: lambda=0 parity vs StreamNet, and lambda~1 tick vs seq parity across carry boundary
    s_base = sm.StreamNet(V, 1, dev, H=64, lanes="shared")
    s_age = StreamAgeNet(V, 1, dev, H=64, lanes="shared")
    s_age.load_state_dict(s_base.state_dict(), strict=False)
    with torch.no_grad():
        s_age.w_age.bias.fill_(-40.0)  # softplus(-40) == 0
    xh = torch.randint(-1, V, (3, 40))
    xo = torch.where(xh < 0, torch.randint(-1, V, (3, 40)), torch.full_like(xh, -1))
    with torch.no_grad():
        lg0, _, c0 = s_base.seq(xh, xo, s_base.blank(3))
        lg1, _, c1 = s_age.seq(xh, xo, s_age.blank(3))
        d_zero = float((lg0 - lg1).abs().max())
    assert d_zero < 1e-6, f"StreamAgeNet lambda=0 mismatch: {d_zero}"
    # Now non-zero lambda, 2 consecutive windows (carry boundary!) vs tick-by-tick
    with torch.no_grad():
        s_age.w_age.bias.fill_(INIT_BIAS)
        s_age.w_age.weight.normal_(0, 0.2)
    xh2 = torch.randint(-1, V, (3, 30))
    xo2 = torch.where(xh2 < 0, torch.randint(-1, V, (3, 30)), torch.full_like(xh2, -1))
    with torch.no_grad():
        la, _, ca = s_age.seq(xh, xo, s_age.blank(3))
        lb_, _, _ = s_age.seq(xh2, xo2, ca)
        l_seq = torch.cat([la, lb_], 1)
        st = s_age.start(3)
        l_ticks = []
        xh_all = torch.cat([xh, xh2], 1)
        xo_all = torch.cat([xo, xo2], 1)
        for t in range(xh_all.shape[1]):
            st = s_age.tick(st, xh_all[:, t], xo_all[:, t])
            l_ticks.append(st["lg"])
        d_stream = float((l_seq - torch.stack(l_ticks, 1)).abs().max())
    print(f"  [check 1] StreamAgeNet: zero_lam={d_zero:.2e}  carry_tick_vs_seq={d_stream:.2e}", flush=True)
    assert d_stream < 1e-5

    # 2. HdtAgeNet: lambda=0 parity vs HDeltaT, and non-zero char_dt vs seq_loss parity
    hdt0 = tm.HDeltaT(V, 1, dev, H=64)
    hdt1 = HdtAgeNet(V, 1, dev, H=64)
    hdt1.load_state_dict(hdt0.state_dict(), strict=False)
    x = torch.randint(0, V, (3, 36))
    x[:, 5:8] = -1; x[:, 20:24] = -1
    y = torch.randint(0, V, (3, 36))
    m = (x >= 0).float()
    with torch.no_grad():
        hdt1.w_age.bias.fill_(-40.0)
        b0, l0 = hdt0.seq_loss(x, y, m, want_logits=True)
        b1, l1 = hdt1.seq_loss(x, y, m, want_logits=True)
        d_hdt0 = float((l0 - l1).abs().max())
        hdt1.w_age.bias.fill_(INIT_BIAS); hdt1.w_age.weight.normal_(0, 0.2)
        _, l_seq = hdt1.seq_loss(x, y, m, want_logits=True)
        xc, dtl, _, _ = hdt1.compress_batch(x, y, m)
        st = hdt1.start(3)
        l_st = []
        for t in range(xc.shape[1]):
            st = hdt1.char_dt(st, xc[:, t], dtl[:, t])
            l_st.append(st["lg"])
        d_hdt_par = float((l_seq - torch.stack(l_st, 1)).abs().max())
    print(f"  [check 2] HdtAgeNet:    zero_lam={d_hdt0:.2e}  step_vs_seq={d_hdt_par:.2e}", flush=True)
    assert d_hdt0 < 1e-6 and d_hdt_par < 1e-5

    # 3. HAgeNet: step vs seq parity + gradient into w_age
    ha = HAgeNet(V, 1, dev)
    with torch.no_grad():
        ha.w_age.weight.normal_(0, 0.2)
        _, l_seq = ha.seq_loss(x, y, m, want_logits=True)
        st = ha.start(3)
        l_st = []
        for t in range(x.shape[1]):
            st = ha.char(st, x[:, t])
            l_st.append(st["lg"])
        d_h_par = float((l_seq - torch.stack(l_st, 1)).abs().max())
    loss = hdt1.seq_loss(x, y, m)
    loss.backward()
    gn = float(hdt1.w_age.bias.grad.abs().item())
    print(f"  [check 3] HAgeNet:      step_vs_seq={d_h_par:.2e}  w_age_grad={gn:.3e}", flush=True)
    assert d_h_par < 1e-5 and gn > 0
    print("ALL PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run"])
    ap.add_argument("--arm", choices=["stream", "Hdt", "H"], default="stream")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=0)
    ap.add_argument("--gpu-mem-gb", type=float, default=2.0)
    o = ap.parse_args()
    if o.cmd == "selftest":
        selftest()
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.arm == "stream":
        run_stream_age(o.seed, dev, updates=o.updates or 400)
    else:
        run_turns_age(o.arm, o.seed, dev, updates=o.updates or 350)


if __name__ == "__main__":
    main()
