"""Irregular time: the circuit on its own ground (11 December 2026; pass_marks_timing.txt; proposal_timing.md).

Tests whether Circuit E keeps its scores across step rates (1, 4, 8, 16 steps/char), silence skipping (exponentially
doubling dt from 20 ms, <= 12 steps for 60 s), unseen pauses (1, 5, 20, 60 s), and slow typing (20-200 ms gaps),
compared against H (ticking every 20 ms) and H-dt (a fair time-aware GRU that skips silences and receives
log(elapsed_time / 20 ms) on each character).

Usage (from lane_bench/):
  python -I -B -u timing.py selftest
  python -I -B -u timing.py eval_existing [--gpu-mem-gb 2.5]
  python -I -B -u timing.py train_hdt --seed 1 [--gpu-mem-gb 2.0]
  python -I -B -u timing.py eval_hdt --seed 1 [--gpu-mem-gb 2.0]
  python -I -B -u timing.py digest
"""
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
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "timing"
PAUSES_S = (1, 5, 20, 60)
RATES = (1, 4, 8, 16)
CHAR_S = talk.CHAR_S                          # 0.02 s
H_TARGET_PARAMS = 2_019_970                   # H's exact trainable parameter count


# ------------------------------------------------------------------------------------ skip schedule & cost accounting
def skip_dts(duration_s, base_dt=CHAR_S):
    """Steps doubling from base_dt (20, 40, 80 ms, ...), last step cut to fit duration_s."""
    rem = float(duration_s)
    dts = []
    dt = float(base_dt)
    while rem > 1e-12:
        step = min(dt, rem)
        dts.append(step)
        rem -= step
        dt *= 2.0
    return dts


def mul_adds_per_step(kind, V, H_or_N):
    """Approximate multiply-adds per single step for reporting compute cost."""
    if kind == "circuit":
        # GateCircuit.step: 2 midpoint passes, each: s @ W.T -> N * 2*N (up+dn) = 2*N^2 per pass -> 4*N^2 per ODE step
        # Plus copy_read + attend ~ 2 * 256 * 32 per char (negligible vs 4*1024^2 = 4.19M)
        return 4 * H_or_N * H_or_N
    # GRU step: 3 * (in_dim * H + H * H) + H * V + 2 * H * 32
    in_d = V if kind == "H" else (V + 1)
    return 3 * (in_d * H_or_N + H_or_N * H_or_N) + H_or_N * V + 2 * H_or_N * rm.N_NOTE


def count_cost_example(chars_per_sec, silence_s, n_chars_talk, V, N_circ=1024, H_gru=768, H_hdt=768):
    """Exact step and multiply-add count for talking (`n_chars_talk` chars at `chars_per_sec`) and `silence_s` quiet."""
    talk_s = n_chars_talk / chars_per_sec
    sil_ticks = int(round(silence_s / CHAR_S))
    n_skip = len(skip_dts(silence_s))
    return dict(
        H=dict(
            talk_steps=n_chars_talk, talk_steps_per_s=round(n_chars_talk / talk_s, 2),
            talk_madds_per_s=round(n_chars_talk * mul_adds_per_step("H", V, H_gru) / talk_s, 1),
            sil_steps=sil_ticks, sil_steps_per_s=round(sil_ticks / max(1e-9, silence_s), 2),
            sil_madds_per_s=round(sil_ticks * mul_adds_per_step("H", V, H_gru) / max(1e-9, silence_s), 1),
        ),
        H_dt=dict(
            talk_steps=n_chars_talk, talk_steps_per_s=round(n_chars_talk / talk_s, 2),
            talk_madds_per_s=round(n_chars_talk * mul_adds_per_step("H_dt", V, H_hdt) / talk_s, 1),
            sil_steps=0, sil_steps_per_s=0.0, sil_madds_per_s=0.0,
        ),
        circuit_normal=dict(
            talk_steps=4 * n_chars_talk, talk_steps_per_s=round(4 * n_chars_talk / talk_s, 2),
            talk_madds_per_s=round(4 * n_chars_talk * mul_adds_per_step("circuit", V, N_circ) / talk_s, 1),
            sil_steps=4 * sil_ticks, sil_steps_per_s=round(4 * sil_ticks / max(1e-9, silence_s), 2),
            sil_madds_per_s=round(4 * sil_ticks * mul_adds_per_step("circuit", V, N_circ) / max(1e-9, silence_s), 1),
        ),
        circuit_skip=dict(
            talk_steps=4 * n_chars_talk, talk_steps_per_s=round(4 * n_chars_talk / talk_s, 2),
            talk_madds_per_s=round(4 * n_chars_talk * mul_adds_per_step("circuit", V, N_circ) / talk_s, 1),
            sil_steps=n_skip, sil_steps_per_s=round(n_skip / max(1e-9, silence_s), 3),
            sil_madds_per_s=round(n_skip * mul_adds_per_step("circuit", V, N_circ) / max(1e-9, silence_s), 1),
        ),
    )


# ------------------------------------------------------------------------------------ flexible Stepper for E, H, H-dt
class TimingStepper:
    """Stepper supporting variable step rate S_rate (circuit) and silence skipping (circuit & H-dt)."""

    def __init__(self, net, B, dev, temp=an.ANSWER_TEMP, S_rate=4, skip=False):
        self.net, self.B, self.dev, self.temp = net, B, dev, temp
        self.S_rate, self.skip = S_rate, skip
        self.is_circuit = isinstance(net, rm.CircuitNet)
        self.is_hdt = isinstance(net, HDeltaT)
        self.steps_taken = 0
        with torch.no_grad():
            self.P = net.physical()
            self.st = net.start(B)
        self.pending_sil = torch.zeros(B, dtype=torch.long, device=dev)   # for H-dt only

    @torch.no_grad()
    def feed(self, ch, mask=None):
        if self.is_hdt:
            sil = ch < 0
            act = torch.ones(self.B, dtype=torch.bool, device=self.dev) if mask is None else mask
            # Silences take ZERO steps for H-dt: they accumulate into pending_sil
            self.pending_sil = torch.where(act & sil, self.pending_sil + 1, self.pending_sil)
            char_act = act & ~sil
            if bool(char_act.any()):
                dt_log = torch.log((self.pending_sil + 1).float())
                new = self.net.char_dt(self.st, ch.clamp(min=0), dt_log)
                self.st = {k: torch.where(char_act.view(-1, *([1] * (t.dim() - 1))), t, self.st[k])
                           for k, t in new.items()}
                self.pending_sil = torch.where(char_act, torch.zeros_like(self.pending_sil), self.pending_sil)
                self.steps_taken += 1
            return

        S = self.S_rate if self.is_circuit else talk.LM_STEPS
        new = self.net.char(self.st, ch, S, CHAR_S / S, self.P)
        if mask is not None:
            new = {k: torch.where(mask.view(-1, *([1] * (t.dim() - 1))), t, self.st[k]) for k, t in new.items()}
        self.st = new
        self.steps_taken += S if self.is_circuit else 1

    @torch.no_grad()
    def silence(self, n):
        if n <= 0:
            return
        if self.is_hdt:
            self.pending_sil = self.pending_sil + int(n)
            return
        sil_ch = torch.full((self.B,), rm.SIL, dtype=torch.long, device=self.dev)
        if self.is_circuit and self.skip:
            for dt in skip_dts(n * CHAR_S):
                self.st = self.net.char(self.st, sil_ch, 1, dt, self.P)
                self.steps_taken += 1
            return
        for _ in range(n):
            self.feed(sil_ch)

    @torch.no_grad()
    def logits(self):
        return self.net.logits(self.st)

    def probs(self):
        return torch.softmax(self.logits() / self.temp, dim=-1)


# ------------------------------------------------------------------------------------ H-dt (time-aware GRU rival)
def hdt_trainable(V, H):
    return 3 * ((V + 1) * H + H * H + 2 * H) + (H + 1) * V + 2 * (H + 1) * rm.N_NOTE + 2


def matched_hdt_width(V):
    best_h, best_d = 64, 10**9
    for h in range(64, 1024):
        d = abs(hdt_trainable(V, h) - H_TARGET_PARAMS)
        if d < best_d:
            best_h, best_d = h, d
    return best_h


class HDeltaT(nn.Module):
    """Fair time-aware GRU rival: H's network + 1 input line log(elapsed_time / 20 ms). Steps ONLY on characters;
    silences take no step of their own and become elapsed time carried into the next character."""

    def __init__(self, V, seed, dev, H=None):
        super().__init__()
        self.arm, self.V = "Hdt", V
        torch.manual_seed(seed)
        self.H = H or matched_hdt_width(V)
        self.gru = nn.GRU(V + 1, self.H, batch_first=True).to(dev)
        self.out = nn.Linear(self.H, V).to(dev)
        self.wk = nn.Linear(self.H, rm.N_NOTE).to(dev)
        self.wq = nn.Linear(self.H, rm.N_NOTE).to(dev)
        self.log_sharp_copy = nn.Parameter(torch.tensor(math.log(4.0), device=dev))
        self.log_copy_k = nn.Parameter(torch.tensor(math.log(4.0), device=dev))

    def physical(self):
        return None

    def start(self, B, ring=rm.NOTES):
        dev = self.out.weight.device
        return dict(h=torch.zeros(B, self.H, device=dev), lg=torch.zeros(B, self.V, device=dev),
                    keys=torch.zeros(B, ring, rm.N_NOTE, device=dev),
                    valid=torch.zeros(B, ring, dtype=torch.bool, device=dev),
                    nxt=torch.full((B, ring), -1, dtype=torch.long, device=dev),
                    pos=torch.zeros(B, dtype=torch.long, device=dev))

    def char_dt(self, st, ch, dt_log):
        """One character step (never silent!) with elapsed-time feature dt_log = log(elapsed_s / 0.02)."""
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
        cp = rm.copy_read(torch.sigmoid(self.wq(o)), keys, valid, nxt, self.log_sharp_copy.exp(), self.V)
        return dict(h=h[0], lg=self.out(o) + self.log_copy_k.exp() * cp,
                    keys=keys, valid=valid, nxt=nxt, pos=st["pos"] + 1)

    def logits(self, st):
        return st["lg"]

    def compress_batch(self, x, y, m):
        """Strip SIL ticks out of (x, y, m), turning runs of k silences into dt_log = log(k + 1) on the next char!
        Returns compressed (xc, dt_log, yc, mc) of shape (B, Tc)."""
        B, T = x.shape
        dev = x.device
        x_np, y_np, m_np = x.cpu().numpy(), y.cpu().numpy(), m.cpu().numpy()
        rows_x, rows_dt, rows_y, rows_m = [], [], [], []
        for b in range(B):
            cx, cdt, cy, cm = [], [], [], []
            sil_run = 0
            # Note: y[t] is target AFTER x[t]; if x[t] is followed by silences, m[t] was 0 in make_batch
            # EXCEPT wait: in make_batch(ids), when k silences are inserted after '\n':
            #   ids = [..., '\n', SIL, SIL, ..., SIL, 'A', ':']
            #   x   = [..., '\n', SIL, ..., SIL, 'A']
            #   y   = [..., SIL,  SIL, ..., 'A', ':']
            #   m   = [...,  0,    0,  ...,  1,   1 ]
            # Wait!! Notice that in make_batch, the target 'A' sits on the LAST SIL tick!
            # For H-dt, silences take NO step: so right after '\n' (which has target 'A' after the pause? No:
            # the model only learns elapsed time when the NEXT character arrives!).
            # Specifically: after '\n', 'A' arrives with dt_log = log(k+1), and then 'A' predicts ':', ':' predicts ' ', etc.!
            # Check: in practice, we predict each non-silent character from the non-silent character BEFORE it (plus dt),
            # skipping the 'A' prediction across an unknown future silence (since m on '\n' before silence is 0 in make_batch too!).
            # Even cleaner: reconstruct the original non-silent sequence + exact gap BEFORE each non-silent char:
            # at non-silent position i: x[i] is fed with dt_log = log(sil_before_i + 1). Its target is the next non-silent char,
            # with mask = 1 iff there was NO silence between i and the next char (matches make_batch's m where m==0 before silence,
            # EXCEPT wait: right before 'A' after silence, make_batch had m=1 on the last SIL predicting 'A'! For H-dt, 'A' is
            # fed with dt_log=log(k+1) and predicts ':'; the loss on 'A' itself after silence cannot be predicted before knowing
            # when the silence ends, which is the exact same as turn-taking where "A:" is the prompt!).
            for t in range(T):
                if x_np[b, t] < 0:
                    sil_run += 1
                else:
                    cx.append(int(x_np[b, t]))
                    cdt.append(math.log(sil_run + 1.0))
                    cy.append(int(y_np[b, t]))
                    cm.append(float(m_np[b, t]))
                    sil_run = 0
            rows_x.append(cx); rows_dt.append(cdt); rows_y.append(cy); rows_m.append(cm)
        Tc = max(len(r) for r in rows_x)
        xc = np.zeros((B, Tc), dtype=np.int64)
        dt = np.zeros((B, Tc), dtype=np.float32)
        yc = np.zeros((B, Tc), dtype=np.int64)
        mc = np.zeros((B, Tc), dtype=np.float32)
        for b in range(B):
            L = len(rows_x[b])
            xc[b, :L] = rows_x[b]
            dt[b, :L] = rows_dt[b]
            yc[b, :L] = rows_y[b]
            mc[b, :L] = rows_m[b]
        return (torch.from_numpy(xc).to(dev), torch.from_numpy(dt).to(dev),
                torch.from_numpy(yc).to(dev), torch.from_numpy(mc).to(dev))

    def seq_loss(self, x, y, m, S=None, dt=None, ckpt=True, want_logits=False):
        xc, dt_log, yc, mc = self.compress_batch(x, y, m)
        B, Tc = xc.shape
        inp = torch.cat([F.one_hot(xc, self.V).float(), dt_log[..., None]], -1)
        o, _ = self.gru(inp)
        lg = self.out(o)
        # Copy path over compressed (all non-silent) sequence with 256-note ring!
        keys = rm.q8(torch.sigmoid(self.wk(o)))
        q = torch.sigmoid(self.wq(o))
        t_idx = torch.arange(Tc, device=x.device)
        # Note i's next char is i + 1 (arrives at step i + 1), valid for querying at step t >= i + 1 and (t - i) < NOTES
        nxt_ch = torch.cat([xc[:, 1:], torch.full((B, 1), -1, dtype=torch.long, device=x.device)], 1)
        diff = t_idx[None, :, None] - t_idx[None, None, :]     # t - i
        use = (diff >= 1) & (diff < rm.NOTES)                  # (1, Tc, Tc)
        sc = self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, keys - 0.5)
        sc = sc.masked_fill(~use, float("-inf"))
        sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
        w = torch.softmax(sc, -1)[:, :, 1:]
        cp = torch.bmm(w, F.one_hot(nxt_ch.clamp(min=0), self.V).to(w.dtype))
        lg = lg + self.log_copy_k.exp() * cp
        ce = F.cross_entropy(lg.reshape(-1, self.V), yc.reshape(-1), reduction="none").view_as(mc)
        bits = (ce * mc).sum() / (mc.sum().clamp(min=1.0) * rm.LN2)
        return (bits, lg.detach()) if want_logits else bits


# ------------------------------------------------------------------------------------ evaluation suite
@torch.no_grad()
def eval_model_timing(name, net, vocab, dev, seed=1, S_rate=4, skip=False, pauses=PAUSES_S, do_slow=True):
    """Run timing tests (single questions at pauses, follow-ups at pauses, never-seen subjects, slow typing)."""
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    T_pair = [q for q in tests if q["set"] == "new pairing"]
    T_subj = [q for q in tests if q["set"] == "new subject"]
    T_fol = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    mk = lambda B: TimingStepper(net, B, dev, an.ANSWER_TEMP, S_rate=S_rate, skip=skip)  # noqa: E731
    res = dict(name=name, S_rate=S_rate, skip=skip, pauses={}, slow_typing=None)

    for ps in pauses:
        sil = int(round(ps / CHAR_S))
        gen = torch.Generator(device=dev).manual_seed(9100 + seed)
        # 1. Single questions: new pairing
        got_p = rm.generate(mk, vocab, [q["q"] for q in T_pair], dev, gen, sil=sil)
        # 2. Single questions: new subject (sample 128 or all — all is ~200, super fast!)
        got_s = rm.generate(mk, vocab, [q["q"] for q in T_subj], dev, gen, sil=sil)
        # 3. Follow-ups (pause = sil between turn 1 and follow-up!)
        st_f = mk(len(T_fol))
        rm.feed_question(st_f, vocab, [q["other_pattern_q"] for q in T_fol], dev, 0)
        rm.say(st_f, vocab, dev, gen)
        fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_fol]
        rm.next_turn(st_f, vocab, fq, dev, pause=sil)
        a_fol = [a for a, _ in rm.say(st_f, vocab, dev, gen)]

        entry = dict(
            pause_s=ps,
            new_pairing_named_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_p, T_pair)]),
            new_subject_named_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_s, T_subj)]),
            followup_named_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(a_fol, T_fol)]),
            loops_pct=rm.pct([rm.loops(a) for a in got_p]),
            real_words_pct=rm.real_words_pct(got_p),
        )
        res["pauses"][f"{ps}s"] = entry
        print(f"  [{name} S={S_rate} skip={skip}] pause={ps:2d}s: pair={entry['new_pairing_named_pct']:5.2f}% "
              f"new_subj={entry['new_subject_named_pct']:5.2f}% fol={entry['followup_named_pct']:5.2f}% "
              f"loops={entry['loops_pct']:4.1f}% words={entry['real_words_pct']:5.1f}%", flush=True)

    # Slow typing (reported, not marked): 20-200 ms gaps (0..9 silent ticks) between person's chars on new pairing
    if do_slow:
        rng = np.random.default_rng(4242)
        qs = [q["q"] for q in T_pair]
        # Build per-question sequences with random 0..9 silences between each char of "Q: q\n"
        seqs = []
        nl_id = int(vocab.encode("\n")[0])
        for q in qs:
            s_ids = [nl_id]
            for c in vocab.encode("Q: " + q + "\n"):
                s_ids.append(int(c))
                gap = int(rng.integers(0, 10))          # 20 to 200 ms between chars (total interval 1..10 ticks)
                if gap > 0:
                    s_ids.extend([rm.SIL] * gap)
            for c in vocab.encode("A:"):
                s_ids.append(int(c))
            seqs.append(s_ids)
        L = max(len(s) for s in seqs)
        B = len(qs)
        grid = np.full((B, L), rm.SIL, dtype=np.int64)
        first = np.zeros(B, dtype=np.int64)
        for i, s_ids in enumerate(seqs):
            off = L - len(s_ids)
            grid[i, off:] = s_ids
            first[i] = off
        grid_t = torch.from_numpy(grid).to(dev)
        first_t = torch.from_numpy(first).to(dev)
        st = mk(B)
        for j in range(L):
            st.feed(grid_t[:, j], mask=first_t <= j)
        gen = torch.Generator(device=dev).manual_seed(9100 + seed)
        got_slow = [a for a, _ in rm.say(st, vocab, dev, gen)]
        res["slow_typing"] = dict(
            new_pairing_named_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_slow, T_pair)]),
            loops_pct=rm.pct([rm.loops(a) for a in got_slow]),
            real_words_pct=rm.real_words_pct(got_slow),
        )
        print(f"  [{name} S={S_rate} skip={skip}] slow_typing(20-200ms): "
              f"pair={res['slow_typing']['new_pairing_named_pct']:5.2f}% "
              f"loops={res['slow_typing']['loops_pct']:4.1f}% "
              f"words={res['slow_typing']['real_words_pct']:5.1f}%", flush=True)
    return res


def hdt_ckpt(stage, seed):
    return rm.WORK / f"timing_{stage}_Hdt_s{seed}.pt"


def train_hdt(seed, dev, resume_turns12=False):
    """Train H-dt with H's exact recipe: 1,750 upd of turns (lr 0.002, chunk 32), then 350 upd of turns12 (lr 0.0005, chunk 8)."""
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    net = HDeltaT(vocab.size, seed, dev)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"H-dt s{seed}: H={net.H}, {n_train:,} trainable (H target {H_TARGET_PARAMS:,})", flush=True)
    t_all = time.perf_counter()

    stages = [("turns12", "turns12", 2.0, 0.0005, 8)] if resume_turns12 else [
        ("turns", "turns", 10.0, 0.002, 32),
        ("turns12", "turns12", 2.0, 0.0005, 8),
    ]
    if resume_turns12:
        saved = torch.load(hdt_ckpt("turns", seed), map_location=dev, weights_only=False)
        net.load_state_dict(saved["model"])
        print(f"  resumed from {hdt_ckpt('turns', seed).name}", flush=True)

    for stage, data_name, passes, lr0, chunk in stages:
        rm.set_data(data_name)
        tr, held = rm.records(vocab)
        mt, mh = rm.TURNS_SHAPE[data_name]
        runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
        batch = 128
        per_pass = len(tr) // batch
        planned = int(round(passes * per_pass))
        opt = torch.optim.Adam(net.parameters(), lr=lr0)
        t0 = time.perf_counter()
        recent = []
        print(f"  stage {stage}: {planned} updates, lr {lr0}, chunk {chunk}", flush=True)
        for u in range(planned):
            x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(seed, u, batch), None, NL, False))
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
            if (u + 1) % 100 == 0 or u + 1 == planned:
                print(f"  {time.strftime('%H:%M:%S')} {stage} upd {u + 1:4d}/{planned} train={np.mean(recent):.3f} bpc "
                      f"{(time.perf_counter() - t0) / (u + 1):.2f} s/upd", flush=True)
                recent = []
        rm.WORK.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=net.state_dict(), H=net.H, seed=seed, stage=stage, trainable=n_train), hdt_ckpt(stage, seed))
        print(f"  saved {hdt_ckpt(stage, seed).name} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Evaluate right after training!
    net.eval()
    eval_hdt(seed, dev, net=net, vocab=vocab, train_seconds=round(time.perf_counter() - t_all, 1))
    return 0


def eval_hdt(seed, dev, net=None, vocab=None, train_seconds=None):
    rm.set_data("turns12")
    if vocab is None:
        vocab = rm.vocab_of_text()
    if net is None:
        saved = torch.load(hdt_ckpt("turns12", seed), map_location=dev, weights_only=False)
        net = HDeltaT(vocab.size, seed, dev, H=saved["H"])
        net.load_state_dict(saved["model"])
        net.eval()
    # Practised timing (0 s silence) + pauses (1, 5, 20, 60 s) + slow typing
    res = eval_model_timing(f"H_dt_s{seed}", net, vocab, dev, seed=seed, pauses=(0, 1, 5, 20, 60), do_slow=True)
    if train_seconds is not None:
        res["train_seconds"] = train_seconds
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"timing_H_dt_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved timing_H_dt_s{seed}.json\nexit=0", flush=True)
    return 0


# ------------------------------------------------------------------------------------ selftest
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rm.set_data("turns12")
    rm.TAG = "turns12_g_"
    netE, vocab, _ = rm.load("E", 1, dev)
    qs = ["What does a cat eat?", "Where does a tiger live?"]

    # 1. Circuit at 4 steps/char with skipping off equals remember.Stepper exactly
    s_ref = rm.Stepper(netE, 2, dev)
    s_tim = TimingStepper(netE, 2, dev, S_rate=4, skip=False)
    rm.feed_question(s_ref, vocab, qs, dev, 10)
    rm.feed_question(s_tim, vocab, qs, dev, 10)
    d1 = float((s_ref.logits() - s_tim.logits()).abs().max())
    check("circuit at 4 steps/char without skip equals remember.Stepper", d1 < 1e-6, f"(diff {d1:.2e})")

    # 2. With every gate held fixed (a=0), one long step equals many short ones to 1e-9 (64-bit)
    from model.gpu_circuit import GateCircuit
    gc = GateCircuit.dense(16, seed=1, device="cpu")
    with torch.no_grad():
        gc.a.zero_()                                   # gates held fixed
        P = gc.physical(state_dtype=torch.float64)
        v0 = torch.full((4, 16), 0.3, dtype=torch.float64)
        I = torch.zeros_like(v0)
        v_long = gc.step(v0, I, 1.0, P)
        v_short = v0.clone()
        for _ in range(100):
            v_short = gc.step(v_short, I, 0.01, P)
        d2 = float((v_long - v_short).abs().max())
    check("fixed gates: one 1.0 s step equals 100 x 0.01 s steps to 1e-9 (64-bit)", d2 < 1e-9, f"(diff {d2:.2e})")

    # 3. H-dt steps once per character, silences take 0 steps, and seq_loss == char_dt step-by-step
    net_hdt = HDeltaT(vocab.size, 1, dev)
    net_hdt.eval()
    ts = TimingStepper(net_hdt, 2, dev)
    rm.feed_question(ts, vocab, ["Hi!", "Yo!"], dev, 50)   # 50 silent ticks -> 0 steps!
    expected_chars = len("\nQ: Hi!\nA:")
    check("H-dt steps once per char and silences take 0 steps", ts.steps_taken == expected_chars,
          f"(steps {ts.steps_taken} vs expected {expected_chars})")
    # Check seq_loss == char_dt step-by-step with silences
    NL, _ = rm.vocab_ids(vocab)
    recs = [vocab.encode("\nQ: Is a cat big?\nA: Yes, a cat is big.\n\n"),
            vocab.encode("\nQ: Can a duck swim?\nA: Yes, a duck can swim.\n\n")]
    x_np, y_np, m_np = rm.make_batch(recs, np.random.default_rng(7), NL, silences=True)
    xt, yt, mt = (torch.from_numpy(a).to(dev) for a in (x_np, y_np, m_np))
    with torch.no_grad():
        _, lg_seq = net_hdt.seq_loss(xt, yt, mt, want_logits=True)
        xc, dtc, _, _ = net_hdt.compress_batch(xt, yt, mt)
        st_c = net_hdt.start(2)
        d_hdt = 0.0
        for t in range(xc.shape[1]):
            st_c = net_hdt.char_dt(st_c, xc[:, t], dtc[:, t])
            # Only compare where the row actually has a real char (before right-padding zeros)
            for b in range(2):
                real_len = int((xt[b] >= 0).sum())
                if t < real_len:
                    d_hdt = max(d_hdt, float((net_hdt.logits(st_c)[b] - lg_seq[b, t]).abs().max()))
    check("H-dt seq_loss equals char_dt step-by-step with silences", d_hdt < 1e-4, f"(max diff {d_hdt:.2e})")

    # 4. Skip steps count for 60 s <= 12 and exact sum == 60.0
    dts60 = skip_dts(60.0)
    check("skip_dts(60 s) takes <= 12 steps and sums to 60.0 s", len(dts60) <= 12 and abs(sum(dts60) - 60.0) < 1e-9,
          f"({len(dts60)} steps, sum={sum(dts60):.6f})")

    # 5. Cost counter matches hand count on a 3-character + 1 s silence example
    cc = count_cost_example(50.0, 1.0, 3, vocab.size)
    check("cost counter matches hand count on 3-char + 1 s silence",
          cc["H"]["talk_steps"] == 3 and cc["H"]["sil_steps"] == 50
          and cc["H_dt"]["talk_steps"] == 3 and cc["H_dt"]["sil_steps"] == 0
          and cc["circuit_normal"]["talk_steps"] == 12 and cc["circuit_normal"]["sil_steps"] == 200
          and cc["circuit_skip"]["sil_steps"] == len(skip_dts(1.0)),
          f"(skip_1s_steps={cc['circuit_skip']['sil_steps']})")

    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def eval_existing(dev):
    OUT.mkdir(parents=True, exist_ok=True)
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    out = dict(costs_60s=count_cost_example(50.0, 60.0, 50, vocab.size), results={})

    # 1. Circuit E (turns12_g_E_s1): normal (S=4), skip (S=4, skip=True), rates (S=1, 8, 16 at 0s & 1s)
    rm.TAG = "turns12_g_"
    netE, _, _ = rm.load("E", 1, dev)
    print("\n=== Circuit E (turns12_g_E_s1): normal stepping (S=4) ===", flush=True)
    out["results"]["E_s1_normal"] = eval_model_timing("E_s1_normal", netE, vocab, dev, seed=1, S_rate=4, skip=False,
                                                      pauses=(0, 1, 5, 20, 60), do_slow=True)
    print("\n=== Circuit E (turns12_g_E_s1): silence skipping (S=4, skip=True) ===", flush=True)
    out["results"]["E_s1_skip"] = eval_model_timing("E_s1_skip", netE, vocab, dev, seed=1, S_rate=4, skip=True,
                                                    pauses=(1, 5, 20, 60), do_slow=False)
    print("\n=== Circuit E (turns12_g_E_s1): step rates (S=1, 8, 16 at 0s & 1s) ===", flush=True)
    for r in (1, 8, 16):
        out["results"][f"E_s1_rate{r}"] = eval_model_timing(f"E_s1_rate{r}", netE, vocab, dev, seed=1, S_rate=r,
                                                            skip=False, pauses=(0, 1), do_slow=False)

    # 2. H (turns12_H_s1..3): pauses (0, 1, 5, 20, 60 s) + slow typing
    rm.TAG = "turns12_"
    for seed in (1, 2, 3):
        netH, _, _ = rm.load("H", seed, dev)
        print(f"\n=== GRU H (turns12_H_s{seed}): pauses & slow typing ===", flush=True)
        out["results"][f"H_s{seed}"] = eval_model_timing(f"H_s{seed}", netH, vocab, dev, seed=seed,
                                                         pauses=(0, 1, 5, 20, 60), do_slow=True)

    (OUT / "timing_existing_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved timing_existing_eval.json\nexit=0", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "eval_existing", "train_hdt", "eval_hdt"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume-turns12", action="store_true")
    ap.add_argument("--gpu-mem-gb", type=float, default=2.5)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        sys.exit(selftest())
    if o.cmd == "eval_existing":
        sys.exit(eval_existing(dev))
    if o.cmd == "train_hdt":
        sys.exit(train_hdt(o.seed, dev, resume_turns12=o.resume_turns12))
    if o.cmd == "eval_hdt":
        sys.exit(eval_hdt(o.seed, dev))


if __name__ == "__main__":
    main()
