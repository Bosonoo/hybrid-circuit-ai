"""Notebook scale (N2) and paged map (N3 Part 1) eval-only tests (11 December 2026).
Pass marks and predictions: pass_marks_write_and_seal.txt Part 2 (proposal_write_and_seal.md).

Evaluates existing trained networks (turns12_H_s1..3 and turns12_g_E_s1) with NO retraining:
  - Plain 256-note ring (baseline)
  - N2: Flat 4,096-note ring (start(B, ring=4096))
  - N3 Part 1: Paged notebook (up to 65,536 notes in pages of 256, mean summary key, top-2 pages fetched + live
    256 ring = 768 notes), tested with both the map and an oracle, at fetch delays of 1, 5, and 25 characters.
  - Tests:
      1. Usual-distance single-question naming (M2) & immediate follow-ups (T1, k=0)
      2. 60-turn unbroken session (SESSION * 5, 16 takes) for crowding (marks B2 & P4)
      3. Recall-at-distance: never-seen subject (test.json "new subject", cat in FOLLOW), then k other-category
         real Q&A turns (k = 0, 1, 4, 16, 40, 100, 200), then the category-specific follow-up question.

Usage (from lane_bench/):
  python -I -B -u notebook_tests.py selftest
  python -I -B -u notebook_tests.py eval [--gpu-mem-gb 3.0]
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import answer_analysis as aa  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "write_and_seal"
PAGE_SIZE = 256
MAX_PAGES = 256          # 65,536 notes max
TOP_K = 2


# ------------------------------------------------------------------------------------ paged / wide stepper
class NotebookStepper:
    """Drop-in replacement for remember.Stepper supporting:
      mode = 'ring'  : plain ring of size `ring` (256 or 4096)
      mode = 'paged' : live 256-note ring + archived pages of 256 notes, fetching top-2 pages by mean summary key
                       (or oracle including `target_page`) with a fetch delay of `delay` characters.
    Imports remember.py unchanged; never fetches future pages.
    """

    def __init__(self, net, B, dev, temp=an.ANSWER_TEMP, mode="ring", ring=rm.NOTES,
                 delay=1, oracle=False, n_fetch=TOP_K, target_page=None):
        self.net, self.B, self.dev, self.temp = net, B, dev, temp
        self.mode, self.ring, self.delay, self.oracle, self.n_fetch = mode, ring, delay, oracle, n_fetch
        self.target_page = target_page                  # (B,) int tensor or int, page holding target subject
        self.is_circuit = isinstance(net, rm.CircuitNet)
        with torch.no_grad():
            self.P = net.physical()
            self.st = net.start(B, ring=PAGE_SIZE if mode == "paged" else ring)
        # Pre-allocated external page store for paged mode (avoids O(P) torch.stack per char!)
        self.page_keys = torch.zeros(B, MAX_PAGES, PAGE_SIZE, rm.N_NOTE, device=dev) if mode == "paged" else None
        self.page_vals = torch.zeros(B, MAX_PAGES, PAGE_SIZE, rm.N_NOTE, device=dev) if (mode == "paged" and self.is_circuit) else None
        self.page_nxt = torch.full((B, MAX_PAGES, PAGE_SIZE), -1, dtype=torch.long, device=dev) if mode == "paged" else None
        self.page_sum = torch.zeros(B, MAX_PAGES, rm.N_NOTE, device=dev) if mode == "paged" else None
        self.n_pages = 0
        # Active page buffer while filling current page
        self.cur_keys = torch.zeros(B, PAGE_SIZE, rm.N_NOTE, device=dev) if mode == "paged" else None
        self.cur_vals = torch.zeros(B, PAGE_SIZE, rm.N_NOTE, device=dev) if (mode == "paged" and self.is_circuit) else None
        self.cur_nxt = torch.full((B, PAGE_SIZE), -1, dtype=torch.long, device=dev) if mode == "paged" else None
        self._rows_all = torch.arange(B, device=dev)
        self.queue = collections.deque()                # pending fetched page index tensors (B, k)
        self.arrived = None                             # currently arrived page indices (B, k) or None
        self.last_match_strength = torch.zeros(B, device=dev)
        self.last_fetched = None
        self.last_attn_older256 = torch.zeros(B, device=dev)
        self.track_attn = False                         # set True only when measuring older256_attn
        self.need_logits = True                         # set False on filler feeds (skips unused copy_read & copies)
        self.max_fetched_page = -1

    def clone_branch(self, extra_pages=2):
        """Exact independent snapshot for branching recall-at-distance evaluation at a given k."""
        br = object.__new__(NotebookStepper)
        br.net, br.B, br.dev, br.temp = self.net, self.B, self.dev, self.temp
        br.mode, br.ring, br.delay, br.oracle, br.n_fetch = self.mode, self.ring, self.delay, self.oracle, self.n_fetch
        br.target_page = self.target_page.clone() if isinstance(self.target_page, torch.Tensor) else self.target_page
        br.is_circuit = self.is_circuit
        br.P = self.P
        br.st = {k: v.clone() for k, v in self.st.items()}
        br.n_pages = self.n_pages
        br._rows_all = self._rows_all
        if self.mode == "paged":
            cap = min(MAX_PAGES, self.n_pages + extra_pages)
            br.page_keys = torch.zeros(self.B, cap, PAGE_SIZE, rm.N_NOTE, device=self.dev)
            br.page_nxt = torch.full((self.B, cap, PAGE_SIZE), -1, dtype=torch.long, device=self.dev)
            br.page_sum = torch.zeros(self.B, cap, rm.N_NOTE, device=self.dev)
            br.page_vals = torch.zeros(self.B, cap, PAGE_SIZE, rm.N_NOTE, device=self.dev) if self.is_circuit else None
            if self.n_pages > 0:
                br.page_keys[:, :self.n_pages].copy_(self.page_keys[:, :self.n_pages])
                br.page_nxt[:, :self.n_pages].copy_(self.page_nxt[:, :self.n_pages])
                br.page_sum[:, :self.n_pages].copy_(self.page_sum[:, :self.n_pages])
                if self.is_circuit:
                    br.page_vals[:, :self.n_pages].copy_(self.page_vals[:, :self.n_pages])
            br.cur_keys = self.cur_keys.clone()
            br.cur_vals = self.cur_vals.clone() if self.is_circuit else None
            br.cur_nxt = self.cur_nxt.clone()
        else:
            br.page_keys = br.page_vals = br.page_nxt = br.page_sum = None
            br.cur_keys = br.cur_vals = br.cur_nxt = None
        br.queue = collections.deque(t.clone() if t is not None else None for t in self.queue)
        br.arrived = self.arrived.clone() if self.arrived is not None else None
        br.last_match_strength = self.last_match_strength.clone()
        br.last_fetched = self.last_fetched.clone() if self.last_fetched is not None else None
        br.last_attn_older256 = self.last_attn_older256.clone()
        br.track_attn = self.track_attn
        br.need_logits = True
        br.max_fetched_page = self.max_fetched_page
        return br

    def _query_vec(self, st):
        if self.is_circuit:
            return st["v"][:, self.net.cqry]
        return torch.sigmoid(self.net.wq(st["h"]))

    @torch.no_grad()
    def _select_pages(self, q):
        """Select up to n_fetch archived pages (< self.n_pages). Returns (idx (B, k), best_score (B,))."""
        npages = self.n_pages
        if npages == 0 or self.n_fetch == 0:
            return None, torch.zeros(self.B, device=self.dev)
        sc = torch.einsum("bd,bpd->bp", q - 0.5, self.page_sum[:, :npages] - 0.5)
        best_sc = sc.max(dim=1).values
        k = min(self.n_fetch, npages)
        top = sc.topk(k, dim=1).indices
        if self.oracle and self.target_page is not None:
            tp = self.target_page
            if isinstance(tp, int):
                tp = torch.full((self.B,), tp, dtype=torch.long, device=self.dev)
            valid_tp = (tp >= 0) & (tp < npages)
            already = (top == tp[:, None]).any(dim=1)
            need = valid_tp & ~already
            if bool(need.any()):
                top = top.clone()
                top[need, -1] = tp[need]
        assert int(top.max()) < npages, "fetched page from future!"
        self.max_fetched_page = max(self.max_fetched_page, int(top.max()))
        return top, best_sc

    @torch.no_grad()
    def _gather_pages(self, idx):
        """Gather keys (and vals for E), nxt for page indices (B, k) -> (B, k*PAGE_SIZE, ...)."""
        B, k = idx.shape
        npages = self.n_pages
        ek = idx[:, :, None, None].expand(B, k, PAGE_SIZE, rm.N_NOTE)
        en = idx[:, :, None].expand(B, k, PAGE_SIZE)
        gk = self.page_keys[:, :npages].gather(1, ek).reshape(B, k * PAGE_SIZE, rm.N_NOTE)
        gn = self.page_nxt[:, :npages].gather(1, en).reshape(B, k * PAGE_SIZE)
        gv = self.page_vals[:, :npages].gather(1, ek).reshape(B, k * PAGE_SIZE, rm.N_NOTE) if self.is_circuit else None
        return gk, gv, gn

    @torch.no_grad()
    def _inplace_ring_step(self, ch, mask, S, dt):
        """Exact in-place ring step skipping unused copy_read during teacher-forced filler feeds (no 33 MB alloc/char!)."""
        st = self.st
        B = self.B
        sil = ch < 0
        act = torch.ones(B, dtype=torch.bool, device=self.dev) if mask is None else mask
        wrote = act & ~sil
        ring = st["keys"].shape[1]
        if self.is_circuit:
            v = st["v"]
            I = torch.nn.functional.one_hot(ch.clamp(min=0), rm.NODES).to(v.dtype) * (
                self.net.k_in() * (~sil).to(v.dtype))[:, None]
            n_act = min(ring, int(st["pos"].max()))
            if n_act > 0:
                lane_k = (rm.K_MAX * torch.sigmoid(self.net.lane_gain)).float()
                rec = rm.attend(v[:, self.net.qry], st["keys"][:, :n_act], st["vals"][:, :n_act],
                                st["valid"][:, :n_act], self.net.log_sharp.exp().float())
                I = I.index_add(1, self.net.lanes, rec * lane_k)
            if bool(wrote.any()):
                r_w = self._rows_all[wrote]
                p_prev = st["pos"][r_w] - 1
                ok_p = p_prev >= 0
                if bool(ok_p.any()):
                    rp = r_w[ok_p]
                    lp = p_prev[ok_p] % ring
                    need = st["nxt"][rp, lp] < 0
                    if bool(need.any()):
                        st["nxt"][rp[need], lp[need]] = ch[rp[need]]
            v_new = self.net._run(v, I, S, dt, self.P)
            if mask is not None:
                st["v"] = torch.where(act[:, None], v_new, v)
            else:
                st["v"] = v_new
            if bool(wrote.any()):
                r_w = self._rows_all[wrote]
                idx = st["pos"][r_w] % ring
                st["keys"][r_w, idx] = rm.q8(st["v"][r_w][:, self.net.key])
                st["vals"][r_w, idx] = rm.q8(st["v"][r_w][:, self.net.val])
                st["valid"][r_w, idx] = True
                st["nxt"][r_w, idx] = -1
                st["pos"][r_w] += 1
        else:
            o, h_new = self.net.m.gru(self.net._inp(ch)[:, None], st["h"][None].contiguous())
            o = o[:, 0]
            h_new = h_new[0]
            if mask is not None:
                st["h"] = torch.where(act[:, None], h_new, st["h"])
            else:
                st["h"] = h_new
            if bool(wrote.any()):
                r_w = self._rows_all[wrote]
                p_prev = st["pos"][r_w] - 1
                ok_p = p_prev >= 0
                if bool(ok_p.any()):
                    rp = r_w[ok_p]
                    lp = p_prev[ok_p] % ring
                    need = st["nxt"][rp, lp] < 0
                    if bool(need.any()):
                        st["nxt"][rp[need], lp[need]] = ch[rp[need]]
                idx = st["pos"][r_w] % ring
                st["keys"][r_w, idx] = rm.q8(torch.sigmoid(self.net.wk(o[r_w])))
                st["valid"][r_w, idx] = True
                st["nxt"][r_w, idx] = -1
                st["pos"][r_w] += 1

    @torch.no_grad()
    def feed(self, ch, mask=None):
        S = talk.LM_STEPS
        dt = talk.CHAR_S / S
        if self.mode == "ring":
            if not self.need_logits:
                self._inplace_ring_step(ch, mask, S, dt)
                return
            new = self.net.char(self.st, ch, S, dt, self.P)
            if mask is not None:
                new = {k: torch.where(mask.view(-1, *([1] * (t.dim() - 1))), t, self.st[k]) for k, t in new.items()}
            self.st = new
            if self.track_attn and self.ring > PAGE_SIZE:
                q = self._query_vec(self.st)
                sharp = self.net.log_sharp_copy.exp().float() if self.is_circuit else self.net.log_sharp_copy.exp()
                use = self.st["valid"] & (self.st["nxt"] >= 0)
                sc = sharp * torch.einsum("bd,bmd->bm", q - 0.5, self.st["keys"] - 0.5)
                sc = sc.masked_fill(~use, float("-inf"))
                sc = torch.cat([torch.zeros_like(sc[:, :1]), sc], 1)
                w = torch.softmax(sc, -1)[:, 1:]
                slot_idx = torch.arange(self.ring, device=self.dev)[None, :]
                age = (self.st["pos"][:, None] - 1 - slot_idx) % self.ring
                older = use & (age >= PAGE_SIZE) & (self.st["pos"][:, None] > PAGE_SIZE)
                self.last_attn_older256 = (w * older.float()).sum(1)
            return

        # Paged mode:
        st = self.st
        B = self.B
        sil = ch < 0
        if len(self.queue) >= self.delay:
            self.arrived = self.queue.popleft()
        else:
            self.arrived = None

        # Fast path for H during filler feeds: fetched pages ONLY affect copy_read/lg, never h or keys!
        if (not self.need_logits) and (not self.is_circuit):
            old_pos = st["pos"].clone()
            self._inplace_ring_step(ch, mask, S, dt)
            new = self.st
            pos_before = old_pos
        elif self.arrived is None or self.n_fetch == 0:
            pos_before = st["pos"]
            new = self.net.char(st, ch, S, dt, self.P)
        else:
            pos_before = st["pos"]
            gk, gv, gn = self._gather_pages(self.arrived)
            gvalid = torch.ones_like(gn, dtype=torch.bool)
            if self.is_circuit:
                # Re-implement E's single char step with live ring + fetched pages (identical equations!)
                v = st["v"]
                I = torch.nn.functional.one_hot(ch.clamp(min=0), rm.NODES).to(v.dtype) * (
                    self.net.k_in() * (~sil).to(v.dtype))[:, None]
                new = dict(st)
                lane_k = (rm.K_MAX * torch.sigmoid(self.net.lane_gain)).float()
                comb_k = torch.cat([st["keys"], gk], 1)
                comb_v = torch.cat([st["vals"], gv], 1)
                comb_val = torch.cat([st["valid"], gvalid], 1)
                rec = rm.attend(v[:, self.net.qry], comb_k, comb_v, comb_val, self.net.log_sharp.exp().float())
                I = I.index_add(1, self.net.lanes, rec * lane_k)
                ring = st["keys"].shape[1]
                last = ((st["pos"] - 1) % ring)[:, None]
                fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
                new["nxt"] = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch.clamp(min=0)[:, None]), st["nxt"])
                v = self.net._run(v, I, S, dt, self.P)
                new["v"] = v
                w = ~sil
                idx = (st["pos"] % ring)[:, None, None].expand(B, 1, rm.N_NOTE)
                keys = st["keys"].scatter(1, idx, rm.q8(v[:, self.net.key])[:, None])
                vals = st["vals"].scatter(1, idx, rm.q8(v[:, self.net.val])[:, None])
                valid = st["valid"].scatter(1, idx[:, :, 0], torch.ones_like(idx[:, :, 0], dtype=torch.bool))
                new.update(keys=torch.where(w[:, None, None], keys, st["keys"]),
                           vals=torch.where(w[:, None, None], vals, st["vals"]),
                           valid=torch.where(w[:, None], valid, st["valid"]),
                           pos=st["pos"] + w.long())
                nxt = new["nxt"].scatter(1, idx[:, :, 0], torch.full_like(idx[:, :, 0], -1))
                new["nxt"] = torch.where(w[:, None], nxt, new["nxt"])
                comb_k2 = torch.cat([new["keys"], gk], 1)
                comb_val2 = torch.cat([new["valid"], gvalid], 1)
                comb_nxt2 = torch.cat([new["nxt"], gn], 1)
                new["copy"] = rm.copy_read(v[:, self.net.cqry], comb_k2, comb_val2, comb_nxt2,
                                           self.net.log_sharp_copy.exp().float(), self.net.V)
            else:
                # H (GRUNet)
                o, h = self.net.m.gru(self.net._inp(ch)[:, None], st["h"][None].contiguous())
                o = o[:, 0]
                new = dict(st, h=h[0], lg=self.net.m.out(o))
                ring = st["keys"].shape[1]
                last = ((st["pos"] - 1) % ring)[:, None]
                fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
                nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch.clamp(min=0)[:, None]), st["nxt"])
                w = ~sil
                idx = (st["pos"] % ring)[:, None]
                keys = st["keys"].scatter(1, idx[:, :, None].expand(B, 1, rm.N_NOTE),
                                          rm.q8(torch.sigmoid(self.net.wk(o)))[:, None])
                keys = torch.where(w[:, None, None], keys, st["keys"])
                valid = torch.where(w[:, None], st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool)),
                                    st["valid"])
                nxt = torch.where(w[:, None], nxt.scatter(1, idx, torch.full_like(idx, -1)), nxt)
                comb_k2 = torch.cat([keys, gk], 1)
                comb_val2 = torch.cat([valid, gvalid], 1)
                comb_nxt2 = torch.cat([nxt, gn], 1)
                cp = rm.copy_read(torch.sigmoid(self.net.wq(o)), comb_k2, comb_val2, comb_nxt2,
                                  self.net.log_sharp_copy.exp(), self.net.V)
                new.update(keys=keys, valid=valid, nxt=nxt, pos=st["pos"] + w.long(),
                           lg=new["lg"] + self.net.log_copy_k.exp() * cp)

        if mask is not None and not ((not self.need_logits) and (not self.is_circuit)):
            new = {k: torch.where(mask.view(-1, *([1] * (t.dim() - 1))), t, st[k]) for k, t in new.items()}

        # 2. Vectorized chronological archiving into completed pages of 256 notes
        wrote = (~sil) if mask is None else ((~sil) & mask)
        if bool(wrote.any()):
            prev_p = pos_before - 1
            has_prev = wrote & (prev_p >= 0)
            if bool(has_prev.any()):
                p_page = prev_p // PAGE_SIZE
                p_off = prev_p % PAGE_SIZE
                in_cur_prev = has_prev & (p_page == self.n_pages)
                if bool(in_cur_prev.any()):
                    r_i = self._rows_all[in_cur_prev]
                    o_i = p_off[in_cur_prev]
                    need = self.cur_nxt[r_i, o_i] < 0
                    if bool(need.any()):
                        self.cur_nxt[r_i[need], o_i[need]] = ch[r_i[need]]
                if self.n_pages > 0:
                    in_last_prev = has_prev & (p_page == self.n_pages - 1) & (p_off == PAGE_SIZE - 1)
                    if bool(in_last_prev.any()):
                        r_i = self._rows_all[in_last_prev]
                        need = self.page_nxt[r_i, self.n_pages - 1, PAGE_SIZE - 1] < 0
                        if bool(need.any()):
                            self.page_nxt[r_i[need], self.n_pages - 1, PAGE_SIZE - 1] = ch[r_i[need]]
            cur_page = self.n_pages
            in_cur = wrote & ((pos_before // PAGE_SIZE) == cur_page)
            if bool(in_cur.any()):
                rows_i = self._rows_all[in_cur]
                offs = pos_before[rows_i] % PAGE_SIZE
                self.cur_keys[rows_i, offs] = new["keys"][rows_i, offs]
                if self.is_circuit:
                    self.cur_vals[rows_i, offs] = new["vals"][rows_i, offs]
                self.cur_nxt[rows_i, offs] = -1
            if int(new["pos"].min()) >= (cur_page + 1) * PAGE_SIZE and self.n_pages < self.page_keys.shape[1]:
                self.page_keys[:, self.n_pages].copy_(self.cur_keys)
                self.page_nxt[:, self.n_pages].copy_(self.cur_nxt)
                if self.is_circuit:
                    self.page_vals[:, self.n_pages].copy_(self.cur_vals)
                self.page_sum[:, self.n_pages].copy_(self.cur_keys.mean(dim=1))
                self.n_pages += 1
                self.cur_keys.zero_()
                if self.is_circuit:
                    self.cur_vals.zero_()
                self.cur_nxt.fill_(-1)
                next_page = self.n_pages
                overflow = wrote & ((pos_before // PAGE_SIZE) == next_page)
                if bool(overflow.any()):
                    rows_o = self._rows_all[overflow]
                    offs_o = pos_before[rows_o] % PAGE_SIZE
                    self.cur_keys[rows_o, offs_o] = new["keys"][rows_o, offs_o]
                    if self.is_circuit:
                        self.cur_vals[rows_o, offs_o] = new["vals"][rows_o, offs_o]
                    self.cur_nxt[rows_o, offs_o] = -1

        self.st = new

        # 3. Query the page map at the end of this character and enqueue fetched pages for `delay` chars later
        if not bool(sil.all()):
            q_now = self._query_vec(self.st)
            top, best_sc = self._select_pages(q_now)
            self.last_match_strength = best_sc
            self.last_fetched = top
            self.queue.append(top)

    def silence(self, n):
        for _ in range(n):
            self.feed(torch.full((self.B,), rm.SIL, dtype=torch.long, device=self.dev))

    @torch.no_grad()
    def logits(self):
        return self.net.logits(self.st)

    def probs(self):
        return torch.softmax(self.logits() / self.temp, dim=-1)


# ------------------------------------------------------------------------------------ recall-at-distance & tests
def build_recall_cases(n_cases=64):
    """Build n_cases recall-at-distance items using held-out 'new subject' questions (cat in FOLLOW) and real
    practice Q&A turns from OTHER categories as fillers."""
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    cand = [q for q in tests if q["set"] == "new subject" and q.get("cat") in tn.FOLLOW]
    # Spread evenly across available held-out subjects/categories
    rng = np.random.default_rng(2026)
    idx = rng.permutation(len(cand))[:min(n_cases, len(cand))]
    items = [cand[int(i)] for i in sorted(idx)]

    # Load practice Q&A records grouped by category (exclude held-out words)
    import converse as cv
    practice, _, _, _, _ = cv.questions()
    meta = {q["q"]: q for q in practice}
    train_text, _ = split_text(load_text(rm.TEXT))
    by_cat = collections.defaultdict(list)
    for m in aa.REC.finditer(train_text):
        q, a = m.group(1), m.group(2)
        mt = meta.get(q)
        if mt and len(f"Q: {q}\nA: {a}\n\n") <= 120:
            by_cat[mt["cat"]].append((q, a))
    # Build filler pool per excluded category
    fillers = {}
    for cat in tn.FOLLOW:
        pool = []
        for c2, recs in by_cat.items():
            if c2 != cat:
                pool.extend(recs)
        perm = rng.permutation(len(pool))
        fillers[cat] = [pool[int(j)] for j in perm[:250]]
    return items, fillers


@torch.no_grad()
def build_gru_prefix_cache(net, vocab, dev, items, fillers, ks, seed=1):
    """Exact single-pass batched cuDNN prefix runner for H (GRUNet), where h & written keys never depend on copy_read!
    Produces exact snapshots at every k in ks for plain_256, flat_4096, and paged (d1/d5/d25, map/oracle)."""
    B = len(items)
    ks_sorted = sorted(set(ks))
    max_k = max(ks_sorted)
    nl_id = int(vocab.encode("\n")[0])
    gen0 = torch.Generator(device=dev).manual_seed(7700 + seed)

    # Turn 0: run via normal NotebookStepper (<=120 chars, identical across all ring/paged modes)
    st0 = NotebookStepper(net, B, dev, an.ANSWER_TEMP, mode="ring", ring=PAGE_SIZE)
    first_qs = [it["other_pattern_q"] for it in items]
    rm.feed_question(st0, vocab, first_qs, dev, 0)
    a0 = rm.say(st0, vocab, dev, gen0)
    t0_named = rm.pct([an.mentions(a, it["words"]) for (a, _), it in zip(a0, items)])

    # Pre-allocate full chronological note history (max ~22,000 notes)
    cap = 22000
    H_keys = torch.zeros(B, cap, rm.N_NOTE, device=dev)
    H_nxt = torch.full((B, cap), -1, dtype=torch.long, device=dev)
    pos = st0.st["pos"].clone()                                # (B,)
    h = st0.st["h"].clone()                                    # (B, H)
    for b in range(B):
        p = int(pos[b])
        H_keys[b, :p].copy_(st0.st["keys"][b, :p])
        H_nxt[b, :p].copy_(st0.st["nxt"][b, :p])
    # Track last 30 non-silent query vectors per row for exact paged delay-queue seeding (delay <= 25)
    q_tail = collections.deque(maxlen=30)
    q_tail.append(torch.sigmoid(net.wq(h)))

    snaps = {}
    if 0 in ks_sorted:
        snaps[0] = dict(h=h.clone(), pos=pos.clone(), q_tail=[q.clone() for q in q_tail])

    # Run all 200 filler turns with batched cuDNN GRU (1 call per turn instead of ~100 calls!)
    sil_vec = torch.full((B, 10), rm.SIL, dtype=torch.long, device=dev)
    nl_vec = torch.full((B, 1), nl_id, dtype=torch.long, device=dev)
    for j in range(1, max_k + 1):
        seqs = []
        for it in items:
            fq, fa = fillers[it["cat"]][(j - 1) % len(fillers[it["cat"]])]
            seqs.append(vocab.encode(f"Q: {fq}\nA: {fa}\n"))
        lens = [len(s) for s in seqs]
        Lmax = max(lens)
        # Full turn sequence per row: [NL, SIL*10, seq..., pad(SIL)]
        full_L = 1 + 10 + Lmax
        ch_mat = torch.full((B, full_L), rm.SIL, dtype=torch.long, device=dev)
        ch_mat[:, 0] = nl_id
        for b, s in enumerate(seqs):
            ch_mat[b, 11:11 + len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        # Batched one-hot input (SIL -> zero vector, matching GRUNet._inp!)
        sil_m = ch_mat < 0
        inp = torch.nn.functional.one_hot(ch_mat.clamp(min=0), net.V).float() * (~sil_m).float().unsqueeze(-1)
        o_seq, _ = net.m.gru(inp, h[None].contiguous())        # (B, full_L, H)
        # Row-specific true end state (rm.feed_lines freezes masked rows at their end, never stepping trailing pad!)
        end_idx = torch.tensor([11 + l - 1 for l in lens], dtype=torch.long, device=dev)
        rows = torch.arange(B, device=dev)
        h = o_seq[rows, end_idx]                               # (B, H)
        # Compute all keys & queries for this turn in one GEMM
        k_seq = rm.q8(torch.sigmoid(net.wk(o_seq)))            # (B, full_L, 32)
        # Update chronological note history per row (NL at idx 0 + seq chars at 11..11+l-1)
        for b, l in enumerate(lens):
            p = int(pos[b])
            # 1) NL char fills prev note's nxt and writes note at p
            if p > 0 and H_nxt[b, p - 1] < 0:
                H_nxt[b, p - 1] = nl_id
            H_keys[b, p] = k_seq[b, 0]
            H_nxt[b, p] = -1
            p += 1
            # 2) Non-silent chars of turn (indices 11..11+l-1)
            # First char fills NL's nxt
            ch_b = ch_mat[b, 11:11 + l]
            H_nxt[b, p - 1] = ch_b[0]
            H_keys[b, p:p + l] = k_seq[b, 11:11 + l]
            if l > 1:
                H_nxt[b, p:p + l - 1] = ch_b[1:]
            H_nxt[b, p + l - 1] = -1
            pos[b] = p + l
        if j in ks_sorted:
            # Capture last 30 query vectors (at the last 30 non-silent chars across rows — exact for delay <= 25)
            # For each offset d from end (1..30), pick index (11 + l - d) per row (clamped >= 11)
            q_list = []
            for back in range(30, 0, -1):
                q_idx = torch.tensor([max(11, 11 + l - back) for l in lens], dtype=torch.long, device=dev)
                q_list.append(torch.sigmoid(net.wq(o_seq[rows, q_idx])))
            snaps[j] = dict(h=h.clone(), pos=pos.clone(), q_tail=q_list)
    return dict(t0_named=t0_named, H_keys=H_keys, H_nxt=H_nxt, snaps=snaps)


@torch.no_grad()
def eval_recall_from_gru_cache(net, vocab, dev, items, cache, ks, mode="ring", ring=rm.NOTES,
                               delay=1, oracle=False, n_fetch=TOP_K, seed=1):
    """Evaluate any ring/paged condition on H from the exact precomputed GRU history cache (takes seconds!)."""
    B = len(items)
    nl_id = int(vocab.encode("\n")[0])
    fq_list = [tn.FOLLOW[it["cat"]][it["pattern"]] for it in items]
    H_keys, H_nxt, t0_named = cache["H_keys"], cache["H_nxt"], cache["t0_named"]
    results = {}

    for k_val in sorted(set(ks)):
        snap = cache["snaps"][k_val]
        pos = snap["pos"]
        br = NotebookStepper(net, B, dev, an.ANSWER_TEMP, mode=mode, ring=ring, delay=delay,
                             oracle=oracle, n_fetch=n_fetch, target_page=0)
        br.st["h"].copy_(snap["h"])
        br.st["pos"].copy_(pos)
        br.target_page = torch.zeros(B, dtype=torch.long, device=dev)
        r_sz = PAGE_SIZE if mode == "paged" else ring
        for b in range(B):
            p = int(pos[b])
            if p <= r_sz:
                br.st["keys"][b, :p].copy_(H_keys[b, :p])
                br.st["nxt"][b, :p].copy_(H_nxt[b, :p])
                br.st["valid"][b, :p] = True
            else:
                start_p = p - r_sz
                slots = torch.arange(start_p, p, device=dev) % r_sz
                br.st["keys"][b, slots] = H_keys[b, start_p:p]
                br.st["nxt"][b, slots] = H_nxt[b, start_p:p]
                br.st["valid"][b, :] = True
        if mode == "paged":
            npages = min(MAX_PAGES, int(pos.min()) // PAGE_SIZE)
            br.n_pages = npages
            if npages > 0:
                pk = H_keys[:, :npages * PAGE_SIZE].view(B, npages, PAGE_SIZE, rm.N_NOTE)
                pn = H_nxt[:, :npages * PAGE_SIZE].view(B, npages, PAGE_SIZE)
                br.page_keys[:, :npages].copy_(pk)
                br.page_nxt[:, :npages].copy_(pn)
                br.page_sum[:, :npages].copy_(pk.mean(dim=2))
            for b in range(B):
                p = int(pos[b])
                base = npages * PAGE_SIZE
                rem = min(PAGE_SIZE, max(0, p - base))
                if rem > 0:
                    br.cur_keys[b, :rem].copy_(H_keys[b, base:base + rem])
                    br.cur_nxt[b, :rem].copy_(H_nxt[b, base:base + rem])
            # Seed delay queue with the last `delay` queries before turn k ended
            if npages > 0:
                for q_vec in snap["q_tail"][-delay:]:
                    top, best_sc = br._select_pages(q_vec)
                    br.last_match_strength = best_sc
                    br.last_fetched = top
                    br.queue.append(top)

        gen = torch.Generator(device=dev).manual_seed(7700 + seed * 1000 + k_val)
        rm.next_turn(br, vocab, fq_list, dev, pause=50)
        hit_before = []
        strength_before = br.last_match_strength.cpu().numpy().copy()
        if mode == "paged" and br.last_fetched is not None:
            hit_before = (br.last_fetched == 0).any(dim=1).cpu().numpy().tolist()

        br.track_attn = (mode == "ring" and ring > PAGE_SIZE)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        out_ch = torch.full((B, an.ANSWER_CHARS), nl_id, dtype=torch.long, device=dev)
        map_hits_ans = np.zeros(B, dtype=np.float64)
        map_steps_ans = np.zeros(B, dtype=np.float64)
        older_attn_ans = np.zeros(B, dtype=np.float64)
        for step_j in range(an.ANSWER_CHARS):
            ch = torch.multinomial(br.probs(), 1, generator=gen)[:, 0]
            ch = torch.where(done, torch.full_like(ch, nl_id), ch)
            out_ch[:, step_j] = ch
            act_np = (~done).cpu().numpy()
            if step_j < 25:
                if mode == "paged" and br.arrived is not None:
                    h_now = (br.arrived == 0).any(dim=1).cpu().numpy()
                    map_hits_ans += h_now * act_np
                    map_steps_ans += act_np
                elif mode == "ring" and ring > PAGE_SIZE:
                    older_attn_ans += br.last_attn_older256.cpu().numpy() * act_np
                    map_steps_ans += act_np
            br.feed(ch, ~done)
            done = done | (ch == nl_id)
            if bool(done.all()):
                break
        ans = [vocab.decode(row.tolist()).split("\n")[0].strip() for row in out_ch.cpu()]
        named_flags = [an.mentions(a, it["words"]) for a, it in zip(ans, items)]
        named_pct = rm.pct(named_flags)
        n_pages = br.n_pages
        mean_pos = float(br.st["pos"].float().mean())
        ms_right = float(np.mean([s for s, ok in zip(strength_before, named_flags) if ok])) if any(named_flags) else None
        ms_wrong = float(np.mean([s for s, ok in zip(strength_before, named_flags) if not ok])) if not all(named_flags) else None
        entry = dict(
            k=k_val, n=B, mean_notes=round(mean_pos, 1), n_pages=n_pages,
            t0_named_pct=t0_named, recall_pct=named_pct,
            real_words_pct=rm.real_words_pct(ans), sample_answers=ans[:4],
        )
        if mode == "paged":
            entry["map_hit_before_ans_pct"] = round(100.0 * float(np.mean(hit_before)), 2) if hit_before else None
            entry["map_hit_during_ans_pct"] = round(100.0 * float(np.mean(map_hits_ans / np.maximum(1, map_steps_ans))), 2) if n_pages > 0 else None
            entry["match_strength_right"] = round(ms_right, 4) if ms_right is not None else None
            entry["match_strength_wrong"] = round(ms_wrong, 4) if ms_wrong is not None else None
        elif ring > PAGE_SIZE:
            entry["older256_attn_mean"] = round(float(np.mean(older_attn_ans / np.maximum(1, map_steps_ans))), 4)
        results[str(k_val)] = entry
        print(f"    k={k_val:3d} (notes~{mean_pos:6.0f}, pages={n_pages:2d}): recall={named_pct:5.2f}% "
              + (f"map_hit={entry.get('map_hit_during_ans_pct')}%" if mode == "paged"
                 else (f"older256_attn={entry.get('older256_attn_mean')}" if ring > PAGE_SIZE else "")),
              flush=True)
    return results


@torch.no_grad()
def eval_recall_at_distance(net, vocab, dev, items, fillers, ks, mode="ring", ring=rm.NOTES,
                            delay=1, oracle=False, n_fetch=TOP_K, seed=1):
    """Single chronological prefix pass over j = 0..max(ks), branching exact snapshots at each k in ks."""
    B = len(items)
    ks_sorted = sorted(set(ks))
    max_k = max(ks_sorted)
    nl_id = int(vocab.encode("\n")[0])
    gen0 = torch.Generator(device=dev).manual_seed(7700 + seed)

    # Start ONE shared prefix stepper, run Turn 0 once
    st = NotebookStepper(net, B, dev, an.ANSWER_TEMP, mode=mode, ring=ring, delay=delay,
                         oracle=oracle, n_fetch=n_fetch, target_page=0)
    first_qs = [it["other_pattern_q"] for it in items]
    rm.feed_question(st, vocab, first_qs, dev, 0)
    a0 = rm.say(st, vocab, dev, gen0)
    t0_named = rm.pct([an.mentions(a, it["words"]) for (a, _), it in zip(a0, items)])
    st.target_page = torch.zeros(B, dtype=torch.long, device=dev)

    fq_list = [tn.FOLLOW[it["cat"]][it["pattern"]] for it in items]
    results = {}

    def eval_branch(k_val):
        br = st.clone_branch()
        gen = torch.Generator(device=dev).manual_seed(7700 + seed * 1000 + k_val)
        rm.next_turn(br, vocab, fq_list, dev, pause=50)
        hit_before = []
        strength_before = br.last_match_strength.cpu().numpy().copy()
        if mode == "paged" and br.last_fetched is not None:
            hit_before = (br.last_fetched == 0).any(dim=1).cpu().numpy().tolist()

        br.track_attn = (mode == "ring" and ring > PAGE_SIZE)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        out_ch = torch.full((B, an.ANSWER_CHARS), nl_id, dtype=torch.long, device=dev)
        map_hits_ans = np.zeros(B, dtype=np.float64)
        map_steps_ans = np.zeros(B, dtype=np.float64)
        older_attn_ans = np.zeros(B, dtype=np.float64)

        for step_j in range(an.ANSWER_CHARS):
            ch = torch.multinomial(br.probs(), 1, generator=gen)[:, 0]
            ch = torch.where(done, torch.full_like(ch, nl_id), ch)
            out_ch[:, step_j] = ch
            act_np = (~done).cpu().numpy()
            if step_j < 25:
                if mode == "paged" and br.arrived is not None:
                    h_now = (br.arrived == 0).any(dim=1).cpu().numpy()
                    map_hits_ans += h_now * act_np
                    map_steps_ans += act_np
                elif mode == "ring" and ring > PAGE_SIZE:
                    older_attn_ans += br.last_attn_older256.cpu().numpy() * act_np
                    map_steps_ans += act_np
            br.feed(ch, ~done)
            done = done | (ch == nl_id)
            if bool(done.all()):
                break
        ans = [vocab.decode(row.tolist()).split("\n")[0].strip() for row in out_ch.cpu()]
        named_flags = [an.mentions(a, it["words"]) for a, it in zip(ans, items)]
        named_pct = rm.pct(named_flags)
        n_pages = br.n_pages
        mean_pos = float(br.st["pos"].float().mean())
        ms_right = float(np.mean([s for s, ok in zip(strength_before, named_flags) if ok])) if any(named_flags) else None
        ms_wrong = float(np.mean([s for s, ok in zip(strength_before, named_flags) if not ok])) if not all(named_flags) else None

        entry = dict(
            k=k_val, n=B, mean_notes=round(mean_pos, 1), n_pages=n_pages,
            t0_named_pct=t0_named, recall_pct=named_pct,
            real_words_pct=rm.real_words_pct(ans),
            sample_answers=ans[:4],
        )
        if mode == "paged":
            entry["map_hit_before_ans_pct"] = round(100.0 * float(np.mean(hit_before)), 2) if hit_before else None
            entry["map_hit_during_ans_pct"] = round(100.0 * float(np.mean(map_hits_ans / np.maximum(1, map_steps_ans))), 2) if n_pages > 0 else None
            entry["match_strength_right"] = round(ms_right, 4) if ms_right is not None else None
            entry["match_strength_wrong"] = round(ms_wrong, 4) if ms_wrong is not None else None
        elif ring > PAGE_SIZE:
            entry["older256_attn_mean"] = round(float(np.mean(older_attn_ans / np.maximum(1, map_steps_ans))), 4)
        results[str(k_val)] = entry
        print(f"    k={k_val:3d} (notes~{mean_pos:6.0f}, pages={n_pages:2d}): recall={named_pct:5.2f}% "
              + (f"map_hit={entry.get('map_hit_during_ans_pct')}%" if mode == "paged"
                 else (f"older256_attn={entry.get('older256_attn_mean')}" if ring > PAGE_SIZE else "")),
              flush=True)

    if 0 in ks_sorted:
        eval_branch(0)
    st.need_logits = False
    for j in range(1, max_k + 1):
        st.feed(torch.full((B,), nl_id, dtype=torch.long, device=dev))
        st.silence(10)
        turn_strs = []
        for it in items:
            fq, fa = fillers[it["cat"]][(j - 1) % len(fillers[it["cat"]])]
            turn_strs.append(f"Q: {fq}\nA: {fa}\n")
        rm.feed_lines(st, vocab, turn_strs, dev, lead=False)
        if j in ks_sorted:
            eval_branch(j)
    return results


@torch.no_grad()
def eval_60turn_crowding(net, vocab, dev, mode="ring", ring=rm.NOTES, delay=1, takes=16, seed=1):
    """Run SESSION * 5 (60 turns, 16 takes) and measure naming per round of 12 (crowding test for B2 & P4)."""
    words = {q["q"]: q["words"] for q in an.all_questions()}
    subj = [(i, q) for i, q in enumerate(rm.SESSION) if q in words]
    gen = torch.Generator(device=dev).manual_seed(8300 + seed)
    st = NotebookStepper(net, takes, dev, an.ANSWER_TEMP, mode=mode, ring=ring, delay=delay)
    lines = rm.SESSION * 5
    turns_said = []
    for idx_t, q in enumerate(lines):
        if idx_t == 0:
            rm.feed_question(st, vocab, [q] * takes, dev, 0)
        else:
            rm.next_turn(st, vocab, [q] * takes, dev, pause=50)
        turns_said.append(rm.say(st, vocab, dev, gen))
    per_round = []
    for r in range(5):
        rr = turns_said[r * 12:(r + 1) * 12]
        named = [an.mentions(a, words[q]) for i, q in subj for a, _ in rr[i]]
        flat = [a for t in rr for a, _ in t]
        per_round.append(dict(
            round=r + 1,
            names_subject_pct=rm.pct(named),
            loops_pct=rm.pct([rm.loops(a) for a in flat]),
            real_words_pct=rm.real_words_pct(flat),
            finished_pct=rm.pct([f for t in rr for _, f in t]),
        ))
    return per_round


def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rm.set_data("turns12")
    rm.TAG = "turns12_"
    netH, vocab, _ = rm.load("H", 1, dev)
    rm.TAG = "turns12_g_"
    netE, _, _ = rm.load("E", 1, dev)
    qs = ["What does a cat eat?", "Where does a tiger live?", "What color is a parrot?"]
    B = len(qs)

    # 1. With n_fetch=0, paged mode equals remember.Stepper exactly (both H and E)
    for name, net in (("H", netH), ("E", netE)):
        s_ref = rm.Stepper(net, B, dev)
        s_pg = NotebookStepper(net, B, dev, mode="paged", n_fetch=0)
        s_4k = NotebookStepper(net, B, dev, mode="ring", ring=4096)
        # Feed 2 turns (> 100 chars, and repeat to > 300 chars to cross page boundary)
        for rep in range(4):
            if rep == 0:
                rm.feed_question(s_ref, vocab, qs, dev, 0)
                rm.feed_question(s_pg, vocab, qs, dev, 0)
                rm.feed_question(s_4k, vocab, qs, dev, 0)
            else:
                rm.next_turn(s_ref, vocab, qs, dev, pause=5)
                rm.next_turn(s_pg, vocab, qs, dev, pause=5)
                rm.next_turn(s_4k, vocab, qs, dev, pause=5)
            for s_ in (s_ref, s_pg, s_4k):
                rm.feed_lines(s_, vocab, [" A cat eats food.\n"] * B, dev, lead=False)
        d_pg = float((s_ref.logits() - s_pg.logits()).abs().max())
        check(f"{name}: paged(n_fetch=0) equals remember.Stepper over >300 chars", d_pg < 1e-5,
              f"(max diff {d_pg:.2e}, pages archived={s_pg.n_pages})")

    # 2. Paged mode with n_fetch=2 never fetches a page from the future, and clone_branch is exact
    s_fut = NotebookStepper(netH, B, dev, mode="paged", delay=1, n_fetch=2)
    for rep in range(8):
        if rep == 0:
            rm.feed_question(s_fut, vocab, qs, dev, 0)
        else:
            rm.next_turn(s_fut, vocab, qs, dev, pause=2)
        rm.feed_lines(s_fut, vocab, [" A cat eats food and sleeps on a warm rug.\n"] * B, dev, lead=False)
    check("no page is ever fetched from the future",
          s_fut.n_pages >= 2 and s_fut.max_fetched_page < s_fut.n_pages,
          f"(pages={s_fut.n_pages}, max_fetched={s_fut.max_fetched_page})")
    br = s_fut.clone_branch()
    rm.next_turn(s_fut, vocab, qs, dev, pause=5)
    rm.next_turn(br, vocab, qs, dev, pause=5)
    d_br = float((s_fut.logits() - br.logits()).abs().max())
    check("clone_branch matches original paged stepper exactly", d_br < 1e-5, f"(diff {d_br:.2e})")

    # 3. Ring=4096 equals ring=256 when <= 256 notes written, and fast inplace filler path matches exact path
    s_256 = NotebookStepper(netH, B, dev, mode="ring", ring=256)
    s_4096 = NotebookStepper(netH, B, dev, mode="ring", ring=4096)
    rm.feed_question(s_256, vocab, qs, dev, 0)
    rm.feed_question(s_4096, vocab, qs, dev, 0)
    d_r = float((s_256.logits() - s_4096.logits()).abs().max())
    check("ring=4096 equals ring=256 when <=256 notes written", d_r < 1e-6, f"(diff {d_r:.2e})")

    for name, net in (("H", netH), ("E", netE)):
        sa = NotebookStepper(net, B, dev, mode="ring", ring=4096)
        sb = NotebookStepper(net, B, dev, mode="ring", ring=4096)
        sb.need_logits = False
        rm.feed_question(sa, vocab, qs, dev, 0)
        rm.feed_question(sb, vocab, qs, dev, 0)
        rm.feed_lines(sa, vocab, [" A cat eats food.\n"] * B, dev, lead=False)
        rm.feed_lines(sb, vocab, [" A cat eats food.\n"] * B, dev, lead=False)
        sb.need_logits = True
        rm.next_turn(sa, vocab, qs, dev, pause=5)
        rm.next_turn(sb, vocab, qs, dev, pause=5)
        d_f = float((sa.logits() - sb.logits()).abs().max())
        check(f"{name}: fast inplace filler path matches exact ring=4096 path", d_f < 1e-5, f"(diff {d_f:.2e})")

    # 4. Batched GRU prefix cache matches step-by-step NotebookStepper on flat_4096 AND wrapped ring=256 / paged!
    items_t, fillers_t = build_recall_cases(n_cases=4)
    cache_t = build_gru_prefix_cache(netH, vocab, dev, items_t, fillers_t, [0, 4], seed=1)
    r_bat = eval_recall_from_gru_cache(netH, vocab, dev, items_t, cache_t, [4], mode="ring", ring=4096, seed=1)
    r_seq = eval_recall_at_distance(netH, vocab, dev, items_t, fillers_t, [4], mode="ring", ring=4096, seed=1)
    check("batched GRU prefix cache matches step-by-step at k=4 (ring=4096)",
          r_bat["4"]["mean_notes"] == r_seq["4"]["mean_notes"]
          and abs(r_bat["4"]["older256_attn_mean"] - r_seq["4"]["older256_attn_mean"]) < 1e-3,
          f"(notes {r_bat['4']['mean_notes']} vs {r_seq['4']['mean_notes']}, attn {r_bat['4']['older256_attn_mean']} vs {r_seq['4']['older256_attn_mean']})")
    r_bat2 = eval_recall_from_gru_cache(netH, vocab, dev, items_t, cache_t, [4], mode="ring", ring=256, seed=1)
    r_seq2 = eval_recall_at_distance(netH, vocab, dev, items_t, fillers_t, [4], mode="ring", ring=256, seed=1)
    check("batched GRU prefix cache matches step-by-step when ring wraps (k=4, ring=256)",
          r_bat2["4"]["mean_notes"] == r_seq2["4"]["mean_notes"]
          and r_bat2["4"]["sample_answers"] == r_seq2["4"]["sample_answers"],
          f"(notes {r_bat2['4']['mean_notes']} vs {r_seq2['4']['mean_notes']})")

    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def run_eval(dev, n_cases=64):
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    items, fillers = build_recall_cases(n_cases=n_cases)
    ks_n3 = [0, 1, 4, 16, 40, 100, 200]
    all_res = dict(n_cases=len(items), results={})

    models = [
        ("turns12_H_s1", "turns12_", "H", 1),
        ("turns12_H_s2", "turns12_", "H", 2),
        ("turns12_H_s3", "turns12_", "H", 3),
        ("turns12_g_E_s1", "turns12_g_", "E", 1),
    ]
    for label, tag, arm, seed in models:
        print(f"\n================ {label} ================", flush=True)
        rm.set_data("turns12")
        rm.TAG = tag
        net, vocab, _ = rm.load(arm, seed, dev)
        mres = dict(recall={}, crowding_60turn={})
        is_gru = not isinstance(net, rm.CircuitNet)
        cache = build_gru_prefix_cache(net, vocab, dev, items, fillers, ks_n3, seed=seed) if is_gru else None

        def run_rec(ks_u, **kw):
            if is_gru:
                return eval_recall_from_gru_cache(net, vocab, dev, items, cache, ks_u, seed=seed, **kw)
            return eval_recall_at_distance(net, vocab, dev, items, fillers, ks_u, seed=seed, **kw)

        print("  [plain 256]", flush=True)
        mres["recall"]["plain_256"] = run_rec(ks_n3, mode="ring", ring=256)
        print("  [flat 4096]", flush=True)
        mres["recall"]["flat_4096"] = run_rec(ks_n3, mode="ring", ring=4096)

        for cond, is_oracle in (("paged_map", False), ("paged_oracle", True)):
            for delay in (1, 5, 25):
                # For Circuit E (4 ODE steps/char), run d1 up to k=200 and d5/d25 up to k=40 (P5 judged at k=40!)
                ks_use = ks_n3 if delay == 1 else ([1, 16, 40, 200] if is_gru else [1, 16, 40])
                cname = f"{cond}_d{delay}"
                print(f"  [{cname}]", flush=True)
                mres["recall"][cname] = run_rec(ks_use, mode="paged", delay=delay, oracle=is_oracle)

        for cname, kw in (("plain_256", dict(mode="ring", ring=256)),
                          ("flat_4096", dict(mode="ring", ring=4096)),
                          ("paged_map_d1", dict(mode="paged", delay=1))):
            pr = eval_60turn_crowding(net, vocab, dev, seed=seed, **kw)
            mres["crowding_60turn"][cname] = pr
            print(f"  [60-turn {cname}] rounds naming: {[r['names_subject_pct'] for r in pr]}", flush=True)

        all_res["results"][label] = mres
        (OUT / "notebook_n2_n3_eval.json").write_text(json.dumps(all_res, indent=1), encoding="utf-8")

    all_res["seconds"] = round(time.perf_counter() - t0, 1)
    (OUT / "notebook_n2_n3_eval.json").write_text(json.dumps(all_res, indent=1), encoding="utf-8")
    print(f"\nDONE in {all_res['seconds']}s", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "eval"))
    ap.add_argument("--gpu-mem-gb", type=float, default=3.0)
    ap.add_argument("--cases", type=int, default=64)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        sys.exit(selftest())
    sys.exit(run_eval(dev, n_cases=o.cases))


if __name__ == "__main__":
    main()
