"""Eval-only stream-fault and circuit-E session-drift check (pass_marks_write_and_seal.txt Part 0).

Runs the 12-turn SESSION (16 takes) on:
  1. stream_shared_H_s1 (fails S2: ~18% in session vs 76% fresh)
  2. turns12_g_E_s1     (fails S2: ~36% in session vs 81% fresh)
  3. turns12_H_s1       (passes S2: ~74% in session vs 88% fresh — control)

For every answer on the 9 subject turns, records:
- whether it named the asked subject, a wrong earlier subject, or neither;
- how many notes in the 256-note ring belong to the asked subject vs the wrong subject (and all subjects);
- the age (in characters written) of the asked subject's notes vs the wrong subject's notes;
- how much copy-path attention landed on the asked subject's notes, the wrong subject's notes, and the null slot;
- correlation / predictor check: does note count or age predict which wrong subject wins?

Usage (from lane_bench/):
  python -I -B -u probes_10_11_dec/session_fault_check.py
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LB = HERE.parent
sys.path.insert(0, str(LB))

import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import stream as st_mod  # noqa: E402

OUT = LB / "results" / "write_and_seal"


def find_subject_char_spans(text, subj_words):
    """Return {subj_idx: set(char indices in text belonging to that subject word)}."""
    low = text.lower()
    spans = collections.defaultdict(set)
    for si, ws in enumerate(subj_words):
        for w in ws:
            for m in re.finditer(r"\b" + re.escape(w.lower()) + r"\b", low):
                spans[si].update(range(m.start(), m.end()))
    return spans


def copy_weights(q, keys, valid, nxt, sharp):
    """Exact copy_read softmax weights: returns (B, NOTES) note weights and (B,) null weight."""
    use = valid & (nxt >= 0)
    sc = sharp * torch.einsum("bd,bmd->bm", q - 0.5, keys - 0.5)
    sc = sc.masked_fill(~use, float("-inf"))
    sc = torch.cat([torch.zeros_like(sc[:, :1]), sc], 1)
    w = torch.softmax(sc, -1)
    return w[:, 1:], w[:, 0]


def ring_subject_stats(ring_subj, ring_pos, ring_valid, cur_pos, attn_sum, asked_si, wrong_si, n_subj):
    """Compute note counts, ages, and copy attention for asked, wrong, and all subjects in the ring."""
    # ring_subj, ring_pos, ring_valid, attn_sum are 1D numpy arrays of length ring
    stats = {}
    for si in range(n_subj):
        mask = ring_valid & (ring_subj == si)
        cnt = int(mask.sum())
        if cnt > 0:
            ages = cur_pos - ring_pos[mask]
            stats[si] = dict(
                count=cnt,
                age_min=float(ages.min()),
                age_mean=float(ages.mean()),
                age_max=float(ages.max()),
                attn=float(attn_sum[mask].sum()),
            )
    return stats


def update_ring_meta(ring_subj, ring_pos, ring_turn, ring_valid, pos_tensor, wrote_mask, char_subj, turn_idx, ring):
    """Track metadata in parallel with the 256-note ring.
    A note written at slot idx = pos % ring predicts the NEXT character that arrives;
    when a new character arrives, it fills `nxt` of the PREVIOUS slot ((pos-1) % ring),
    so the subject label of a note is attached when its `nxt` is filled (i.e. when the
    subject letter arrives as the target of that note). We track `ring_nxt_subj` (the subject
    of the character that note copies)."""
    # Called right before updating pos: `wrote_mask` indicates a non-silent character arrived.
    # It fills `nxt` of slot (pos - 1) % ring if pos > 0, and opens a new note at pos % ring.
    B = len(pos_tensor)
    for b in range(B):
        if wrote_mask[b]:
            p = int(pos_tensor[b])
            if p > 0:
                prev_slot = (p - 1) % ring
                if ring_subj[b, prev_slot] == -2:  # pending nxt
                    ring_subj[b, prev_slot] = char_subj[b]
            slot = p % ring
            ring_pos[b, slot] = p
            ring_turn[b, slot] = turn_idx
            ring_valid[b, slot] = True
            ring_subj[b, slot] = -2  # pending nxt until next non-silent char


def label_chars_in_string(s, subj_words):
    """Return list of length len(s): subject index (0..n-1) or -1."""
    spans = find_subject_char_spans(s, subj_words)
    out = [-1] * len(s)
    for si, idxs in spans.items():
        for i in idxs:
            out[i] = si
    return out


@torch.no_grad()
def analyze_stream(dev, takes=16):
    rm.set_data("converse")
    st_mod.RUN = "stream_shared"
    st_mod.LANES = "shared"
    st_mod.WARM = None
    net, vocab, _ = st_mod.load(1, dev)
    net._vocab = vocab
    src = st_mod.Source(vocab)
    words_map = {q["q"]: q["words"] for q in an.all_questions()}
    subj_turns = [(i, q) for i, q in enumerate(rm.SESSION) if q in words_map]
    subj_words = [words_map[q] for _, q in subj_turns]
    subj_names = [ws[0] for ws in subj_words]
    turn_to_si = {i: k for k, (i, _) in enumerate(subj_turns)}
    n_subj = len(subj_turns)

    gen = torch.Generator(device=dev).manual_seed(9101)
    lv = st_mod.fresh(net, takes, dev, an.ANSWER_TEMP, gen)
    ring = rm.NOTES

    # Track ring metadata per take
    ring_subj = np.full((takes, ring), -1, dtype=np.int64)
    ring_pos = np.zeros((takes, ring), dtype=np.int64)
    ring_turn = np.full((takes, ring), -1, dtype=np.int64)
    ring_valid = np.zeros((takes, ring), dtype=bool)
    # Note: after fresh() idle(250), check if anything was written during idle
    pos_now = lv.st["pos"].cpu().numpy()
    for b in range(takes):
        if pos_now[b] > 0:
            for p in range(max(0, int(pos_now[b]) - ring), int(pos_now[b])):
                slot = p % ring
                ring_valid[b, slot] = True
                ring_pos[b, slot] = p
                ring_subj[b, slot] = -1

    records = []
    sharp = net.log_sharp_copy.exp()

    for ti, q in enumerate(rm.SESSION):
        # Hear question q (identical across takes, fixed rhythm)
        q_ticks = src.person(q, np.random.default_rng(__import__("zlib").crc32(q.encode())), 0)
        q_labels = label_chars_in_string(q, subj_words)
        # Map each non-silent tick in q_ticks to its char index in q
        q_tick_subj = [-1] * len(q_ticks)
        ci = 0
        for idx_t, ch_id in enumerate(q_ticks):
            if ch_id >= 0:
                if ci < len(q_labels):
                    q_tick_subj[idx_t] = q_labels[ci]
                ci += 1

        during = [[] for _ in range(takes)]
        for idx_t, ch_id in enumerate(q_ticks):
            xh = torch.full((takes,), int(ch_id), dtype=torch.long, device=dev)
            pos_before = lv.st["pos"].cpu().numpy().copy()
            ev = torch.where(xh >= 0, xh, lv.own).cpu().numpy()
            wrote = ev >= 0
            # If heard, use q_tick_subj; if own char while talking over, -1 (will tag via running buffer)
            c_subj = [q_tick_subj[idx_t] if ch_id >= 0 else -1 for _ in range(takes)]
            update_ring_meta(ring_subj, ring_pos, ring_turn, ring_valid, pos_before, wrote, c_subj, ti, ring)
            _, s = lv.tick(xh, lv.all_rows())
            for i in torch.nonzero(s < net.V)[:, 0].tolist():
                during[i].append(int(s[i]))

        # Snapshot ring right after hearing question (before answer starts)
        snap_subj = ring_subj.copy()
        snap_pos = ring_pos.copy()
        snap_valid = ring_valid.copy()
        snap_cur_pos = lv.st["pos"].cpu().numpy().copy()

        # Respond and accumulate copy attention weights on every generated character!
        B, V = takes, net.V
        chars = [list(d) for d in during]
        started = torch.tensor([len(d) > 0 for d in during], device=dev)
        quiet = torch.zeros(B, dtype=torch.long, device=dev)
        n = torch.tensor([len(d) for d in during], dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        attn_sum = np.zeros((B, ring), dtype=np.float64)
        attn_first30 = np.zeros((B, ring), dtype=np.float64)
        null_sum = np.zeros(B, dtype=np.float64)
        char_steps = np.zeros(B, dtype=np.int64)
        # Also track attention specifically on the SNAPSHOT ring slots before own answer overwrites them
        snap_attn_by_subj = np.zeros((B, n_subj), dtype=np.float64)
        snap_attn_first30_by_subj = np.zeros((B, n_subj), dtype=np.float64)
        all_attn_by_subj = np.zeros((B, n_subj), dtype=np.float64)

        # Keep running decoded answer per take so we can tag subject words said in the answer too!
        t = 0
        while not bool(done.all()) and t < st_mod.GIVE_UP + 4 * st_mod.MAX_CHARS:
            act = ~done
            # Compute copy weights before lv.tick updates state (matching StreamNet.tick!)
            xh_zero = lv.nothing()
            o_gru, _ = net.gru(net._inp(xh_zero, lv.own)[:, None], lv.st["h"][None].contiguous())
            o_gru = o_gru[:, 0]
            ev_t = torch.where(xh_zero >= 0, xh_zero, lv.own)
            sil_t = ev_t < 0
            last = ((lv.st["pos"] - 1) % ring)[:, None]
            fill = ~sil_t & (lv.st["pos"] > 0) & (lv.st["nxt"].gather(1, last)[:, 0] < 0)
            nxt_t = torch.where(fill[:, None], lv.st["nxt"].scatter(1, last, ev_t.clamp(min=0)[:, None]), lv.st["nxt"])
            w_t = ~sil_t
            idx = (lv.st["pos"] % ring)[:, None]
            keys_t = lv.st["keys"].scatter(1, idx[:, :, None].expand(B, 1, rm.N_NOTE),
                                           rm.q8(torch.sigmoid(net.wk(o_gru)))[:, None])
            keys_t = torch.where(w_t[:, None, None], keys_t, lv.st["keys"])
            valid_t = torch.where(w_t[:, None], lv.st["valid"].scatter(1, idx, torch.ones_like(idx, dtype=torch.bool)),
                                  lv.st["valid"])
            nxt_t = torch.where(w_t[:, None], nxt_t.scatter(1, idx, torch.full_like(idx, -1)), nxt_t)
            w_note, w_null = copy_weights(torch.sigmoid(net.wq(o_gru)), keys_t, valid_t, nxt_t, sharp)

            # Update ring metadata for lv.own written on this tick
            pos_before = lv.st["pos"].cpu().numpy().copy()
            wrote_now = (act & w_t).cpu().numpy()
            # Tag own characters tentatively as -1; after answer ends we retroactively tag answer's subject words in ring!
            update_ring_meta(ring_subj, ring_pos, ring_turn, ring_valid, pos_before, wrote_now, [-1] * B, ti, ring)

            _, s = lv.tick(xh_zero, act)
            t += 1
            isc = act & (s < V)
            isc_np = isc.cpu().numpy()
            wn_np = w_note.cpu().numpy()
            wnull_np = w_null.cpu().numpy()
            for b in range(B):
                if isc_np[b]:
                    chars[b].append(int(s[b]))
                    attn_sum[b] += wn_np[b]
                    null_sum[b] += wnull_np[b]
                    # Attribute attention to subjects using live ring_subj (excluding self-written slots still -1/-2)
                    for si in range(n_subj):
                        m_live = ring_valid[b] & (ring_subj[b] == si)
                        if m_live.any():
                            val = float(wn_np[b, m_live].sum())
                            all_attn_by_subj[b, si] += val
                            if char_steps[b] < 30:
                                snap_attn_first30_by_subj[b, si] += val
                    if char_steps[b] < 30:
                        attn_first30[b] += wn_np[b]
                    char_steps[b] += 1
            started = started | isc
            quiet = torch.where(isc, torch.zeros_like(quiet), quiet + 1)
            n = n + isc.long()
            ended = act & started & (quiet >= st_mod.END_QUIET)
            done = done | ended | (act & ~started & (t >= st_mod.GIVE_UP)) | (act & (n >= st_mod.MAX_CHARS))

        # Now retroactively label notes written during the answer (so later turns know the answer mentioned a subject!)
        ans_texts = [vocab.decode(c).strip() for c in chars]
        for b in range(B):
            ans_raw = vocab.decode(chars[b])
            a_labels = label_chars_in_string(ans_raw, subj_words)
            # Positions written during this answer start at snap_cur_pos[b]
            p0 = int(snap_cur_pos[b])
            p_end = int(lv.st["pos"][b].item())
            # Remember: char k of answer filled `nxt` of slot (p0 + k - 1) % ring
            for k, lbl in enumerate(a_labels):
                if lbl >= 0 and (p0 + k) < p_end and (p0 + k - 1) >= max(0, p_end - ring):
                    prev_slot = (p0 + k - 1) % ring
                    if ring_pos[b, prev_slot] == p0 + k - 1:
                        ring_subj[b, prev_slot] = lbl

        if ti in turn_to_si:
            asked_si = turn_to_si[ti]
            for b in range(B):
                ans = ans_texts[b]
                named_asked = an.mentions(ans, subj_words[asked_si])
                wrong_named = [si for si in range(n_subj) if si != asked_si and an.mentions(ans, subj_words[si])]
                stats = ring_subject_stats(snap_subj[b], snap_pos[b], snap_valid[b], int(snap_cur_pos[b]),
                                           attn_sum[b], asked_si, wrong_named[0] if wrong_named else -1, n_subj)
                # Replace attn with first30/all tracked live attn so overwritten slots don't confuse it
                for si in stats:
                    stats[si]["attn_all"] = round(float(all_attn_by_subj[b, si]), 4)
                    stats[si]["attn_first30"] = round(float(snap_attn_first30_by_subj[b, si]), 4)
                records.append(dict(
                    turn=ti, take=b, q=q, answer=ans,
                    asked_si=asked_si, asked_name=subj_names[asked_si],
                    named_asked=bool(named_asked),
                    wrong_sis=wrong_named, wrong_names=[subj_names[w] for w in wrong_named],
                    null_attn_mean=round(float(null_sum[b] / max(1, char_steps[b])), 4),
                    ring_stats={subj_names[si]: st for si, st in stats.items()},
                    ring_stats_by_si=stats,
                ))
    return summarize("stream_shared_H_s1", records, subj_names)


@torch.no_grad()
def analyze_remember(tag_name, arm, data_name, dev, takes=16):
    rm.set_data(data_name)
    rm.TAG = tag_name
    net, vocab, _ = rm.load(arm, 1, dev)
    words_map = {q["q"]: q["words"] for q in an.all_questions()}
    subj_turns = [(i, q) for i, q in enumerate(rm.SESSION) if q in words_map]
    subj_words = [words_map[q] for _, q in subj_turns]
    subj_names = [ws[0] for ws in subj_words]
    turn_to_si = {i: k for k, (i, _) in enumerate(subj_turns)}
    n_subj = len(subj_turns)
    ring = rm.NOTES

    gen = torch.Generator(device=dev).manual_seed(9501)
    st = rm.Stepper(net, takes, dev, an.ANSWER_TEMP)
    ring_subj = np.full((takes, ring), -1, dtype=np.int64)
    ring_pos = np.zeros((takes, ring), dtype=np.int64)
    ring_turn = np.full((takes, ring), -1, dtype=np.int64)
    ring_valid = np.zeros((takes, ring), dtype=bool)
    sharp = net.log_sharp_copy.exp().float() if arm == "E" else net.log_sharp_copy.exp()
    nl = int(vocab.encode("\n")[0])

    def feed_str(s, ti):
        lbls = label_chars_in_string(s, subj_words)
        ids = vocab.encode(s)
        for ch_id, lbl in zip(ids, lbls):
            pos_before = st.st["pos"].cpu().numpy().copy()
            update_ring_meta(ring_subj, ring_pos, ring_turn, ring_valid, pos_before, [True] * takes, [lbl] * takes, ti, ring)
            st.feed(torch.full((takes,), int(ch_id), dtype=torch.long, device=dev))

    records = []
    for ti, q in enumerate(rm.SESSION):
        if ti == 0:
            feed_str("\nQ: " + q + "\nA:", ti)
        else:
            feed_str("\n", ti)
            st.silence(50)
            feed_str("Q: " + q + "\nA:", ti)

        snap_subj = ring_subj.copy()
        snap_pos = ring_pos.copy()
        snap_valid = ring_valid.copy()
        snap_cur_pos = st.st["pos"].cpu().numpy().copy()

        # Generate answer character by character, tracking copy weights at each generated char!
        B = takes
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        chars = [[] for _ in range(B)]
        null_sum = np.zeros(B, dtype=np.float64)
        char_steps = np.zeros(B, dtype=np.int64)
        all_attn_by_subj = np.zeros((B, n_subj), dtype=np.float64)
        first30_attn_by_subj = np.zeros((B, n_subj), dtype=np.float64)

        for j in range(an.ANSWER_CHARS):
            # Current copy weights predicting char j come from st.st right now!
            if arm == "E":
                q_vec = st.st["v"][:, net.cqry]
            else:
                # For H, GRUNet.char computed copy_read from o = h_after_step! Wait: in GRUNet.char, h[0] == o!
                q_vec = torch.sigmoid(net.wq(st.st["h"]))
            w_note, w_null = copy_weights(q_vec, st.st["keys"], st.st["valid"], st.st["nxt"], sharp)
            wn_np = w_note.cpu().numpy()
            wnull_np = w_null.cpu().numpy()

            ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
            ch = torch.where(done, torch.full_like(ch, nl), ch)
            active_np = (~done).cpu().numpy()
            ch_np = ch.cpu().numpy()
            for b in range(B):
                if active_np[b]:
                    if ch_np[b] != nl:
                        chars[b].append(int(ch_np[b]))
                    null_sum[b] += wnull_np[b]
                    for si in range(n_subj):
                        m_live = ring_valid[b] & (ring_subj[b] == si)
                        if m_live.any():
                            val = float(wn_np[b, m_live].sum())
                            all_attn_by_subj[b, si] += val
                            if char_steps[b] < 30:
                                first30_attn_by_subj[b, si] += val
                    char_steps[b] += 1

            pos_before = st.st["pos"].cpu().numpy().copy()
            update_ring_meta(ring_subj, ring_pos, ring_turn, ring_valid, pos_before, active_np, [-1] * B, ti, ring)
            st.feed(ch, ~done)
            done = done | (ch == nl)
            if bool(done.all()):
                break
        # Feed newline to unfinished rows (matches remember.say)
        unfinished = (~done).cpu().numpy()
        if unfinished.any():
            pos_before = st.st["pos"].cpu().numpy().copy()
            update_ring_meta(ring_subj, ring_pos, ring_turn, ring_valid, pos_before, unfinished, [-1] * B, ti, ring)
            st.feed(torch.full((B,), nl, dtype=torch.long, device=dev), ~done)

        # Retroactively label subject chars written during this answer
        ans_texts = [vocab.decode(c).strip() for c in chars]
        for b in range(B):
            ans_raw = vocab.decode(chars[b])
            a_labels = label_chars_in_string(ans_raw, subj_words)
            p0 = int(snap_cur_pos[b])
            p_end = int(st.st["pos"][b].item())
            for k, lbl in enumerate(a_labels):
                if lbl >= 0 and (p0 + k) < p_end and (p0 + k - 1) >= max(0, p_end - ring):
                    prev_slot = (p0 + k - 1) % ring
                    if ring_pos[b, prev_slot] == p0 + k - 1:
                        ring_subj[b, prev_slot] = lbl

        if ti in turn_to_si:
            asked_si = turn_to_si[ti]
            for b in range(B):
                ans = ans_texts[b]
                named_asked = an.mentions(ans, subj_words[asked_si])
                wrong_named = [si for si in range(n_subj) if si != asked_si and an.mentions(ans, subj_words[si])]
                stats = ring_subject_stats(snap_subj[b], snap_pos[b], snap_valid[b], int(snap_cur_pos[b]),
                                           np.zeros(ring), asked_si, wrong_named[0] if wrong_named else -1, n_subj)
                for si in stats:
                    stats[si]["attn_all"] = round(float(all_attn_by_subj[b, si]), 4)
                    stats[si]["attn_first30"] = round(float(first30_attn_by_subj[b, si]), 4)
                records.append(dict(
                    turn=ti, take=b, q=q, answer=ans,
                    asked_si=asked_si, asked_name=subj_names[asked_si],
                    named_asked=bool(named_asked),
                    wrong_sis=wrong_named, wrong_names=[subj_names[w] for w in wrong_named],
                    null_attn_mean=round(float(null_sum[b] / max(1, char_steps[b])), 4),
                    ring_stats={subj_names[si]: st for si, st in stats.items()},
                    ring_stats_by_si=stats,
                ))
    return summarize(f"{tag_name}{arm}_s1", records, subj_names)


def summarize(name, records, subj_names):
    total = len(records)
    named_ok = sum(r["named_asked"] for r in records)
    wrong_only = [r for r in records if (not r["named_asked"]) and r["wrong_sis"]]
    neither = [r for r in records if (not r["named_asked"]) and not r["wrong_sis"]]
    both_ok_and_wrong = [r for r in records if r["named_asked"] and r["wrong_sis"]]

    # Analyze wrong_only cases in detail
    wrong_gt_asked_count = 0
    wrong_eq_asked_count = 0
    wrong_lt_asked_count = 0
    wrong_is_most_notes = 0
    wrong_is_prev_turn = 0
    wrong_is_oldest = 0
    wrong_more_attn = 0
    counts_asked, counts_wrong = [], []
    ages_asked, ages_wrong = [], []
    attns_asked, attns_wrong = [], []
    attns30_asked, attns30_wrong = [], []
    turn_gaps = []
    # Also compute asked vs wrong stats on CORRECT answers for comparison
    ok_counts_asked, ok_counts_max_other = [], []
    ok_attns30_asked, ok_attns30_max_other = [], []
    ok_ages_asked = []

    for r in records:
        st = r["ring_stats_by_si"]
        a_si = r["asked_si"]
        a_st = st.get(a_si, dict(count=0, age_mean=999, age_min=999, attn_all=0.0, attn_first30=0.0))
        others = {si: v for si, v in st.items() if si != a_si}
        if r["named_asked"] and others:
            ok_counts_asked.append(a_st["count"])
            ok_counts_max_other.append(max(v["count"] for v in others.values()))
            ok_attns30_asked.append(a_st["attn_first30"])
            ok_attns30_max_other.append(max(v["attn_first30"] for v in others.values()))
            ok_ages_asked.append(a_st["age_mean"])

    examples = []
    for r in wrong_only:
        st = r["ring_stats_by_si"]
        a_si = r["asked_si"]
        w_si = r["wrong_sis"][0]
        a_st = st.get(a_si, dict(count=0, age_mean=999, age_min=999, attn_all=0.0, attn_first30=0.0))
        w_st = st.get(w_si, dict(count=0, age_mean=999, age_min=999, attn_all=0.0, attn_first30=0.0))
        counts_asked.append(a_st["count"])
        counts_wrong.append(w_st["count"])
        ages_asked.append(a_st["age_mean"])
        ages_wrong.append(w_st["age_mean"])
        attns_asked.append(a_st["attn_all"])
        attns_wrong.append(w_st["attn_all"])
        attns30_asked.append(a_st["attn_first30"])
        attns30_wrong.append(w_st["attn_first30"])
        turn_gaps.append(a_si - w_si)
        if w_st["count"] > a_st["count"]:
            wrong_gt_asked_count += 1
        elif w_st["count"] == a_st["count"]:
            wrong_eq_asked_count += 1
        else:
            wrong_lt_asked_count += 1
        others = {si: v for si, v in st.items() if si != a_si}
        if others:
            max_cnt = max(v["count"] for v in others.values())
            if w_st["count"] == max_cnt:
                wrong_is_most_notes += 1
            max_age = max(v["age_mean"] for v in others.values())
            if w_st["age_mean"] == max_age:
                wrong_is_oldest += 1
            newest_other_si = min(others, key=lambda si: others[si]["age_mean"])
            if w_si == newest_other_si:
                wrong_is_prev_turn += 1
        if w_st["attn_first30"] > a_st["attn_first30"]:
            wrong_more_attn += 1
        if len(examples) < 12:
            examples.append(dict(
                turn=r["turn"], q=r["q"], answer=r["answer"],
                asked=r["asked_name"], wrong=subj_names[w_si],
                asked_cnt=a_st["count"], wrong_cnt=w_st["count"],
                asked_age=round(a_st["age_mean"], 1), wrong_age=round(w_st["age_mean"], 1),
                asked_attn30=round(a_st["attn_first30"], 3), wrong_attn30=round(w_st["attn_first30"], 3),
            ))

    # Breakdown by turn index
    by_turn = []
    for ti in sorted({r["turn"] for r in records}):
        rs = [r for r in records if r["turn"] == ti]
        by_turn.append(dict(
            turn=ti, asked=rs[0]["asked_name"],
            named_asked_pct=round(100 * np.mean([r["named_asked"] for r in rs]), 1),
            wrong_subj_pct=round(100 * np.mean([(not r["named_asked"]) and bool(r["wrong_sis"]) for r in rs]), 1),
            neither_pct=round(100 * np.mean([(not r["named_asked"]) and (not r["wrong_sis"]) for r in rs]), 1),
        ))

    # Also check: among ALL subject answers where ring contains >= 2 subjects,
    # logistic-free comparison: does wrong subject appear MORE in ring (count) vs earlier?
    nw = len(wrong_only)
    summary = dict(
        name=name,
        total_subject_answers=total,
        named_asked_pct=round(100 * named_ok / total, 2),
        wrong_earlier_subject_pct=round(100 * nw / total, 2),
        wrong_earlier_subject_n=nw,
        neither_pct=round(100 * len(neither) / total, 2),
        both_pct=round(100 * len(both_ok_and_wrong) / total, 2),
        wrong_cases=dict(
            n=nw,
            asked_notes_mean=round(float(np.mean(counts_asked)), 2) if nw else None,
            wrong_notes_mean=round(float(np.mean(counts_wrong)), 2) if nw else None,
            wrong_gt_asked_count_pct=round(100 * wrong_gt_asked_count / nw, 1) if nw else None,
            wrong_eq_asked_count_pct=round(100 * wrong_eq_asked_count / nw, 1) if nw else None,
            wrong_lt_asked_count_pct=round(100 * wrong_lt_asked_count / nw, 1) if nw else None,
            wrong_is_most_notes_in_ring_pct=round(100 * wrong_is_most_notes / nw, 1) if nw else None,
            wrong_is_immediately_prev_subj_pct=round(100 * wrong_is_prev_turn / nw, 1) if nw else None,
            wrong_is_oldest_in_ring_pct=round(100 * wrong_is_oldest / nw, 1) if nw else None,
            asked_age_mean_chars=round(float(np.mean(ages_asked)), 1) if nw else None,
            wrong_age_mean_chars=round(float(np.mean(ages_wrong)), 1) if nw else None,
            asked_attn_first30_mean=round(float(np.mean(attns30_asked)), 3) if nw else None,
            wrong_attn_first30_mean=round(float(np.mean(attns30_wrong)), 3) if nw else None,
            asked_attn_all_mean=round(float(np.mean(attns_asked)), 3) if nw else None,
            wrong_attn_all_mean=round(float(np.mean(attns_wrong)), 3) if nw else None,
            wrong_beat_asked_attn30_pct=round(100 * wrong_more_attn / nw, 1) if nw else None,
            turn_gap_counts=dict(sorted(collections.Counter(turn_gaps).items())),
        ),
        correct_cases_with_other_in_ring=dict(
            n=len(ok_counts_asked),
            asked_notes_mean=round(float(np.mean(ok_counts_asked)), 2) if ok_counts_asked else None,
            max_other_notes_mean=round(float(np.mean(ok_counts_max_other)), 2) if ok_counts_max_other else None,
            asked_attn_first30_mean=round(float(np.mean(ok_attns30_asked)), 3) if ok_attns30_asked else None,
            max_other_attn_first30_mean=round(float(np.mean(ok_attns30_max_other)), 3) if ok_attns30_max_other else None,
        ),
        by_turn=by_turn,
        examples=examples,
    )
    return summary


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 2.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for label, fn in (
        ("stream_shared_H_s1", lambda: analyze_stream(dev, takes=16)),
        ("turns12_g_E_s1", lambda: analyze_remember("turns12_g_", "E", "turns12", dev, takes=16)),
        ("turns12_H_s1", lambda: analyze_remember("turns12_", "H", "turns12", dev, takes=16)),
    ):
        print(f"=== Running {label} ===", flush=True)
        r = fn()
        res[label] = r
        print(json.dumps({k: v for k, v in r.items() if k != "examples"}, indent=1), flush=True)
        print("  sample wrong-subject cases:", flush=True)
        for ex in r["examples"][:5]:
            print("   ", json.dumps(ex), flush=True)
    out_path = OUT / "session_fault_check.json"
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
