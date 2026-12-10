"""Why the answering circuit does not answer (10 December 2026). The plan and predictions, written before this script:
pass_marks_answer_analysis.txt. Nothing is trained here; the networks are the ones answer.py tested.

  run       D0 to D3 and D5 for one network      python -I -B -u answer_analysis.py run --kind circuit --seed 1
  window    D4 and D6 (no network)               python -I -B -u answer_analysis.py window
  selftest                                       python -I -B -u answer_analysis.py selftest
  digest                                         python -I -B    answer_analysis.py digest
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import talk  # noqa: E402
from lang.chars import Vocab, load_text, split_text  # noqa: E402  (the language experiment's own code, unchanged)

OUT = HERE / "results" / "answer_analysis"
K_LIST = (0, 2, 4, 6, 8, 12, 16, 20, 24, 32)
K_NEED_MAX = 40                     # the "at the answer" probe looks at most this far past the subject
N_PRACTICE = 300
BINS = ((0, 15), (15, 25), (25, 40), (40, 10 ** 6))
WDS = (1e-4, 1e-3, 1e-2, 1e-1)
REC = re.compile(r"Q: ([^\n]*)\nA: ([^\n]*)\n\n")
LN2 = math.log(2.0)


def span(text, words):
    """Where the first whole-word mention of any of `words` sits in text (start, end), or None."""
    if not words:
        return None
    m = re.search(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", text, re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def bin_label(lo, hi):
    return f"{lo}+" if hi > 10 ** 5 else f"{lo}-{hi - 1}"


def load_records():
    text = load_text(an.TEXT)
    train_text, held_text = split_text(text)
    recs = [dict(q=m.group(1), a=m.group(2), at=m.start()) for m in REC.finditer(train_text)]
    return train_text, held_text, recs


def practice_items(practice, recs, seed=5):
    """Every practice question with the first of its answers in the training text, and the same question about another
    subject (answer.swapped, as the tests do)."""
    first = {}
    for r in recs:
        first.setdefault(r["q"], r["a"])
    rng = random.Random(seed)
    items = []
    for q in practice:
        if q["q"] in first:
            it = dict(q, answer=first[q["q"]])
            it.update(an.swapped(it, practice, rng))
            items.append(it)
    return items


def small_talk_items(recs, seed=6):
    first = {}
    for r in recs:
        first.setdefault(r["q"], r["a"])
    rng = random.Random(seed)
    lines = [s for s in an.SMALL_TALK if s in first]
    return [dict(q=s, answer=first[s], words=[], other_subject_q=rng.choice([o for o in lines if o != s]))
            for s in lines]


def network(kind, seed, dev):
    if kind == "circuit":
        lm, _ = an.load_circuit(seed, dev)
        return (lambda B: an.CircuitStepper(lm, B, dev)), (lambda st: st.v), lm
    m, _ = an.load_gru(seed, dev)
    return (lambda B: an.GRUStepper(m, B, dev)), (lambda st: st.h[0]), m


# ------------------------------------------------------------------------------------ bits, character by character
@torch.no_grad()
def char_bits(mk, vocab, contexts, answers, dev, batch=512):
    """For each pair: the bits spent on every character of " " + answer + newline after the context (numpy arrays)."""
    out = []
    for i in range(0, len(contexts), batch):
        C, A = contexts[i:i + batch], answers[i:i + batch]
        st = mk(len(C))
        ids = an.left_pad(vocab, C, dev)
        for j in range(ids.shape[1]):
            st.feed(ids[:, j])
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


def a3(mk, vocab, items, dev, prefixes=None):
    """A3's comparison (own question against the same question about another subject), and D2 and D5: the bits on the
    answer's own subject word, and their saving, by distance from the question's subject."""
    pre = prefixes or [""] * len(items)
    answers = [it["answer"] for it in items]
    own = char_bits(mk, vocab, [p + an.context(it["q"]) for p, it in zip(pre, items)], answers, dev)
    oth = char_bits(mk, vocab, [p + an.context(it["other_subject_q"]) for p, it in zip(pre, items)], answers, dev)
    t_own, t_oth = np.array([b.sum() for b in own]), np.array([b.sum() for b in oth])
    lens = np.array([len(b) for b in own])
    out = dict(n=len(items), own_cheaper_pct=round(100.0 * float(np.mean(t_own < t_oth)), 2),
               bits_per_char_own=round(float(np.mean(t_own / lens)), 4),
               bits_per_char_other=round(float(np.mean(t_oth / lens)), 4))
    sav, s_own, s_oth, rest, dist, nch = [], [], [], [], [], []
    for it, bo, bt in zip(items, own, oth):
        a_sp, q_sp = span(it["answer"], it.get("words")), span(it["q"], it.get("words"))
        if not a_sp or not q_sp:
            continue
        sl = slice(a_sp[0] + 1, a_sp[1] + 1)                 # the target string starts with a space
        so, sx = float(bo[sl].sum()), float(bt[sl].sum())
        s_own.append(so)
        s_oth.append(sx)
        sav.append(sx - so)
        rest.append((float(bt.sum()) - sx) - (float(bo.sum()) - so))
        dist.append(len(it["q"]) + 4 + a_sp[0] - q_sp[1] + 1)
        nch.append(a_sp[1] - a_sp[0])
    if sav:
        sav, dist = np.array(sav), np.array(dist)
        out.update(n_named=len(sav), subject_chars=round(float(np.mean(nch)), 2),
                   subject_bits_own=round(float(np.mean(s_own)), 3), subject_bits_other=round(float(np.mean(s_oth)), 3),
                   subject_saving_bits=round(float(np.mean(sav)), 3),
                   subject_saving_median=round(float(np.median(sav)), 3),
                   subject_cheaper_pct=round(100.0 * float(np.mean(sav > 0)), 2),
                   rest_saving_bits=round(float(np.mean(rest)), 3),
                   distance_median=float(np.median(dist)),
                   by_distance={bin_label(lo, hi): dict(n=int(((dist >= lo) & (dist < hi)).sum()),
                                                        saving=(round(float(sav[(dist >= lo) & (dist < hi)].mean()), 3)
                                                                if ((dist >= lo) & (dist < hi)).any() else None))
                                for lo, hi in BINS})
    return out


# ------------------------------------------------------------------------------------ D0: are the tests sound?
@torch.no_grad()
def stepping_check(kind, net, mk, vocab, held_text, dev, rows=4, L=500):
    ids = vocab.encode(held_text[:rows * L + 1])
    x = torch.from_numpy(np.stack([ids[r * L:(r + 1) * L] for r in range(rows)])).to(dev)
    y = torch.from_numpy(np.stack([ids[r * L + 1:(r + 1) * L + 1] for r in range(rows)])).to(dev)
    if kind == "circuit":
        ref, _ = net.chunk_loss(x, y, net.rest_state(rows), talk.LM_STEPS, talk.CHAR_S / talk.LM_STEPS)
    else:
        import lang.baselines as bl
        ref, _ = bl.bits(net, x, y, None)
    st = mk(rows)
    total = 0.0
    for t in range(L):
        st.feed(x[:, t])
        total -= float(torch.log_softmax(st.logits().double(), -1).gather(1, y[:, t:t + 1]).sum())
    mine = total / (rows * L * LN2)
    return dict(reference=round(float(ref), 5), stepper=round(mine, 5), difference=round(abs(float(ref) - mine), 6))


# ------------------------------------------------------------------------------------ D3: does the state carry it?
@torch.no_grad()
def states_at(mk, get_state, vocab, streams, ends, C, dev, ks=K_LIST, need=None, batch=512):
    """Each stream is padded on the left so its question's subject ends at column C. Returns the states after the
    character k past the subject's end, for k in ks: (len(ks), N, D); and, with need, each row's state at its own
    k = need[r] (the character before the answer names the subject), zeros where need[r] > K_NEED_MAX."""
    L = C + max(max(ks), K_NEED_MAX) + 1
    got, got_need = [], []
    for i in range(0, len(streams), batch):
        S, E = streams[i:i + batch], ends[i:i + batch]
        padded = [("\n" * (C - e) + s)[:L].ljust(L, "\n") for s, e in zip(S, E)]
        for p, s, e in zip(padded, S, E):
            assert p[C] == s[e], "alignment"
        ids = torch.from_numpy(np.stack([vocab.encode(p) for p in padded])).to(dev)
        st = mk(len(S))
        keep, nd = {}, None
        nr = torch.tensor(need[i:i + batch], device=dev) if need is not None else None
        for j in range(L):
            st.feed(ids[:, j])
            s_now = get_state(st)
            if j - C in ks:
                keep[j - C] = s_now.float().cpu()
            if nr is not None:
                nd = torch.zeros_like(s_now, dtype=torch.float32) if nd is None else nd
                hit = nr == (j - C)
                nd[hit] = s_now[hit].float()
        got.append(torch.stack([keep[k] for k in ks]))
        if nd is not None:
            got_need.append(nd.cpu())
    return torch.cat(got, 1), (torch.cat(got_need, 0) if got_need else None)


def stream_of(it, qkey="q", wkey="words"):
    """The record as the network reads it, where its question's subject ends, and how many characters later the answer
    names the (own) subject: k_need, the position whose state must predict it."""
    q = it[qkey]
    qs = span(q, it[wkey])
    s = f"Q: {q}\nA: {it['answer']}"
    if qs is None:
        return None
    e = 3 + qs[1] - 1
    a_sp = span(it["answer"], it["words"])
    m = 3 + len(q) + 4 + a_sp[0] if a_sp else len(s)
    return s, e, m - 1 - e


def fit_probe(X, y, n_cls, wd, dev, iters=200):
    W = torch.zeros(X.shape[1], n_cls, device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + wd * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def acc(Wb, X, y):
    W, b = Wb
    return float(((X @ W + b).argmax(1) == y).float().mean()) if len(y) else float("nan")


def probe(Xtr, ytr, Xte, yte, n_cls, dev, seed=0):
    """Multinomial logistic regression; its weight penalty chosen on one practice example per subject held out."""
    Xtr, Xte = Xtr.to(dev), Xte.to(dev)
    ytr, yte = ytr.to(dev), yte.to(dev)
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-4)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    g = np.random.default_rng(seed)
    by = {}
    for i, c in enumerate(ytr.tolist()):
        by.setdefault(c, []).append(i)
    val = sorted(int(g.choice(v)) for v in by.values() if len(v) > 1)
    trn = sorted(set(range(len(ytr))) - set(val))
    scores = {wd: acc(fit_probe(Ztr[trn], ytr[trn], n_cls, wd, dev), Ztr[val], ytr[val]) for wd in WDS}
    wd = max(WDS, key=lambda w: (scores[w], w))
    return dict(acc=round(100.0 * acc(fit_probe(Ztr, ytr, n_cls, wd, dev), Zte, yte), 2), wd=wd,
                val_acc=round(100.0 * scores[wd], 2), n_train=len(ytr), n_test=len(yte))


def d3(mk, get_state, vocab, practice_all, tests, dev):
    subjects = sorted({it["subject"] for it in practice_all})
    idx = {s: i for i, s in enumerate(subjects)}
    P = [(stream_of(it), idx[it["subject"]]) for it in practice_all]
    T = [(stream_of(it), idx[it["subject"]]) for it in tests if it["subject"] in idx]
    P, T = [p for p in P if p[0]], [t for t in T if t[0]]
    C = max(x[0][1] for x in P + T)
    Sp, Np = states_at(mk, get_state, vocab, [x[0][0] for x in P], [x[0][1] for x in P], C, dev,
                       need=[x[0][2] for x in P])
    St, Nt = states_at(mk, get_state, vocab, [x[0][0] for x in T], [x[0][1] for x in T], C, dev,
                       need=[x[0][2] for x in T])
    kp, kt = np.array([x[0][2] for x in P]), np.array([x[0][2] for x in T])
    yp, yt = torch.tensor([x[1] for x in P]), torch.tensor([x[1] for x in T])
    res = dict(subjects=len(subjects), chance_pct=round(100.0 / len(subjects), 2), by_k={})
    for i, k in enumerate(K_LIST):
        mp, mt = torch.from_numpy(kp >= k), torch.from_numpy(kt >= k)
        if mt.sum() < 20 or mp.sum() < 100:
            continue
        res["by_k"][str(k)] = probe(Sp[i][mp], yp[mp], St[i][mt], yt[mt], len(subjects), dev)
    mp, mt = torch.from_numpy(kp <= K_NEED_MAX), torch.from_numpy(kt <= K_NEED_MAX)
    res["at_the_answer"] = dict(probe(Np[mp], yp[mp], Nt[mt], yt[mt], len(subjects), dev),
                                k_median=float(np.median(kt[kt <= K_NEED_MAX])))
    # how far apart the states stay when only the subject differs
    pairs = []
    for it in tests:
        a, b = stream_of(it), stream_of(it, "other_subject_q", "other_subject_words")
        if a and b and a[0][a[1] + 1:] == b[0][b[1] + 1:]:
            pairs.append((a, b))
    C2 = max(max(a[1], b[1]) for a, b in pairs)
    Sa, _ = states_at(mk, get_state, vocab, [a[0] for a, _ in pairs], [a[1] for a, _ in pairs], C2, dev)
    Sb, _ = states_at(mk, get_state, vocab, [b[0] for _, b in pairs], [b[1] for _, b in pairs], C2, dev)
    kn = np.array([a[2] for a, _ in pairs])
    d = (Sa - Sb).norm(dim=2).numpy()                       # (K, N)
    res["state_distance"] = dict(n_pairs=len(pairs), by_k={})
    for i, k in enumerate(K_LIST):
        m = (kn >= k) & (d[0] > 0)
        if m.sum() >= 20:
            res["state_distance"]["by_k"][str(k)] = dict(n=int(m.sum()),
                                                          ratio_median=round(float(np.median(d[i][m] / d[0][m])), 4))
    return res


# ------------------------------------------------------------------------------------ one network
def run(kind, seed, dev):
    t0 = time.perf_counter()
    train_text, held_text, recs = load_records()
    vocab = an.vocab_of_text()
    mk, get_state, net = network(kind, seed, dev)
    practice, _, _ = an.split_questions(an.all_questions())
    tests = [t for t in json.loads(an.TESTSET.read_text(encoding="utf-8")) if t["set"] == "new pairing"]
    items = practice_items(practice, recs)
    rng = random.Random(7)
    sample = rng.sample(items, N_PRACTICE)
    talks = small_talk_items(recs)
    res = dict(kind=kind, seed=seed)
    res["d0"] = dict(vocab_same=Vocab.build(train_text, 64).chars == vocab.chars,
                     stepping=stepping_check(kind, net, mk, vocab, held_text, dev))
    print(f"[{kind} s{seed}] D0 {json.dumps(res['d0'])}", flush=True)
    res["new_pairing"] = a3(mk, vocab, tests, dev)
    practice_qs = {p["q"] for p in practice}
    pool = [r for r in recs if r["q"] in practice_qs]
    prefixes = []
    for t in tests:
        r = rng.choice([r for r in pool[:4000] if not any(w in r["q"].lower() for w in t["words"])])
        prefixes.append(an.record(r["q"], r["a"]))
    res["new_pairing_after_a_record"] = a3(mk, vocab, tests, dev, prefixes)
    res["practice"] = a3(mk, vocab, sample, dev)
    res["small_talk"] = a3(mk, vocab, talks, dev)
    for key in ("new_pairing", "new_pairing_after_a_record", "practice", "small_talk"):
        print(f"[{kind} s{seed}] {key}: " + json.dumps({k: v for k, v in res[key].items() if k != 'by_distance'}),
              flush=True)
    res["d3"] = d3(mk, get_state, vocab, items, tests, dev)
    print(f"[{kind} s{seed}] D3 probe " + json.dumps({k: v["acc"] for k, v in res["d3"]["by_k"].items()})
          + f" at the answer {res['d3']['at_the_answer']['acc']}", flush=True)
    print(f"[{kind} s{seed}] D3 distance " + json.dumps({k: v["ratio_median"]
                                                         for k, v in res["d3"]["state_distance"]["by_k"].items()}),
          flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{kind}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("exit=0", flush=True)


# ------------------------------------------------------------------------------------ D4 and D6
def reach(g_from, g_to, per, n_chunks, B, W):
    """Whether the loss at input position g_to can send gradient to the input at g_from: same reader, inside the
    streamed part, and inside one backward piece of W characters (pieces start at multiples of W in each reader)."""
    b1, b2 = g_from // per, g_to // per
    if b1 != b2 or b1 >= B:
        return None
    p1, p2 = g_from - b1 * per, g_to - b2 * per
    if p2 >= n_chunks * 50:
        return None
    return p1 // W == p2 // W


def window():
    train_text, _, recs = load_records()
    N = len(train_text)
    per = (N - 1) // 256
    n_chunks = per // 50
    meta = {q["q"]: q for q in an.all_questions()}
    dist, r25, r50, unnamed, crossed = [], [], [], 0, 0
    for r in recs:
        m = meta.get(r["q"])
        if m is None:
            continue
        qs, as_ = span(r["q"], m["words"]), span(r["a"], m["words"])
        if not qs or not as_:
            unnamed += 1
            continue
        g_q = r["at"] + 3 + qs[1] - 1
        g_a = r["at"] + 3 + len(r["q"]) + 4 + as_[0]
        a25, a50 = reach(g_q, g_a - 1, per, n_chunks, 256, 25), reach(g_q, g_a - 1, per, n_chunks, 256, 50)
        if a25 is None:
            crossed += 1
            continue
        dist.append(g_a - g_q)
        r25.append(a25)
        r50.append(a50)
    dist, r25, r50 = np.array(dist), np.array(r25), np.array(r50)
    res = dict(records=len(recs), subject_records=len(dist), answer_does_not_name=unnamed, outside_streams=crossed,
               distance=dict(median=float(np.median(dist)), p10=float(np.percentile(dist, 10)),
                             p90=float(np.percentile(dist, 90)), max=int(dist.max()),
                             share_by_bin={bin_label(lo, hi): round(100.0 * float(((dist >= lo) & (dist < hi)).mean()), 1)
                                           for lo, hi in BINS}),
               in_one_piece_pct={"25 (circuit, 4 steps)": round(100.0 * float(r25.mean()), 1),
                                 "50 (circuit, 2 steps; GRU)": round(100.0 * float(r50.mean()), 1),
                                 "circuit, both step sizes mixed": round(50.0 * float(r25.mean() + r50.mean()), 1)})
    hist = {}
    for f in sorted((HERE / "results" / "answer" / "lm").glob("lang_answer_*.json")):
        d = json.loads(f.read_text())
        hist[f.stem] = [round(h["held_out_bits"], 4) for h in d["history"]]
    res["held_out_by_pass"] = hist
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "window.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "held_out_by_pass"}, indent=1))
    for k, v in hist.items():
        print(f"  {k}: {v}")


# ------------------------------------------------------------------------------------ D7 (added after the first run)
@torch.no_grad()
def taus(dev, rows=8, L=250):
    """Each inner node's time constant while it reads text: its capacitance over all the conductance on it at that
    moment (C / g; the time it takes to forget most of where it was). Added at about 1:30 pm (taus.json first written
    1:31 pm), after the seed-1 circuit's D3 showed the subject fading within a few characters; reported, no prediction
    was written for it."""
    _, held_text, _ = load_records()
    vocab = an.vocab_of_text()
    ids = vocab.encode(held_text[:rows * L])
    x = torch.from_numpy(ids.reshape(rows, L)).to(dev)
    res = {}
    for seed, fresh in ((1, False), (2, False), (3, False), (1, True)):
        if fresh:                                    # the same circuit before any training, for comparison
            lm = an.CircuitLM(vocab.size, 1024, seed=1, device=dev)
            lm.eval()
        else:
            lm, _ = an.load_circuit(seed, dev)
        gc, n, V = lm.gc, lm.n, lm.V
        P = gc.physical(state_dtype=torch.float32)
        st = an.CircuitStepper(lm, rows, dev)
        logtau = torch.zeros(n, device=dev, dtype=torch.float64)
        count = 0
        for t in range(L):
            st.feed(x[:, t])
            v = st.v
            vg = v if gc.identity_gates else v[:, gc.gate_node]
            s = torch.sigmoid(torch.addcmul(P.b, P.a, vg))
            G = (s.to(P.W.dtype) @ P.W.T).to(v.dtype) + P.g0
            total = (G[:, :n] + G[:, n:]).clamp_min(1e-12)
            logtau += torch.log(P.C[None, :] / total).double().sum(0)
            count += rows
        tau = torch.exp(logtau / count)[V:n - V].cpu().numpy()          # inner nodes only, geometric mean over time
        name = f"circuit_s{seed}" + ("_untrained" if fresh else "")
        res[name] = dict(
            inner_nodes=int(len(tau)),
            tau_ms_quantiles={q: round(float(np.quantile(tau, q / 100)) * 1000, 3) for q in (10, 50, 90, 99)},
            share_over_ms={str(ms): round(100.0 * float((tau > ms / 1000).mean()), 2) for ms in (20, 100, 260, 500)},
            max_ms=round(float(tau.max()) * 1000, 1))
        print(f"{name}: {json.dumps(res[name])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "taus.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------ self-test
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {label}  {note}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = an.vocab_of_text()
    mk, get_state, net = network("circuit", 1, dev)
    tests = [t for t in json.loads(an.TESTSET.read_text(encoding="utf-8")) if t["set"] == "new pairing"][:6]
    ctx, ans = [an.context(t["q"]) for t in tests], [t["answer"] for t in tests]
    mine = np.array([b.sum() for b in char_bits(mk, vocab, ctx, ans, dev)])
    ref, _ = an.answer_bits(mk, vocab, ctx, ans, dev)
    check("per-character bits add up to answer.py's", np.abs(mine - ref).max() < 1e-6, f"{np.abs(mine - ref).max():.2e}")
    s = [stream_of(t) for t in tests]
    C = max(x[1] for x in s)
    S, _ = states_at(mk, get_state, vocab, [x[0] for x in s], [x[1] for x in s], C, dev, ks=(0, 3))
    st = mk(1)
    for ch in vocab.encode("\n" * (C - s[0][1]) + s[0][0][:s[0][1] + 4]):
        st.feed(torch.tensor([int(ch)], device=dev))
    check("aligned states match a row stepped alone", torch.allclose(S[1][0], st.v[0].cpu(), atol=1e-5))
    check("reach: same piece", reach(110, 120, 100, 2, 256, 25) is True and reach(120, 130, 100, 2, 256, 25) is False
          and reach(120, 130, 100, 2, 256, 50) is True and reach(99, 101, 100, 2, 256, 50) is None)
    g = torch.Generator().manual_seed(0)
    centres = torch.randn(20, 64, generator=g) * 3
    y = torch.arange(20).repeat(10)
    X = centres[y] + torch.randn(200, 64, generator=g)
    yt = torch.arange(20).repeat(3)
    Xt = centres[yt] + torch.randn(60, 64, generator=g)
    p_real = probe(X, y, Xt, yt, 20, dev)
    p_none = probe(torch.randn(200, 64, generator=g), y, torch.randn(60, 64, generator=g), yt, 20, dev)
    check("probe finds clustered classes", p_real["acc"] > 90, str(p_real))
    check("probe finds nothing in noise", p_none["acc"] < 20, str(p_none))
    print("selftest " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------ digest
def digest():
    rows = {}
    for f in sorted(OUT.glob("*_s*.json")):
        d = json.loads(f.read_text())
        rows[(d["kind"], d["seed"])] = d
    if not rows:
        print("no results yet")
        return
    w = json.loads((OUT / "window.json").read_text()) if (OUT / "window.json").exists() else None

    def line(label, f):
        print(f"  {label:44s}" + "".join(f"{str(f(rows[k])) if k in rows else '-':>11s}" for k in order))

    order = [(k, s) for k in ("circuit", "gru") for s in (1, 2, 3)]
    print(f"  {'':44s}" + "".join(f"{k[:3]}{s:>8d}  " for k, s in order))
    print("D0")
    line("vocabulary as lang/train.py built it", lambda d: d["d0"]["vocab_same"])
    line("stepping difference, bits a character", lambda d: d["d0"]["stepping"]["difference"])
    line("A3 % new pairings, line-break padding", lambda d: d["new_pairing"]["own_cheaper_pct"])
    line("A3 % new pairings, after a real record", lambda d: d["new_pairing_after_a_record"]["own_cheaper_pct"])
    print("D1")
    line("A3 % practised questions", lambda d: d["practice"]["own_cheaper_pct"])
    line("A3 % practised small talk", lambda d: d["small_talk"]["own_cheaper_pct"])
    print("D2 (bits on the answer's subject word)")
    for key, lab in (("new_pairing", "new pairings"), ("practice", "practised")):
        line(f"{lab}: bits after own question", lambda d, key=key: d[key].get("subject_bits_own"))
        line(f"{lab}: bits after another subject's", lambda d, key=key: d[key].get("subject_bits_other"))
        line(f"{lab}: saving", lambda d, key=key: d[key].get("subject_saving_bits"))
        line(f"{lab}: rest of the answer, saving", lambda d, key=key: d[key].get("rest_saving_bits"))
    print("D5 (saving on the subject word by distance, new pairings + practised)")
    for lo, hi in BINS:
        lab = bin_label(lo, hi)
        line(f"{lab} characters (new/practised)",
             lambda d, lab=lab: f"{d['new_pairing']['by_distance'][lab]['saving']}/"
                                f"{d['practice']['by_distance'][lab]['saving']}")
    print("D3 (a) probe: % of new pairings whose subject it names (chance "
          f"{next(iter(rows.values()))['d3']['chance_pct']}%)")
    for k in K_LIST:
        line(f"k = {k} characters after the subject", lambda d, k=k: d["d3"]["by_k"].get(str(k), {}).get("acc"))
    line("at the character before the answer names it", lambda d: d["d3"]["at_the_answer"]["acc"])
    print("D3 (b) state distance, own against another subject, share of k = 0")
    for k in K_LIST[1:]:
        line(f"k = {k}", lambda d, k=k: d["d3"]["state_distance"]["by_k"].get(str(k), {}).get("ratio_median"))
    if w:
        print("D4")
        print("  " + json.dumps(w["distance"]))
        print("  " + json.dumps(w["in_one_piece_pct"]))
        print("D6 held-out bits by pass")
        for k, v in w["held_out_by_pass"].items():
            print(f"  {k}: {v}")
    if (OUT / "taus.json").exists():
        print("D7 inner nodes' time constants while reading (added after the first run)")
        for k, v in json.loads((OUT / "taus.json").read_text()).items():
            print(f"  {k}: {json.dumps(v)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "window", "taus", "selftest", "digest"))
    ap.add_argument("--kind", default="circuit", choices=("circuit", "gru"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    o = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    if o.cmd == "run":
        run(o.kind, o.seed, o.device)
    elif o.cmd == "window":
        window()
    elif o.cmd == "taus":
        taus(o.device)
    elif o.cmd == "selftest":
        return selftest()
    else:
        digest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
