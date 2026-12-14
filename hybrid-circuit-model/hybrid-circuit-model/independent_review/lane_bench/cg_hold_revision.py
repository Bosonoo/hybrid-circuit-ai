"""CF1-R1. Add supervised, internally gated word holds to the CF1 snapshots.

The input is still the same stream of character indices and gaps. At test
time the only persistent objects are the parameters and a single tensor state.
All synthetic field IDs and the text generator live in practice/scoring code.
See pass_marks_cg_hold_revision.txt for scope and limitations.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_native_facts as cf
import d3_facts as d3
import d4_sleep as d4

rm, talk = cf.rm, cf.talk
OUT = HERE / "results" / "cg_hold_revision"
FIELDS, LETTERS, STAGES, ALPHA = 8, 16, 24, .84
NONE, WRITE, QUERY, READ = 0, 1, 9, 17
START = 5
HELD = ("charges", "filled")


def voltage_code(v):
    """64 distinct rows. Different rows have nonpositive centred dot product."""
    h = torch.ones(1, 1)
    while h.shape[0] < 32:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    assert v <= 64
    return (1 + torch.cat([h, -h])[:v]) / 2


def next_trace(trace, signal, new_question):
    # Charge propagates through a low-pass cascade. A new Q: clears the traces.
    old = trace * (~new_question)[:, None, None]
    return (1. - ALPHA) * old + ALPHA * torch.cat([signal[:, None], old[:, :-1]], dim=1)


def features(trace, shared, native):
    c = shared - .5 if native else shared
    return torch.cat([trace.flatten(1), .5 * F.normalize(c, dim=-1)], dim=1)


class HoldingCore(nn.Module):
    """One set of extra state variables and output currents on a frozen backbone."""

    def __init__(self, net, arm, vocab, dev):
        super().__init__()
        self.base = net.requires_grad_(False).eval()
        self.native, self.V = (arm == "M"), vocab.size
        self.dev = dev
        width = net.W if self.native else net.H
        self.boundary = nn.Linear(STAGES * self.V + width, READ + 1)
        self.register_buffer("code", voltage_code(self.V))
        self.register_buffer("onset", torch.zeros(FIELDS + 1, START, self.V))
        self.register_buffer("alphabet", torch.zeros(self.V, dtype=torch.bool))
        for i, c in enumerate(vocab.chars):
            self.alphabet[i] = c.isalpha()
        self.q, self.a, self.colon, self.space, self.dot, self.nl = map(int, vocab.encode("QA: .\n"))
        self.to(dev)

    def start(self, b):
        z = lambda *d: torch.zeros(b, *d, device=self.dev)
        off = lambda: torch.full((b,), -1, dtype=torch.long, device=self.dev)
        f = lambda: torch.zeros(b, dtype=torch.bool, device=self.dev)
        return dict(self.base.start(b), trace=z(STAGES, self.V), receiving=f(), wr=off(), pos_w=off(),
                    active=off(), phase=off(), pos_r=off(), played=f(),
                    charges=z(FIELDS, LETTERS + 1, 32) + .5, filled=z(FIELDS).bool(), drive=z(self.V))

    def event(self, t, tr, shared, ch, user, colon_a):
        scores = self.boundary(features(tr, shared, self.native))
        confidence, label = torch.softmax(scores, -1).max(-1)
        # A trained gate must win decisively. Role framing carries no fact ID.
        label = torch.where(confidence >= .72, label, 0)
        write = user & (ch == self.space) & (label >= WRITE) & (label < QUERY)
        ask = colon_a & (label >= QUERY) & (label < READ)
        read = (~user) & (ch == self.space) & (label == READ) & ~t["played"]
        return torch.where(write, label - WRITE, -1), torch.where(ask, label - QUERY, -1), read

    def commit(self, t, ch, opening):
        """Overwrite only the selected field. All closed coordinates have exact gain 1."""
        w, i = t["wr"], t["pos_w"]
        opening_mask = opening >= 0
        sampling = (w >= 0) & ~opening_mask
        stop = ~self.alphabet[ch] | (i == LETTERS)
        location = torch.arange(FIELDS, device=ch.device)
        slot = (w[:, None] == location) & sampling[:, None]
        reset = (opening[:, None] == location)
        col = i[:, None] == torch.arange(LETTERS + 1, device=ch.device)
        mask = slot[:, :, None] & col[:, None, :]
        sample = self.code[torch.where(stop, self.dot, ch)]
        bank = torch.where(reset[:, :, None, None], .5, t["charges"])
        bank = torch.where(mask[..., None], sample[:, None, None, :], bank)
        valid = (t["filled"] & ~reset) | (slot & stop[:, None] & (i > 0)[:, None])
        next_w = torch.where(opening_mask, opening, torch.where(sampling & ~stop, w, -1))
        next_i = torch.where(opening_mask, 0, torch.where(sampling & ~stop, i + 1, -1))
        return dict(charges=bank, filled=valid, wr=next_w, pos_w=next_i)

    def extra(self, t, raw, core):
        """All decisions use only the arriving character and the state so far."""
        ch = raw.clamp_min(0)
        b = ch.shape[0]
        ids = torch.arange(b, device=ch.device)
        q = (ch == self.colon) & (t["trace"][:, 0, self.q] > .8)
        a = (ch == self.colon) & (t["trace"][:, 0, self.a] > .8)
        receiving = (t["receiving"] | q) & ~a
        hot = F.one_hot(ch, self.V).float()
        tr = next_trace(t["trace"], hot, q)
        shared = core["v3" if self.native else "h"]
        write, ask, read = self.event(t, tr, shared, ch, receiving, a)
        state = self.commit(t, ch, write)
        active = torch.where(a, ask, torch.where(q | (ch == self.nl), -1, t["active"]))
        phase = torch.where(a, 0, torch.where(active >= 0, t["phase"] + 1, -1))
        addr = active.clamp_min(0)
        present = (active >= 0) & state["filled"][ids, addr]
        # Address 8 in the learned response onset is shared by all absent fields.
        kind = torch.where(present, addr, FIELDS)
        kick = (active >= 0) & (phase < START)
        drive = self.onset[kind, phase.clamp(0, START - 1)] * kick[:, None]
        begin = read & present & (phase >= START)
        pos = torch.where(begin, 0, torch.where(t["pos_r"] >= 0, t["pos_r"] + 1, -1))
        word = state["charges"][ids, addr, pos.clamp(0, LETTERS)]
        align = (word - .5) @ (self.code - .5).t()
        firing = present & (pos >= 0) & (pos <= LETTERS)
        drive = drive + firing[:, None] * (6 * align)
        end = (align[:, self.dot] > 4) | (pos >= LETTERS)
        pos = torch.where(firing & ~end, pos, -1)
        return dict(state, trace=tr, receiving=receiving, active=active, phase=phase, pos_r=pos,
                    played=(t["played"] | begin) & ~a & ~q, drive=drive)

    def transition(self, t, ch, mask, p):
        if self.native:
            # All silent intervals are represented by pend. Only heard rows are fed.
            dt_log = torch.log(t["pend"].float() + 1.)
            core = self.base._char_heard(t, ch, dt_log, 4, talk.CHAR_S / 4, p)
            core["pend"] = torch.zeros_like(t["pend"])
        else:
            core = self.base.char(t, ch)
        for k, v in self.extra(t, ch, core).items():
            core[k] = torch.where((ch >= 0).view(-1, *([1] * (v.ndim - 1))), v, t[k])
        return {k: torch.where(mask.view(-1, *([1] * (v.ndim - 1))), v, t[k]) for k, v in core.items()}

    def logits(self, state):
        return self.base.logits(state) + state["drive"]


class Stepper:
    """Common interface for the unchanged D3 teacher and self-generated tests."""

    def __init__(self, net, b):
        self.net = net
        self.st = net.start(b)
        self.P = net.base.physical(torch.float32) if net.native else None

    def feed(self, ch, mask=None):
        if mask is None:
            mask = torch.ones_like(ch, dtype=torch.bool)
        self.st = self.net.transition(self.st, ch, mask, self.P)

    def silence(self, n):
        if self.net.native:
            self.st["pend"] = self.st["pend"] + n
        else:
            for _ in range(n):
                self.feed(torch.full_like(self.st["pos"], -1))

    def logits(self):
        return self.net.logits(self.st)

    def probs(self):
        return torch.softmax(self.logits() / d3.an.ANSWER_TEMP, -1)


def curriculum(vocab, seed, n):
    """Training-only event labels. Each item is an ordinary or a synthetic Q/A record."""
    facts = cf.fresh.FreshFacts(vocab)
    rng = np.random.default_rng(81600 + seed)
    count = np.zeros((FIELDS + 1, START, vocab.size), dtype=np.float32)
    records = []
    for j in range(n):
        s = (j // 4) % FIELDS
        form = int(rng.integers(2))
        write, ask, read = None, None, None
        if j % 2:
            q, ans = facts.filler(rng)
        else:
            value = facts.value(rng, s, "practice")
            assert value.lower() not in facts.test_made
            assert value not in facts.split[d3.SLOTS[s]["pool"]]["held"]
            assert value.isalpha() and len(value) <= LETTERS
            if j % 4 == 0:
                if rng.random() < .45:
                    q = facts.correct(s, value, form, int(rng.integers(2)))
                else:
                    q = facts.tell(s, value, form)
                ans = facts.ack(s, value)
                write = len("\nQ: ") + q.index(" " + value)
                assert ("\nQ: " + q)[write + 1:write + 1 + len(value)] == value
            else:
                q = facts.ask(s, form)
                ask = len("\nQ: " + q + "\nA")
                known = rng.random() < .65
                ans = facts.ans(s, value) if known else d3.UNKNOWN
                if known:
                    assert ans.endswith(value + ".")
                    read = ask + len(" " + ans) - len(value) - 1
                for k, c in enumerate(vocab.encode((" " + ans)[:START])):
                    count[s if known else FIELDS, k, c] += 1
        record = f"\nQ: {q}\nA: {ans}\n\n"
        targets = np.zeros(len(record), dtype=np.int64)
        for index, label in ((write, WRITE + s), (ask, QUERY + s), (read, READ)):
            if index is not None:
                assert record[index] == (":" if index == ask else " ")
                targets[index] = label
        if read is not None:
            assert record[read + 1:].startswith(value + ".")
        records.append((vocab.encode(record), targets))
    assert (count.sum(axis=2) > 0).all()
    return sorted(records, key=lambda rec: len(rec[0])), count


@torch.no_grad()
def layers(core, x):
    """Parallel front layers on one training record per row, no gaps here."""
    net = core.base
    if not core.native:
        return net.m.gru(net._inp(x))[0]
    b, t = x.shape
    p = net.physical()
    start = net.start(b)
    dt = talk.CHAR_S / 4
    u = net._in_current(x, torch.zeros_like(x).float(), p)
    sub = u.repeat_interleave(4, dim=1)
    v = net._rc_scan(sub, start["v_in"], p["g_in"], p["C_in"], dt)
    mids = [net._mid(v)]
    for i, layer in enumerate((net.L1, net.L2, net.L3), 1):
        gates = net._src_gates(mids, list(range(i)), torch.float32)
        v = layer.forward_scan(gates, start[f"v{i}"], dt, torch.float32)
        mids.append(net._mid(v))
    return v[:, 4::4, :]


def training_batch(core, rows):
    n, t = len(rows), max(len(r[0]) for r in rows)
    x = np.full((n, t), core.nl, dtype=np.int64)
    y = np.full((n, t), -1, dtype=np.int64)
    for i, (ids, targets) in enumerate(rows):
        x[i, :len(ids)] = ids
        y[i, :len(ids)] = targets
    return torch.from_numpy(x).to(core.dev), torch.from_numpy(y).to(core.dev)


@torch.no_grad()
def gather(core, rows):
    x, y = training_batch(core, rows)
    shared = layers(core, x)
    b, t = x.shape
    # Use identical causal traces in fitting and inference. No future labels
    # or earlier conversation records enter as features.
    signal = F.one_hot(x, core.V).float()
    trace = torch.zeros(b, STAGES, core.V, device=x.device)
    hist = []
    for k in range(t):
        q = (x[:, k] == core.colon) & (trace[:, 0, core.q] > .8)
        trace = next_trace(trace, signal[:, k], q)
        hist.append(trace)
    mask = (y >= 0) & ((x == core.space) | (x == core.colon))
    feats = features(torch.stack(hist, dim=1)[mask], shared[mask], core.native)
    return feats, y[mask]


def fit(core, records, counts, seed, updates=1000):
    """Train one linear gate with balanced events and fit the short onset currents."""
    batches = [gather(core, records[i:i + 64]) for i in range(0, len(records), 64)]
    x, y = [torch.cat(t) for t in zip(*batches)]
    del batches
    groups = [torch.where(mask)[0] for mask in (
        y == NONE, (y >= WRITE) & (y < QUERY), (y >= QUERY) & (y < READ), y == READ)]
    assert all(len(ids) > 0 for ids in groups)
    opt = torch.optim.Adam(core.boundary.parameters(), lr=.025)
    rng = torch.Generator(device=core.dev).manual_seed(85300 + seed)
    losses = []
    for i in range(updates):
        ids = torch.cat([pool[torch.randint(len(pool), (n,), device=x.device, generator=rng)]
                         for pool, n in zip(groups, (256, 96, 96, 64))])
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(core.boundary(x[ids]), y[ids])
        loss.backward()
        opt.step()
        if (i + 1) % 100 == 0 or i + 1 == updates:
            losses.append(round(float(loss.detach()), 7))
    assert np.isfinite(losses).all()
    # Estimate the initial response distribution from examples, never a value.
    freq = counts / counts.sum(axis=-1, keepdims=True)
    core.onset.copy_(torch.as_tensor(30 * freq, device=core.dev))
    return dict(records=len(records), events=len(y), updates=updates, losses=losses)


@torch.no_grad()
def score_old(core, mk, vocab, dev, seed):
    # Evaluate the *combined* character probabilities, including the possibility
    # of false gate openings in ordinary text. Batching only affects efficiency.
    bits = []

    def held_bits(net, held, dev, nl):
        total, mass = 0., 0.
        for i in range(0, len(held), 512):
            x, y, m = (torch.from_numpy(a).to(dev) for a in
                       rm.make_batch(held[i:i+512], None, nl, silences=False))
            st = mk(x.shape[0])
            lgs = []
            for k in range(x.shape[1]):
                st.feed(x[:, k].clamp_min(0), x[:, k] >= 0)
                lgs.append(st.logits())
            lg = torch.stack(lgs, dim=1)
            loss = F.cross_entropy(lg.flatten(0, 1), y.flatten(), reduction="none").reshape_as(m)
            total += float((loss * m).sum())
            mass += float(m.sum())
        bits.append(total / (mass * rm.LN2))
        return bits[-1]

    previous = rm.held_bits
    try:
        rm.held_bits = held_bits
        old = d3.old_skills(core, mk, vocab, dev, seed, "R1")
    finally:
        rm.held_bits = previous
    old[cf.SKILL[0]] = bits[0]
    for k in cf.SKILL[1:]:
        old[k] = cf.percent(old[k], old["n"])
    return old


@torch.no_grad()
def wording(facts, mk, vocab, dev, seed):
    rng = np.random.default_rng(55_000 + seed)
    cases = []
    for _ in range(d3.N_CASES):
        s = int(rng.integers(FIELDS))
        cases.append((s, facts.value(rng, s, "held")))
    tells = [facts.tell(s, v) for s, v in cases]
    scores = {}
    for tag, qs in [("ordinary", [facts.ask(s) for s, _ in cases]),
                    ("sixth", [d4.MORE_ASK[s][1] for s, _ in cases])]:
        gen = torch.Generator(device=dev).manual_seed(77_000 + seed)
        said = d3.converse(mk, vocab, dev, [tells, qs], gen)[-1]
        scores[tag + "_exact"] = 100 * sum(reply == facts.ans(s, v)
                                          for reply, (s, v) in zip(said, cases)) / len(cases)
        scores[tag + "_value"] = 100 * sum(d3.has(reply, v)
                                          for reply, (_, v) in zip(said, cases)) / len(cases)
    return scores


class Captured:
    """Optional GPU replay of the same transition, with independent caller state."""
    @torch.no_grad()
    def __init__(self, core, b):
        self.x = torch.zeros(b, device=core.dev, dtype=torch.long)
        self.mask = torch.ones_like(self.x, dtype=torch.bool)
        self.static = core.start(b)
        self.p = core.base.physical(torch.float32) if core.native else None
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                core.transition(self.static, self.x, self.mask, self.p)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = core.transition(self.static, self.x, self.mask, self.p)
        assert set(self.static) == set(self.out)

    def step(self, state, ch, mask):
        self.x.copy_(ch)
        if mask is None:
            self.mask.fill_(True)
        else:
            self.mask.copy_(mask)
        torch._foreach_copy_([self.static[k] for k in state], list(state.values()))
        self.graph.replay()
        torch._foreach_copy_(list(state.values()), [self.out[k] for k in state])


class FastStepper(Stepper):
    def __init__(self, core, b, graph):
        super().__init__(core, b)
        self.graph = graph

    def feed(self, ch, mask=None):
        self.graph.step(self.st, ch, mask)


def factory(core, graph):
    cache = {}

    @torch.no_grad()
    def mk(b):
        if not graph:
            return Stepper(core, b)
        if b not in cache:
            cache[b] = Captured(core, b)
        return FastStepper(core, b, cache[b])
    return mk


def build(arm, seed, dev, source):
    base, vocab, _ = cf.load(arm, seed, dev, source)
    torch.manual_seed(21000 + seed)
    return HoldingCore(base, arm, vocab, dev), vocab


def run(args, dev):
    arm, seed = args.arm, args.seed
    starts = cf.complete(cf.OUT, "M", ["fresh", "base"])
    if all(all(cf.marks(dict(r, fixed=r["fresh"]))[k] for k in ("FT1", "FT2", "FT3", "FT4"))
           for r in starts):
        raise RuntimeError("CF1-R1 condition did not fire")
    path = OUT / f"{arm}_s{seed}.json"
    if path.exists():
        raise FileExistsError("R1 already scored for this arm and seed")
    t0 = time.perf_counter()
    source = cf.ckpt(arm, seed)
    assert cf.weights(source)["recipe"] == "fresh"
    core, vocab = build(arm, seed, dev, source)
    data, counts = curriculum(vocab, seed, 8192)
    train = fit(core, data, counts, seed)
    core.eval()
    cf.save(dict(arm=arm, seed=seed, model=core.state_dict()), cf.WORK / f"cf1r_{arm}_s{seed}.pt")
    print(f"Trained boundary gates on {train['events']} events", flush=True)
    mk = factory(core, args.graph)
    facts = d3.Facts(vocab)
    names = cf.NATIVE_KEEP if core.native else d3.KEEP
    with torch.no_grad(), cf.keep_only(tuple(names) + HELD):
        test = cf.aggregate(d3.fact_tests(facts, mk, vocab, dev, seed, f"R1 {arm}{seed}"), d3.N_CASES)
    test["full_wipe"] = cf.immediate(facts, mk, vocab, dev, seed, wipe=True)
    old = score_old(core, mk, vocab, dev, seed)
    holdout = wording(facts, mk, vocab, dev, seed)
    assert holdout["ordinary_value"] == test["FT1_held_d0"]
    result = dict(arm=arm, seed=seed, train=train, facts=test, old=old, wording=holdout,
                  params=sum(p.numel() for p in core.parameters()), graph=args.graph,
                  seconds=round(time.perf_counter() - t0, 1))
    cf.write_json(result, path)
    print(holdout, flush=True)


def marks(row):
    r = cf.marks(dict(fresh=row, fixed=row["prior"], base=row["base"]))
    del r["D3c1"]
    r["FT5"] = r["FT5"] and cf.retained(row["old"], row["prior"]["old"])
    return r


def digest():
    lines = ["CF1-R1: learned holds for eight single-word fields. Extra event supervision.",
             "Scores are percentages except held bits. Each condition has 512 cases.",
             "Order: d0/1/2/6/12, made d0/1/2, new/old, other kept, unknown/invented/leaked,",
             "       restart/no restart/wipe, bits, rest, follow, exact ordinary/sixth, value sixth, d2 gain."]
    keys = ([f"FT1_held_d{i}" for i in (0, 1, 2, 6, 12)] + [f"FT1_made_d{i}" for i in range(3)]
            + ["FT2_newest", "FT2_old", "FT3_kept", "FT4_dont_know", "FT4_invented",
               "FT4_names_the_told_value", "FT6_after_restart", "FT6_same_without_restart", "full_wipe"])
    for arm in cf.ARMS:
        rows = cf.complete(OUT, arm, ("facts", "old", "wording"))
        refs = cf.complete(cf.OUT, arm, ("base", "fresh"))
        lines.append(f"\n{arm}: {rows[0]['params']:,} weights and biases plus fixed and fitted buffers")
        for row, ref in zip(rows, refs):
            row.update(prior=ref["fresh"], base=ref["base"])
            v = [row["facts"][k] for k in keys] + [row["old"][k] for k in cf.SKILL]
            v += [row["wording"][k] for k in ("ordinary_exact", "sixth_exact", "sixth_value")]
            change = [row["facts"][k] - row["prior"]["facts"][k] for k in keys[:5]]
            lines.append(f"{arm}{row['seed']} " + " ".join(f"{x:6.2f}" for x in v + [change[2]]))
            lines.append("   change over fresh d0/1/2/6/12: " + " ".join(f"{x:+.2f}" for x in change))
        pred = {"FT1", "FT2", "FT3", "FT6"} if arm == "M" else set(marks(rows[0]))
        lines += cf.verdicts(rows, marks, pred)
    text = "\n".join(lines) + "\n"
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text)


@torch.no_grad()
def cell_checks(core, vocab, graph, records):
    rows = records[len(records) // 3:len(records) // 3 + 3]
    x, _ = training_batch(core, rows)
    b = x.shape[0]
    par = layers(core, x)
    st = Stepper(core, b)
    replay = factory(core, graph)(b)
    base = (cf.native.NativeStepperV2 if core.native else rm.Stepper)(core.base, b, core.dev)
    key = "v3" if core.native else "h"
    live = []
    for i in range(x.shape[1]):
        ch = x[:, i]
        st.feed(ch)
        base.feed(ch)
        replay.feed(ch)
        live.append(st.st[key])
    diff = float((torch.stack(live, dim=1) - par).abs().max())
    assert diff < 0.0003, diff
    assert torch.allclose(st.st[key], base.st[key], atol=1e-5)
    # Changing the suffix cannot change past features.
    end = x.shape[1] // 2
    altered = x.clone()
    altered[:, end:] = core.dot
    assert torch.allclose(layers(core, altered)[:, :end], par[:, :end], atol=1e-4)
    old = {k: v.clone() for k, v in replay.st.items()}
    mask = torch.arange(b, device=x.device) > 0
    for step in (st, replay):
        step.feed(x[:, 0], mask)
    assert all(torch.equal(v[0], old[k][0]) for k, v in replay.st.items())
    for k in st.st:
        assert torch.allclose(st.st[k], replay.st[k], atol=1e-4, rtol=1e-4), k

    # Inject only the gate *events* for unit tests. The scored path must infer them.
    state = core.start(1)
    val = lambda x: torch.tensor([x], device=core.dev)
    for address, word in ((0, "Apple"), (1, "Dog"), (0, "Cat")):
        snap = state["charges"].clone()
        state.update(core.commit(state, val(core.space), val(address)))
        for c in vocab.encode(word + "."):
            state.update(core.commit(state, val(int(c)), val(-1)))
        assert state["filled"][0, address]
        assert torch.equal(state["charges"][0, 1 - address], snap[0, 1 - address])
        code = state["charges"][0, address]
        assert float(code.min()) >= 0 and float(code.max()) <= 1
        decoded = ((code - .5) @ (core.code - .5).T).argmax(-1)
        assert vocab.decode(decoded[:len(word)+1].tolist()) == word + "."
    snap = state["charges"].clone()
    for c in vocab.encode("A whole unrelated sentence."):
        state.update(core.commit(state, val(int(c)), val(-1)))
    assert torch.equal(snap, state["charges"])
    test = Stepper(core, 1)
    test.st = state
    with cf.keep_only(HELD):
        d3.restart(test, lambda b: Stepper(core, b), 1)
    assert torch.equal(snap, test.st["charges"])
    with cf.keep_only(()):
        d3.restart(test, lambda b: Stepper(core, b), 1)
    assert not test.st["filled"].any() and torch.all(test.st["charges"] == .5)
    print("Front-layer parallel error", diff, "hold, overwrite, isolation and wipe OK")


def check(args, dev):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.graph and dev != "cuda":
        raise ValueError("CUDA graph requested without CUDA")
    for arm in cf.ARMS:
        core, vocab = build(arm, 1, dev, None)
        rows, counts = curriculum(vocab, 1, 256)
        cell_checks(core, vocab, args.graph, rows)
        fit(core, rows, counts, 1, updates=1)
        print(arm, "finite gate update")
    skills = dict(zip(cf.SKILL, (1., 75., 75.)))
    record = {"facts": {**{f"FT1_{k}_d{i}": 90 for k in ("held", "made") for i in range(3)},
                        "FT2_newest": 91, "FT2_old": 0, "FT3_kept": 91, "FT4_dont_know": 91,
                        "FT4_invented": 4, "FT6_after_restart": 86}, "old": skills}
    assert all(marks(dict(record, prior=record, base=record)).values())
    for key in ("prior", "base"):
        row = dict(record, prior=record, base=record)
        row[key] = dict(record, old=dict(skills, follow_up_names_subject=78.01))
        assert not marks(row)["FT5"]
    print("R1 check PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--seed", type=int, choices=cf.SEEDS, default=1)
    ap.add_argument("--arm", choices=cf.ARMS, default="M")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--gpu-mem-gb", type=float, default=4.8)
    a = ap.parse_args()
    if a.cmd == "digest":
        digest()
    elif a.cmd == "check":
        check(a, cf.setup(a))
    else:
        run(a, cf.setup(a))
