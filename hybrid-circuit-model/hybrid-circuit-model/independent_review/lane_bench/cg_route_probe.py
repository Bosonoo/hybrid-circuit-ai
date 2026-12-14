"""CF4. Passive inspection of the read decision on the saved R1 wording cases."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_stream_check as stream
import cg_hold_revision as rev

cf, d3, d4, rm = rev.cf, rev.d3, rev.d4, rev.rm
OUT = HERE / "results" / "cg_route_probe"
FORMS = ("ordinary", "sixth")


def choose(logits):
    """Same threshold and label order as the frozen gate, at an answer colon."""
    confidence, label = torch.softmax(logits, -1).max(-1)
    ok = (confidence >= .72) & (label >= rev.QUERY) & (label < rev.READ)
    return torch.where(ok, label - rev.QUERY, -1)


def decisions(core, state):
    """Counterfactual read decisions only. No state mutation or decoding."""
    tr = state["trace"]
    shared = state["v3" if core.native else "h"]
    x = rev.features(tr, shared, core.native)
    split = rev.STAGES * core.V
    no_shared = x.clone()
    no_shared[:, split:] = 0
    no_trace = x.clone()
    no_trace[:, :split] = 0
    return {name: choose(core.boundary(z)).tolist() for name, z in (
        ("normal", x), ("no_shared", no_shared), ("no_trace", no_trace)
    )}


def inspect_words(core, vocab, state, cases):
    """Check presence, every letter and stop. Only the scorer knows the target."""
    n = len(cases)
    expected = np.full((n, rev.LETTERS + 1), -1, dtype=np.int64)
    for j, (_, word) in enumerate(cases):
        ids = vocab.encode(word + ".")
        assert 1 < len(ids) <= rev.LETTERS + 1
        expected[j, :len(ids)] = ids
    labels = torch.as_tensor(expected, device=core.dev)
    slot = torch.tensor([s for s, _ in cases], device=core.dev)
    row = torch.arange(n, device=core.dev)
    same = (state["charges"][row, slot] == core.code[labels.clamp_min(0)]).all(-1)
    return (state["filled"][row, slot] & (same | (labels < 0)).all(-1)).tolist()


def classify(target, tell, intact, field, audit, mention, exact):
    correct = field == target
    ready = intact and correct
    flags = dict(n=True, tell=tell, stored=intact, right=correct,
                 none=field < 0, wrong=field >= 0 and not correct,
                 ready=ready, ready_exact=ready and exact, value=mention, exact=exact,
                 miss_storage=not exact and not intact,
                 miss_route=not exact and intact and not correct,
                 miss_after=not exact and ready, different=audit["normal"] != field)
    for k in ("no_shared", "no_trace"):
        flags[k] = audit[k] == target
        flags[k + "_none"] = audit[k] < 0
        flags[k + "_wrong"] = audit[k] >= 0 and audit[k] != target
    assert sum(flags[k] for k in ("right", "none", "wrong")) == 1
    assert sum(flags[k] for k in ("miss_storage", "miss_route", "miss_after", "exact")) == 1
    return {k: int(v) for k, v in flags.items()}


@torch.no_grad()
def observe(core, vocab, seed, graph):
    mk, dev = rev.factory(core, graph), core.dev
    facts = d3.Facts(vocab)
    rng = np.random.default_rng(55_000 + seed)
    cases = []
    for _ in range(d3.N_CASES):
        s = int(rng.integers(rev.FIELDS))
        cases.append((s, facts.value(rng, s, "held")))
    tells = [facts.tell(s, v) for s, v in cases]
    results = {}
    for tag in FORMS:
        qs = [facts.ask(s) if tag == "ordinary" else d4.MORE_ASK[s][1] for s, _ in cases]
        gen = torch.Generator(device=dev).manual_seed(77_000 + seed)
        # Same calls, order, batch size, gap and random streams as d3.converse.
        st = mk(len(cases))
        rm.feed_question(st, vocab, tells, dev, 0)
        rm.say(st, vocab, dev, gen)
        tell = inspect_words(core, vocab, st.st, cases)
        rm.next_turn(st, vocab, qs, dev, 50)
        stored = inspect_words(core, vocab, st.st, cases)
        actual = st.st["active"].tolist()
        audits = decisions(core, st.st)
        said = rm.say(st, vocab, dev, gen)
        total, fields = Counter(), [Counter() for _ in range(rev.FIELDS)]
        assert len(said) == len(cases)
        for i, ((s, word), (reply, _)) in enumerate(zip(cases, said)):
            audit = {k: v[i] for k, v in audits.items()}
            counts = classify(s, tell[i], stored[i], actual[i], audit, d3.has(reply, word),
                              reply == facts.ans(s, word))
            fields[s].update(counts)
            total.update(counts)
        assert min(f["n"] for f in fields) > 0
        results[tag] = dict(total=total, fields=fields)
    return results


def agree(t, reference, form):
    return t["different"] == 0 and all(
        100 * t[k] / t["n"] == reference[form + "_" + k] for k in ("value", "exact"))


def marks(row):
    x, y = [row["forms"][tag]["total"] for tag in FORMS]
    misses = y["n"] - y["exact"]
    return dict(
        P0=all(agree(row["forms"][k]["total"], row["reference"], k) for k in FORMS),
        P1=all(100 * t["stored"] >= 95 * t["n"] for t in (x, y)),
        P2=misses > 0 and 100 * y["miss_route"] >= 75 * misses,
        P3=all(t["ready"] > 0 and 100 * t["ready_exact"] >= 90 * t["ready"] for t in (x, y)),
        P4=100 * (x["right"] - x["no_shared"]) >= 10 * x["n"],
        P5=100 * (x["right"] - x["no_trace"]) >= 10 * x["n"])


def run(a, dev):
    path = OUT / f"{a.arm}_s{a.seed}.json"
    if path.exists():
        raise FileExistsError("Already scored this frozen snapshot")
    ref = json.loads((rev.OUT / path.name).read_text(encoding="utf-8"))
    assert (ref["arm"], ref["seed"], ref["graph"]) == (a.arm, a.seed, a.graph)
    start = time.perf_counter()
    core, vocab = stream.load_snapshot(a.arm, a.seed, "r1", dev)
    forms = observe(core, vocab, a.seed, a.graph)
    row = dict(arm=a.arm, seed=a.seed, forms=forms, reference=ref["wording"], graph=a.graph,
               seconds=round(time.perf_counter() - start, 2))
    cf.write_json(row, path)
    print(path.name, marks(row))


def ratio(k, n):
    return f"{100*k/n:.2f}%" if n else "n/a"


def digest():
    lines = ["CF4: frozen R1. Same 512 cases as the wording test, counts unless marked %.",
             "tell/stored, right/none/wrong, value/exact, misses: storage/selection/after both,",
             "selection misses as % of errors, exact % when ready, no shared/right-none-wrong,",
             "no trace/right-none-wrong, recomputed read disagrees."]
    for arm in cf.ARMS:
        rows = cf.complete(OUT, arm, ("forms", "reference"))
        for r in rows:
            for tag in FORMS:
                t = r["forms"][tag]["total"]
                a = " ".join(str(t[k]) for k in ("tell", "stored", "right", "none", "wrong", "value",
                                                 "exact", "miss_storage", "miss_route", "miss_after"))
                b = " ".join(str(t[k]) for k in ("no_shared", "no_shared_none", "no_shared_wrong",
                                                 "no_trace", "no_trace_none", "no_trace_wrong", "different"))
                lines.append(f"{arm}{r['seed']} {tag:8s} {a} "
                             f"{ratio(t['miss_route'],t['n']-t['exact'])} "
                             f"{ratio(t['ready_exact'],t['ready'])} {b}")
        lines.extend(cf.verdicts(rows, marks, {"P0", "P1", "P2", "P3", "P5"}))
    text = "\n".join(lines) + "\n"
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text)

@torch.no_grad()
def check(a, dev):
    # Non-scored unit checks. No R1 weights or scored inputs.
    scores = torch.zeros(5, rev.READ + 1, device=dev)
    scores[0, rev.QUERY:rev.QUERY+2] = 20
    scores[1, rev.QUERY] = 3
    scores[2, rev.QUERY+3] = 4
    scores[3, rev.WRITE] = 20
    scores[4, rev.READ] = 20
    assert choose(scores).tolist() == [-1, -1, 3, -1, -1]
    audit = dict(normal=-1, no_shared=0, no_trace=2)
    for field in (-1, 0, 1):
        for ok in (True, False):
            r = classify(0, True, ok, field, audit, False, False)
            assert r["miss_route"] == int(ok and field != 0)
            assert r["miss_after"] == int(ok and field == 0)
            assert r["miss_storage"] == int(not ok)
    for arm in cf.ARMS:
        core, vocab = rev.build(arm, 1, dev, None)
        core.eval()
        # Artificial decision to exercise both the observed state and scorer.
        core.boundary.weight.zero_()
        core.boundary.bias.zero_()
        core.boundary.bias[rev.QUERY+2] = 15
        st = rev.factory(core, a.graph)(2)
        rm.feed_question(st, vocab, ["Example?", "Test?"], dev, 0)
        trace = st.st["trace"].clone()
        active = st.st["active"].tolist()
        assert active == [2, 2] and all(v == active for v in decisions(core, st.st).values())
        assert torch.equal(trace, st.st["trace"])
        st.feed(torch.full((2,), core.nl, device=dev), torch.tensor([True, False], device=dev))
        assert st.st["active"].tolist() == [-1, 2]
        cases = [(2, "Cat"), (1, "Cat")]
        for j in range(2):
            st.st["charges"][j, 2, :4] = core.code[torch.as_tensor(vocab.encode("Cat."), device=dev)]
            st.st["filled"][j, 2] = True
        assert inspect_words(core, vocab, st.st, cases) == [True, False]
        st.st["charges"][0, 2, 3].fill_(.5)
        assert not any(inspect_words(core, vocab, st.st, cases))
        st.st["charges"][0, 2, 3] = core.code[core.dot]
        st.st["filled"][0, 2] = False
        assert not any(inspect_words(core, vocab, st.st, cases))
        st.st["filled"][0, 2] = True
        st.st["charges"][0, 2, 0] = core.code[core.dot]
        assert not any(inspect_words(core, vocab, st.st, cases))
        print(arm, "CF4 checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--seed", type=int, choices=cf.SEEDS, default=1)
    ap.add_argument("--arm", choices=cf.ARMS, default="M")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--gpu-mem-gb", type=float, default=4.8)
    opts = ap.parse_args()
    if opts.cmd == "digest":
        digest()
    else:
        device = cf.setup(opts)
        if opts.graph and device != "cuda":
            raise ValueError("CUDA graph requested without CUDA")
        (check if opts.cmd == "check" else run)(opts, device)
