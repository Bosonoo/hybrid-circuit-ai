"""Partner-answer interventions on the frozen SPLITINK endpoints.

The questions are supplied to the model as embedding indices only.
A and B are additive examiner reconstructions. Never feed their outputs
back into the transition. All answers to the first question are live.
"""
from pathlib import Path
import argparse
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splitink_train as train
from splitink_train import base, cell, c, f, tr
from twoinks_run import sources, choose


def step(core, hidden, x):
    """Return the last pre-normalisation residual, with no reset."""
    active = torch.zeros((*x.shape[:2], 1), device=x.device, dtype=torch.bool)
    for layer, pair in zip(core.layers, hidden, strict=True):
        x, _ = layer(x, pair, active)
    return x


def additive(a, b, zero):
    return a.double() + b.double() - zero.double()


def extrapolate(core, logits, hidden):
    score = additive(logits[1], logits[4], logits[0])
    last = additive(hidden[1], hidden[4], hidden[0]).to(hidden[0].dtype)
    return score, cell.read(core, last)


def inputs(cards):
    initial = torch.tensor([(x+1, s+24, 47) for x, s, *_ in cards])
    origin = torch.tensor([y+1 for _, _, y, _, _ in cards])
    service = torch.tensor([t+24 for _, _, _, t, _ in cards])
    marker = initial[:, -1]
    mate = torch.arange(len(cards)) ^ 1
    queries = [torch.stack((u, service, marker), 1)
               for u in (torch.zeros_like(origin), origin, origin[mate])]
    return initial, marker, queries, mate


def collect(core, pen, initial, marker, queries, mate, reverse, null, watch):
    """Produce the ten predictions on all questions before scoring."""
    n = len(mate)
    z, state = core(initial)
    emit, first, gap = cell.verdict(z)
    answer = emit+1
    recipient = sources(core, pen, marker, answer)
    donor = sources(core, pen, marker, answer[mate])
    for a, b in zip(recipient, donor, strict=True):
        assert torch.equal(a[mate], b)
    for bits in range(8):
        self_patch = choose(recipient, recipient, bits)
        assert all(a is b for a, b in zip(recipient, self_patch, strict=True))
    old = base.digest((state, recipient, donor))
    own_tail, own_value = cell.commit(core, pen, state, marker, answer)
    other_tail, other_value = cell.commit(core, pen, state, marker, answer[mate])
    assert torch.equal(own_value, recipient[2]) and torch.equal(other_value, donor[2])
    tails = {}
    for bits in c.order(range(4), reverse):
        e, w, _ = choose(recipient, donor, bits)
        tails[bits] = cell.advance(core, state, e+w)[1]
    assert base.digest(tails[0]) == base.digest(own_tail)
    assert base.digest(tails[3]) == base.digest(other_tail)
    scores = torch.full((10, 3, n, 23), float("nan"), dtype=torch.float64)
    code = torch.full((10, 3, n), -5, dtype=torch.int64)
    minimum = float(gap.min())
    for q in c.order(range(3), reverse):
        watch()
        request = queries[q]
        prompt = cell.drive(core, request)
        contacts = pen.contact(prompt)
        hidden, logits = {}, {}
        for bits in c.order(range(8), reverse):
            e, w, value = choose(recipient, donor, bits)
            trial = prompt + pen(contacts, value)
            h = step(core, tails[bits & 3], trial)
            logits[bits] = cell.read(core, h)
            if bits in (0, 1, 4):
                hidden[bits] = h
            if bits in (0, 4, 7):
                ref = cell.follow(core, pen, other_tail if bits == 7 else own_tail,
                                  own_value if bits == 0 else other_value, request)
                assert torch.equal(ref, logits[bits])
                if bits != 4:
                    ref2 = cell.second(core, pen, state, marker,
                                       answer if bits == 0 else answer[mate], request)
                    # Parallel four-step and serial 1+3 scans may round differently.
                    assert torch.equal(cell.verdict(ref2)[1], cell.verdict(ref)[1])
        logits[8], logits[9] = extrapolate(core, logits, hidden)
        for b in c.order(range(10), reverse):
            _, verdict, look = cell.verdict(logits[b])
            scores[b, q] = logits[b]
            code[b, q] = verdict
            minimum = min(minimum, float(look.min()))
    assert torch.isfinite(scores).all() and code.min() >= -1
    assert old == base.digest((state, recipient, donor))
    if null:
        for b in range(8):
            assert torch.equal(scores[b], scores[b & 1])
        assert torch.equal(scores[8], scores[1]) and torch.equal(scores[9], scores[1])
    return z, emit, first, scores, code, minimum


def score(cards, result, reverse):
    """Labels only enter this step. Reindex the reversed run for hashing."""
    z, emit, first, scores, code, minimum = result
    if reverse:
        z, emit, first = (v.flip(0) for v in (z, emit, first))
        scores, code = scores.flip(2), code.flip(2)
    y = torch.tensor([r[-1] for r in cards])
    n = len(y)
    ix = torch.arange(n)
    diff = scores[:, 0, ix, y[ix ^ 1]] - scores[:, 0, ix, y]
    diffs = (1e6*diff).round().long().T.tolist()
    choices = code.permute(2, 0, 1).reshape(n, -1).tolist()
    items = [dict(sent=int(emit[j]), first=int(first[j]), paths=choices[j], margin=diffs[j])
             for j in range(n)]
    return dict(items=items, logits=base.digest((z, scores)), gap=minimum,
                largest=float((scores[5]-scores[8]).abs().max()))


@torch.no_grad()
def exam(core, pen, k, reverse, null, watch):
    panels = {}
    for panel in c.order(c.PANELS, reverse):
        cards = c.questions(k, panel)
        xs = inputs(c.order(cards, reverse))
        answers = collect(core, pen, *xs, reverse, null, watch)
        panels[panel] = score(cards, answers, reverse)
    return panels


def version():
    return {name: f.filehash(HERE/(name+".py"))
            for name in ("splitink_exam", "splitink_count", "splitink_export",
                         "twoinks_run", "splitink_cases", "splitink_train")}


def main():
    begin = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parents", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    assert a.elapsed >= 0
    tr.setup()
    root = train.directory(a.work)
    known = base.read(root/"check.json")
    assert known["hashes"] == base.read(root/"fit.json")["hashes"] and len(known["hashes"]) == 18
    dest = root/("repeat.json" if a.reverse else "exam.json")
    assert not dest.exists()
    if a.reverse:
        assert base.read(root/"exam.json")["clock"] <= a.elapsed

    def watch():
        return tr.check(root, begin, a.elapsed, train.EXAM)

    data = {}
    for k, i in c.order(c.jobs(), a.reverse):
        core = train.parent(a.parents, k, i)
        for arm in c.order(c.MODELS, a.reverse):
            name = f"{k}_{i}_{arm}"
            if arm == "null":
                pen = cell.model(core, i).eval()
            else:
                d = train.trials(root, k, i, arm)
                pen = train.restore(d, core, k, i, arm)
                assert known["hashes"][name] == base.read(d/"check.json")["fit"]
            model = base.digest(pen.state_dict())
            study = exam(core, pen, k, a.reverse, arm == "null", watch)
            assert base.digest(pen.state_dict()) == model
            assert base.digest(core.state_dict()) == train.known()[k, i]
            data[name] = dict(table=k, seed=i, arm=arm, model=model, panels=study)
            print(name, f.signature(study)[:12], round(watch(), 1), flush=True)
    result = dict(parents=known["hashes"], scripts=version(), data=data)
    if a.reverse:
        assert base.read(root/"exam.json")["proof"] == result
    base.save(dest, dict(clock=watch(), proof=result))


if __name__ == "__main__":
    main()
