"""Exact terminal dot products from the frozen SPLITINK procedure."""
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import splitink_exam as ex
import splitink_count as public
from splitink_exam import train, base, f, tr, cell, c
import scorehull as h
from scorehull import Clock


def dyadic(matrix):
    """Return the entire matrix times ONE positive power of two."""
    pairs = [[a.as_integer_ratio() for a in row] for row in matrix]
    scale = max(p for row in pairs for _, p in row)
    assert all(scale % p == 0 for row in pairs for _, p in row)
    return [[a*(scale//p) for a, p in row] for row in pairs]


def cross(d, prefix, vectors):
    for i, j in h.TRI:
        d[f"{prefix}{i}{j}"] = h.m.linear(vectors[i], vectors[j])


def matrix(item, rivals, residuals, embeddings):
    """Anonymous integer contractions only. Rival IDs index omitted-target arrays."""
    target = item["goal"]
    assert len(residuals) == 4 and len(embeddings) == 23 and target in range(23)
    assert len(rivals) == len(set(rivals)) <= 4 and all(r in range(22) for r in rivals)
    assert all(len(v) == cell.D for v in embeddings)
    scaled = [dyadic([v])[0] for v in residuals]
    e = dyadic(embeddings)
    b = [[u-v for u, v in zip(e[target], vec, strict=True)]
         for k, vec in enumerate(e) if k != target]
    row = dict(item)
    for j, k in enumerate(rivals+(-1,)*(4-len(rivals))):
        row[f"r{j}"] = k
    cross(row, "g", scaled)
    cross(row, "b", [b[r] for r in rivals] if len(rivals) == 4 else [[0]]*4)
    for i, v in enumerate(b):
        for k, y in enumerate(scaled):
            row[f"x{i}_{k}"] = h.m.linear(v, y)
    return row


def reference(core, pen, tag, cards, answers, reverse, known):
    initial, marker, queries, mate = ex.inputs(c.order(cards, reverse))
    z, state = core(initial)
    answer = cell.verdict(z)[0]+1
    recipient = ex.sources(core, pen, marker, answer)
    donor = ex.sources(core, pen, marker, answer[mate])
    prompt = cell.drive(core, queries[0])
    contacts = pen.contact(prompt)
    hidden = {}
    for bits in c.order((0, 1, 4, 5), reverse):
        e, w, value = ex.choose(recipient, donor, bits)
        tail = cell.advance(core, state, e+w)[1]
        x = ex.step(core, tail, prompt + pen(contacts, value))
        assert x.dtype == torch.float32 and core.embedding.weight.dtype == x.dtype
        assert torch.equal(cell.read(core, x).double(), answers[3][bits, 0])
        hidden[bits] = (x.flip(0) if reverse else x)[:, -1].tolist()
    if tag["arm"] == "null":
        assert hidden[0] == hidden[4] and hidden[1] == hidden[5]
    embeddings = core.embedding.weight[1:24].tolist()
    out = {}
    for j in c.order(range(len(cards)), reverse):
        key = (*h.s.site(tag), j)
        if key in known:
            _, rivals = known.pop(key)
            goal = cards[j ^ 1][-1]
            item = dict(**tag, j=j, goal=goal)
            out[j] = matrix(item, rivals, [hidden[b][j] for b in (0, 1, 4, 5)], embeddings)
    return [out[k] for k in sorted(out)]


@torch.no_grad()
def score(parents, work, reverse, watch):
    root = train.directory(work)
    known = base.read(root/"check.json")
    assert known["hashes"] == base.read(root/"fit.json")["hashes"]
    assert len(known["hashes"]) == 18
    records = public.r.rows("runs", "splitink")
    reports = {(int(r["table"]), int(r["seed"]), r["arm"], r["panel"]): r for r in records}
    assert len(reports) == len(records) == 54
    groups = {}
    selected = h.selection()
    for k, i in c.order(c.jobs(), reverse):
        # The trusted loader reproduces ten *training* updates on a
        # temporary copy before restoring the frozen 32,000 endpoint.
        with torch.enable_grad():
            core = train.parent(parents, k, i)
        assert not torch.is_grad_enabled() and not core.training
        assert all(x.grad is None and not x.requires_grad for x in core.parameters())
        for a in c.order(c.MODELS, reverse):
            if a == "null":
                pen = cell.model(core, i).eval()
            else:
                d = train.trials(root, k, i, a)
                pen = train.restore(d, core, k, i, a)
                assert known["hashes"][f"{k}_{i}_{a}"] == base.read(d/"check.json")["fit"]
            for p in c.order(c.PANELS, reverse):
                watch()
                key = (k, i, a, p)
                old = reports.pop(key)
                assert old["writer"] == base.digest(pen.state_dict())
                assert old["version"] == f.signature(ex.version())
                cards = c.questions(k, p)
                answers = ex.collect(core, pen, *ex.inputs(c.order(cards, reverse)),
                                     reverse, a == "null", watch)
                stats = ex.score(cards, answers, reverse)
                assert old["logits"] == stats["logits"]
                assert old["items"] == f.signature(stats["items"])
                assert old["writer"] == base.digest(pen.state_dict())
                assert train.known()[k, i] == base.digest(core.state_dict())
                tag = dict(table=k, seed=i, arm=a, panel=p)
                groups[key] = reference(core, pen, tag, cards, answers, reverse, selected)
        print("Checks", k, i, len(groups), round(watch(), 2), flush=True)
    assert not selected and not reports and len(groups) == 54
    return [x for key in sorted(groups) for x in groups[key]]


def main():
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parents", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--elapsed", type=int, default=0)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--reverse", action="store_true")
    a = cli.parse_args()
    assert __debug__ and sys.flags.isolated and not (a.write and a.reverse)
    tr.setup()
    watch = Clock(start, a.elapsed)
    rows = score(a.parents, a.work, a.reverse, watch)
    assert len(rows) == 3822
    h.output("matrix", rows, 165, a.write)
    print("SCOREHULL", len(rows), "sets of 22 contrasts", round(watch(), 2), flush=True)


if __name__ == "__main__":
    main()
