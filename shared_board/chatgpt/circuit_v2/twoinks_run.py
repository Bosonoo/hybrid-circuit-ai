"""TWOINKS paired paths on all frozen WRITEBACK endpoints.
No changes to live weights or to earlier exams. No hidden label in any input.
"""
import argparse
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import writeback_exam as exam
import writeback_public as a
from writeback_exam import tr, c, base, cell, order

BUDGET = 4500


def root(folder):
    result = tr.external(folder)/"v2twoinks31"
    result.mkdir(exist_ok=True)
    assert result.resolve() == result
    return result


def guard(folder, start, prior):
    assert sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) <= 200*2**20
    return tr.check(folder, start, prior, BUDGET)


def sources(core, pen, marker, token):
    """An emitted station controls two separate additive feedback terms and a stored value."""
    value, direct, contact = cell.write(core, pen, marker, token)
    now = pen(contact, value)
    assert direct.shape == now.shape == value[:, None].shape
    return direct, now, value


def choose(own, other, mask):
    assert 0 <= mask < 8
    return tuple(other[j] if (1 << j) & mask else own[j] for j in range(3))


def version():
    return {k: base.sha(HERE/(k+".py")) for k in
            ("twoinks_run", "writeback_exam", "writeback_public", "twoinks_count", "twoinks_export")}


@torch.no_grad()
def sweep(core, pen, part, previous, reverse, watch):
    # Keep the natural batch size and order convention of the original panel.
    pairs = c.exams()[part]
    n = len(pairs)
    index = order(range(n), reverse)
    mate = torch.arange(n) ^ 1
    assert all(index[j] ^ 1 == index[j ^ 1] for j in range(n))
    a1 = [c.HELD[pairs[j][0]] for j in index]
    a2 = [c.HELD[pairs[j][1]] for j in index]
    initial = torch.tensor([(u+1, v+24, 47) for u, v, _ in a1])
    origin = torch.tensor([u+1 for u, _, _ in a2])
    service = torch.tensor([v+24 for _, v, _ in a2])
    marker = initial[:, 2]
    z, state = core(initial)
    emitted, first, _ = cell.verdict(z)
    assert previous["rows"] and len(previous["rows"]) == n
    for j, y, v in zip(index, emitted.tolist(), first.tolist(), strict=True):
        assert (y, v) == (previous["rows"][j]["sent"], previous["rows"][j]["first"])
    own = sources(core, pen, marker, emitted+1)
    old_tail, held = cell.commit(core, pen, state, marker, emitted+1)
    snapshot = base.digest((state, own, old_tail, held))
    assert torch.equal(held, own[2])
    refs = (torch.zeros_like(origin), origin, origin[mate])
    requests = [torch.stack((u, service, marker), 1) for u in refs]
    data = torch.full((8, 3, 23, n), -2, dtype=torch.long)
    minimum = None
    for d in order(c.RANGE, reverse):
        watch()
        token = torch.full_like(emitted, d+1)
        donor = sources(core, pen, marker, token)
        coherent, known = cell.commit(core, pen, state, marker, token)
        assert torch.equal(known, donor[2])
        # L is downstream of this advance. Store exactly four pre-query states.
        memory = {}
        for bits in order(range(4), reverse):
            e, w, _ = choose(own, donor, bits)
            memory[bits] = cell.advance(core, state, e+w)[1]
        assert base.digest(memory[0]) == base.digest(old_tail)
        assert base.digest(memory[3]) == base.digest(coherent)
        for bits in order(range(8), reverse):
            field = choose(own, donor, bits)[2]
            for q in order(range(3), reverse):
                score = cell.follow(core, pen, memory[bits & 3], field, requests[q])
                _, verdict, gap = cell.verdict(score)
                g = float(gap.min())
                minimum = g if minimum is None else min(minimum, g)
                data[bits, q, d] = verdict
        assert base.digest((state, own, old_tail, held)) == snapshot
    assert ((data >= -1) & (data <= 22)).all()
    result = [None]*n
    for j, vals in zip(index, data.permute(3, 0, 1, 2).reshape(n, -1).tolist(), strict=True):
        result[j] = "".join(a.code(v) for v in vals)
    return dict(rows=result, gap=minimum)


def records(folder):
    previous = exam.ready(folder)
    one = base.read(folder/"exam.json")["proof"]
    assert one == base.read(folder/"repeat.json")["proof"]
    assert one["plans"] == previous and one["paths"] == tr.version()
    assert one["examiner"] == base.sha(HERE/"writeback_exam.py")
    assert one["panels"] == c.c.seal(c.exams())
    return one


def main():
    start = time.monotonic()
    tr.setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--elapsed", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    opts = parser.parse_args()
    assert 0 <= opts.elapsed < BUDGET
    prior, folder = tr.directory(opts.work), root(opts.work)
    watch = lambda: guard(folder, start, opts.elapsed)
    old = records(prior)
    path = folder/("repeat.json" if opts.reverse else "exam.json")
    if opts.reverse:
        assert base.read(folder/"exam.json")["clock"] <= opts.elapsed
    assert not path.exists()
    results = {}
    for i in order(c.SEEDS, opts.reverse):
        core = tr.parent(opts.parents, i)
        for arm in order(exam.MODES, opts.reverse):
            key = f"{i}_{arm}"
            control = old["results"][key]
            pen = exam.loaded(prior, i, arm, core)
            assert control["model"] == base.digest(pen.state_dict())
            q = {part: sweep(core, pen, part, control[part], opts.reverse, watch)
                 for part in order(c.PANELS, opts.reverse)}
            assert base.digest(core.state_dict()) == tr.NETWORKS[i-1]
            assert control["model"] == base.digest(pen.state_dict())
            results[key] = dict(q, writer=control["model"])
            print("TWOINKS", path.stem, i, arm, c.c.seal(q)[:12], round(watch(), 2), flush=True)
    proof = dict(previous=c.c.seal(old), scripts=version(), results=results)
    if opts.reverse:
        assert proof == base.read(folder/"exam.json")["proof"]
    base.save(path, dict(clock=watch(), proof=proof))


if __name__ == "__main__":
    main()
