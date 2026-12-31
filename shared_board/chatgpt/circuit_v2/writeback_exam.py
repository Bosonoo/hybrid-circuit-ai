"""Post-cohort forward and reversed-order WRITEBACK examinations."""
import argparse
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grover_run as base
import writeback_cases as c
import writeback_cell as cell
import writeback_train as tr

MODES = ("null", *c.ARMS)


def order(xs, reverse):
    return list(xs)[::-1] if reverse else xs


def loaded(root, i, arm, core):
    pen, opt = tr.startpoint(i, core)
    if arm != "null":
        d = tr.trials(root, i, arm)
        cfg = tr.settings(core, pen, i, arm)
        fit = base.read(d/"fit.json")["proof"]
        assert cfg == fit["config"] and len(fit["trace"]) == 12
        k = base.read(d/"check.json")["proof"]
        assert k["fit"] == c.c.seal(fit) and k["steps"] == c.c.seal(fit["trace"][1:-1])
        assert tr.load(d/"step4096.pt", cfg, pen, opt, 4096) == fit["trace"][-1]
        assert k["final"] == base.digest(pen.state_dict())
    return pen.eval()


def ready(root):
    check = base.read(root/"check.json")
    fit = base.read(root/"fit.json")
    assert 0 < fit["clock"] <= check["clock"] <= tr.FIT_LIMIT and check["hashes"] == fit["hashes"]
    observed = {}
    for i in c.SEEDS:
        for arm in c.ARMS:
            d = tr.trials(root, i, arm)
            item = base.read(d/"check.json")["proof"]
            assert item["fit"] == c.c.seal(base.read(d/"fit.json")["proof"])
            observed[d.name] = item["fit"]
    assert observed == check["hashes"]
    return c.c.seal(observed)


@torch.no_grad()
def panel(core, pen, part, reverse=False):
    """No oracle feeds the first answer. Diagnostic interventions start later."""
    rows = c.exams()[part]
    n = len(rows)
    ids = order(range(n), reverse)
    mate = torch.arange(n) ^ 1
    assert all(ids[j] ^ 1 == ids[j ^ 1] for j in range(n))
    left = [c.HELD[rows[j][0]] for j in ids]
    right = [c.HELD[rows[j][1]] for j in ids]
    first = torch.tensor([(u+1, v+24, 47) for u, v, _ in left])
    origin = torch.tensor([u for u, _, _ in right])
    service = torch.tensor([v+24 for _, v, _ in right])
    marker = first[:, 2]
    z, hidden = core(first)
    actual, accepted, gap = cell.verdict(z)
    tail, live = cell.commit(core, pen, hidden, marker, actual+1)
    before = base.digest((hidden, live, tail))
    out = {j: dict(sent=int(w), first=int(f)) for j, w, f in
           zip(ids, actual.tolist(), accepted.tolist(), strict=True)}
    def question(label):
        return torch.stack((label, service, marker), 1)

    tickets = dict(refer=question(torch.zeros(n, dtype=torch.long)),
                   name=question(origin+1), redirect=question(origin[mate]+1))
    smallest = float(gap.min())
    def ask(req, field):
        nonlocal smallest
        z = cell.follow(core, pen, tail, field, req)
        _, score, margin = cell.verdict(z)
        smallest = min(smallest, float(margin.min()))
        return score.tolist()

    for branch in order(c.BRANCHES, reverse):
        for intervention in order(("own", "swap"), reverse):
            field = live if intervention == "own" else live[mate]
            for j, val in zip(ids, ask(tickets[branch], field), strict=True):
                out[j][branch+"_"+intervention] = val

    # Generate donor vectors using the real learned write. With the same
    # marker, embedding index and width, this is an isolated first write.
    distinct = None
    if part == "onward":
        calibration = {}
        for d in order(c.RANGE, reverse):
            x = torch.full_like(actual, d + 1)
            value = cell.write(core, pen, marker, x)[0]
            assert torch.equal(value, value[:1].expand_as(value))
            assert torch.equal(live[actual == d], value[actual == d])
            calibration[d] = value
        distinct = len({base.digest(x[0]) for x in calibration.values()})
        for row in out.values():
            for key in c.SWEEPS:
                row[key] = [None]*23
        for key in order(c.SWEEPS, reverse):
            for d in order(c.RANGE, reverse):
                if key == "recall":
                    vals = ask(tickets["refer"], calibration[d])
                elif key == "visible":
                    vals = ask(question(torch.full_like(origin, d+1)), live)
                else:
                    assert key == "interfere"
                    vals = ask(tickets["name"], calibration[d])
                for j, val in zip(ids, vals, strict=True):
                    out[j][key][d] = val
        for j in range(n):
            r = out[j]
            a = c.HELD[rows[j][0]][2]
            other = c.HELD[rows[j ^ 1][0]][2]
            assert r["recall"][r["sent"]] == r["refer_own"]
            assert r["recall"][out[j ^ 1]["sent"]] == r["refer_swap"]
            assert r["visible"][a] == r["name_own"] and r["visible"][other] == r["redirect_own"]
            assert r["interfere"][r["sent"]] == r["name_own"]
            assert r["interfere"][out[j ^ 1]["sent"]] == r["name_swap"]
    assert base.digest((hidden, live, tail)) == before
    return dict(rows=[out[j] for j in range(n)], gap=smallest, distinct=distinct)


def main():
    start = time.monotonic()
    tr.setup()
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("parents", type=Path)
    args.add_argument("work", type=Path)
    args.add_argument("--reverse", action="store_true")
    args.add_argument("--elapsed", type=int, default=0)
    a = args.parse_args()
    assert a.elapsed >= 0
    root = tr.directory(a.work)
    def guard():
        return tr.check(root, start, a.elapsed, tr.EXAM_LIMIT)
    cohort = ready(root)
    path = root/("repeat.json" if a.reverse else "exam.json")
    if a.reverse:
        assert base.read(root/"exam.json")["clock"] <= a.elapsed
    assert not path.exists()
    results = {}
    for i in order(c.SEEDS, a.reverse):
        core = tr.parent(a.parents, i)
        for arm in order(MODES, a.reverse):
            guard()
            pen = loaded(root, i, arm, core)
            result = {name: panel(core, pen, name, a.reverse) for name in order(c.PANELS, a.reverse)}
            result["model"] = base.digest(pen.state_dict())
            results[f"{i}_{arm}"] = result
            assert base.digest(core.state_dict()) == tr.NETWORKS[i-1]
            print("WRITEBACK", path.stem, i, arm, c.c.seal(result)[:16], round(guard(), 2), flush=True)
    proof = dict(plans=cohort, paths=tr.version(), examiner=base.sha(Path(__file__)),
                 panels=c.c.seal(c.exams()), results=results)
    if a.reverse:
        assert proof == base.read(root/"exam.json")["proof"]
    base.save(path, dict(clock=guard(), proof=proof))


if __name__ == "__main__":
    main()
