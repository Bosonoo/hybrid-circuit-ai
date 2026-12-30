"""Fresh-process evaluation for ROWLOAD. No language weights and no device interface."""
from hashlib import sha256
import json
import time
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import rowload_fit as fit
import rowload as rl
import rowload_proof as proof
import foothold_lp as lp
import dovetail_cell as dc
from dovetail_cases import deck
from dovetail_sense import targets
from book_train import signature, store
from rowload_fit import dt

N = 288
UNIT = proof.UNIT
TOL = proof.TOL


def cert(b, truth):
    mat = lp.margin_matrix(b, truth)
    q, p, _, _, _ = lp.solve(mat)
    boxes = proof.directed(b, truth)
    lo, hi = proof.enclose(boxes, q, p)
    return lo, hi, q, p, mat, boxes


def per_position(mat, boxes):
    bounds = []
    for j in range(0, len(mat), 26):
        span = slice(j, j+26)
        q, p, _, _, _ = lp.solve(mat[span])
        bounds.append(proof.enclose((boxes[0][span], boxes[1][span]), q, p))
    return min(x for x, _ in bounds), min(y for _, y in bounds)


def read(bank, query, y):
    return lp.exact(dc.readout(bank, query).argmax(-1).numpy(), y)


def approved(parts, task):
    # A confident, correct choice is required at every presented line.
    a = torch.stack([v.action for v in parts], 1)
    wanted = torch.full(a.shape[:2], 2)
    wanted[:, -1] = task
    applied, chosen, maxp = dc.intent(a)
    valid = (chosen == wanted) & (maxp >= dc.THRESHOLD)
    early = (applied[:, :-1] != 2).any(1)
    return valid.all(1).numpy(), early.numpy()


def put(bank, prop):
    return prop.carry.unsqueeze(-1)*bank + prop.update


@torch.no_grad()
def inspect(net, reverse):
    panels = {q: deck(q) for q in ("plain", "delay", "ask")}
    x = {k: fit.glyphs(z) for k, z in panels.items()}
    health = targets(panels["plain"])
    task, answers = health
    y = answers.numpy()
    assert all(all(torch.equal(u, v) for u, v in zip(targets(z), health))
               for z in panels.values())
    assert torch.equal(x["plain"], x["delay"][:, (0, 2)])
    assert torch.equal(x["plain"][:, 0], x["ask"][:, 0])
    assert all(len(set(tuple(t) for t in y[j:j+3])) == 3 for j in range(0, N, 3))
    a, gap, q = (net.activity(u) for u in x["delay"].unbind(1))
    other = net.activity(x["ask"][:, 1])
    # No dependence of the query on bank, targets or earlier examples.
    old = a.update
    faded = old*gap.carry.unsqueeze(-1)
    later = put(old, gap)
    matrices = dict(old=old, gap=later, plain=put(old, q), delay=put(later, q),
                    ask=put(old, other))
    assert all(torch.equal(v, v[::3].repeat_interleave(3, 0)) for v in (old, later, gap.carry))
    flags = {}
    for name, chain in (("plain", (a, q)), ("delay", (a, gap, q)), ("ask", (a, other))):
        p = chain[-1].query
        flags[name] = read(matrices[name], p, y)
        flags[name+"_permit"], flags[name+"_early"] = approved(chain, task)
        # Verify direct propagation through the original forward path.
        bank = net.initial(N)
        for frame in x[name].unbind(1):
            _, logits, bank = net(frame, bank)
        assert torch.equal(bank, matrices[name])
        assert torch.equal(logits, dc.readout(bank, p))
    flags.update(old=read(old, q.query, y), gap=read(later, q.query, y),
                 faded=read(faded, q.query, y),
                 ask_with_plain=read(matrices["ask"], q.query, y),
                 delay_without_gap=read(put(old, q), q.query, y),
                 delay_faded=read(put(faded, q), q.query, y))
    assert np.array_equal(flags["delay_without_gap"], flags["plain"])
    # The aggregate update is bounded by the row writing mass. Check every
    # concrete entry with a large cushion relative to binary64 arithmetic.
    c = gap.carry.double().numpy()
    b = old.double().numpy()
    after = later.double().numpy()
    assert (c > 0).all() and (c <= 1).all() and (b >= 0).all()
    assert (b[:, :, :189] <= 1.).all()
    delta = after[:, :, :189] - c[:, :, None]*b[:, :, :189]
    err = float(max(0., (delta.max(-1)-delta.min(-1)-(1-c)).max()) * 12)
    assert err + 1e-10 < float(rl.SLACK)
    results = {}
    digests = {}
    for j in (reversed(range(N)) if reverse else range(N)):
        obs = {k: int(v[j]) for k, v in flags.items()}
        z = panels["plain"][j]
        r = dict(pair=z["pair"], side=z["side"], role=z["role"], **obs)
        solutions = {}
        digest = sha256()
        for key, array in matrices.items():
            w = array[j].numpy()
            lo, hi, primal, dual, d, box = cert(w, y[j])
            solutions[key] = (d, box, primal)
            digest.update(proof.weights(primal).astype("<i8").tobytes())
            digest.update(proof.weights(dual).astype("<i8").tobytes())
            assert not (hi < -TOL and obs[key])
            r[key+"_l"] = lo
            r[key+"_h"] = hi
        # In binary64 use the exact promoted float32 old values and the
        # measured carries. Check the projective identity, not a retrained model.
        d0, _, u0 = solutions["old"]
        inv = lp.weights(u0/c[j])
        gain = 1./(u0/c[j]).sum()
        scaled = (d0*c[j]) @ inv
        assert np.allclose(scaled, gain*(d0 @ u0), atol=2e-12, rtol=2e-12)
        if r["old_l"] > TOL:
            assert scaled.min() > 0.
        r["scaled_near"] = int(r["old_l"] > TOL and scaled.min() <= 1.e-5)
        # The smallest per-character optimum is the independent-address ceiling.
        d1, bounds, _ = solutions["gap"]
        pos_l, pos_h = per_position(d1, bounds)
        assert pos_h >= r["gap_l"]
        r.update(pos_l=pos_l, pos_h=pos_h)
        if r["old_l"] > TOL and r["gap_h"] < -TOL:
            low = rl.rc.replacement(r["old_l"]/UNIT, r["gap_h"]/UNIT, error=.01)
            assert low <= 1-c[j].min()+1e-10
        results[j] = r
        digests[j] = digest.hexdigest()
    trials = [results[j] for j in range(N)]
    rows = []
    for j in range(0, N, 3):
        old_l = [z["old_l"]/UNIT for z in trials[j:j+3]]
        gap_h = [z["gap_h"]/UNIT for z in trials[j:j+3]]
        inferred = rl.one(old_l, gap_h)
        measured = [sum(proof.measured_rate(v, cutoff) for v in c[j]) for cutoff in rl.CUTS]
        assert all(low <= count for low, count in zip(inferred, measured))
        group = dict(pair=trials[j]["pair"], side=trials[j]["side"],
                     max_write=float(1-c[j].min()))
        for cut, low, count in zip(rl.CUTS, inferred, measured):
            group[f"lower{cut}"] = low
            group[f"actual{cut}"] = count
        rows.append(group)
    return dict(trials=trials, histories=rows,
                bound_digest=signature([digests[j] for j in range(N)]),
                carry_min=float(c.min()), error=err)


def examine(root, i, mode, reverse):
    start = time.monotonic()
    fit.check_room(root, start)
    base = fit.ordinary(root / ("seed%d" % i))
    dest = fit.ordinary(base / mode)
    cfg = fit.config(i, fit.glyphs(deck("course")))
    assert cfg == json.loads((base/"settings.json").read_bytes())
    net, info = dt.restore(base, mode, i, signature(cfg))
    assert info["through"] == 110 and info["schedule"] == dt.digest_array(dt.ordering(i))
    history = sum([json.loads((dest/f"steps{j}.json").read_bytes()) for j in range(8)], [])
    assert len(history) == 2048 and signature(history) == info["history"]
    docs = inspect(net, reverse)
    assert dt.digest_array(dt.vector(net)) == info["weights"]
    docs["config"] = signature(cfg)
    docs["weights"] = info["weights"]
    docs["examiner"] = {name: dt.digest(HERE/(name+".py")) for name in
                        ("rowload_exam", "rowload", "rowload_proof", "readcone", "foothold_lp")}
    output = dest / ("reverse.json" if reverse else "exam.json")
    fit.check_room(root, start)
    if reverse:
        assert docs == json.loads((dest/"exam.json").read_bytes())
    if output.exists():
        assert docs == json.loads(output.read_bytes())
    else:
        store(output, docs)
    print(i, mode, "reverse" if reverse else "forward", signature(docs),
          round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    cli = fit.parse(__doc__)
    cli.add_argument("--reverse", action="store_true")
    args = cli.parse_args()
    fit.setup()
    for seed in args.seeds:
        for m in args.modes:
            examine(fit.ordinary(args.work), seed, m, args.reverse)
