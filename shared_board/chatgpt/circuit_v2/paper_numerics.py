"""Independent binary64 forward equations for the two linked experiments.

See PAPER_NUMERICS.md for the prior criteria. Read only checkpoints from
your own builds of the two pinned studies. Tests need NumPy but no weights.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import io
import json
import math
import os
import sys
import time

# Apply before importing NumPy or the checkpoint reader.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "metrics" / "paper_numerics_001.csv"
EPS = 1e-6
SYS = ("practice", "monitor", "reserved")


def normalize(x):
    return x / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-5)


def sigmoid(x):
    # Stable also for large drive. Evaluate both signs via log(1+exp(.)).
    return np.exp(-np.logaddexp(0., -x))


def silu(x):
    return x * sigmoid(x)


class LinkedRead:
    """Time on the outside, layer on the inside. State packs four 32-vectors."""
    def __init__(self, weights):
        self.emb = weights["embedding.weight"]
        self.layer = [{k.removeprefix(f"layers.{i}."): v for k, v in weights.items()
                       if k.startswith(f"layers.{i}.")} for i in range(2)]
        assert self.emb.shape == (48, 32)
        assert all(p.dtype == np.float64 and np.isfinite(p).all() for p in weights.values())
        assert sum(p.size for p in weights.values()) == 22144

    def step(self, state, token):
        if np.isscalar(token):
            token = np.full(len(state), token)
        # These lessons have three active symbols and never a boundary.
        assert token.shape == (len(state),) and 1 <= token.min() and token.max() <= 47
        assert state.shape == (len(token),128)
        new = []
        x = math.sqrt(32.) * self.emb[token]
        for j, p in enumerate(self.layer):
            old, lagged = np.split(state[:,64*j:64*(j+1)], 2, axis=1)
            u = normalize(x)
            w = sigmoid(p["lag"])
            mixed = (1. - w)*u + w*lagged
            k, drive, rail = np.split(mixed @ p["drive.weight"].T, 3, axis=1)
            conductance = np.logaddexp(0., -(k + p["leak"]))
            v = np.exp(-conductance)*old - np.expm1(-conductance)*np.tanh(drive)
            new.extend((v, u))
            x = x + (normalize(v)*silu(rail)) @ p["port.weight"].T
            a, b = np.split(normalize(x) @ p["mix.weight"].T, 2, axis=1)
            x = x + (silu(a)*b) @ p["back.weight"].T
        return np.concatenate(new, axis=1), normalize(x)

    def scores(self, state):
        _, y = self.step(state, 47)
        return y @ self.emb[1:24].T

    def encode(self, addresses):
        v, _ = self.step(np.zeros((len(addresses),128)), addresses[:,0]+1)
        v, _ = self.step(v, addresses[:,1]+24)
        return v


def winners(a):
    assert np.isfinite(a).all() and a.shape[1] == 23
    hi = np.partition(a, -2, axis=1)[:,-2:]
    sep = hi[:,1] - hi[:,0]
    return np.where(sep > EPS, a.argmax(axis=1), 23).astype(np.uint8), float(sep.min())


def donor_matrix(network, bank, mask, reverse):
    """All ordered donors. Reverse all pairs *and* block order for an audit."""
    n = len(bank)
    ids = np.arange(n*n).reshape(n, n)
    if reverse:
        ids = ids[::-1, ::-1]
    out = np.empty(n*n, dtype=np.uint8)
    gap = math.inf
    for chunk in np.array_split(ids, 23):
        pos = chunk.ravel()
        states = np.where(mask, bank[pos//n], bank[pos%n])
        win, near = winners(network.scores(states))
        out[pos] = win
        gap = min(gap, near)
    return out.reshape(n,n), gap


def readings(scores, first, second, answer):
    # For a fixed address, compare each non-target to the target on BOTH
    # sources. Equality is allowed only in the first criterion.
    margins = scores - scores[:, answer:answer+1]
    margins[:, answer] = -np.inf
    both = np.minimum(margins[first], margins[second]).max(axis=1)
    return np.stack([both >= 0., both > EPS], axis=1)


def decode(text, n):
    entries = text.replace(".", "").encode("ascii")
    assert len(entries) == n and min(entries) >= 97 and max(entries) <= 120
    return np.frombuffer(entries, dtype=np.uint8) - 97


def reference(prefix, scores):
    def rows(stem):
        paths = sorted((HERE/"metrics").glob("factortable_"+stem+"_*.csv"))
        assert paths
        for p in paths:
            with p.open(encoding="utf8", newline="") as f:
                for row in csv.DictReader(f):
                    yield (int(row["table"]),int(row["seed"]),row["arm"]), row
    cuts = defaultdict(dict)
    logits = defaultdict(dict)
    expected = defaultdict(dict)
    for job, r in rows(prefix+"_letters"):
        part = cuts[job,r["split"]]
        stripe = int(r["stripe"])
        assert stripe not in part and int(r["step"]) == 8000
        part[stripe] = r["choices"]
    for job, r in rows(prefix+"_runs"):
        tag = r["split"]
        pieces = cuts.pop((job,tag))
        text = "".join(pieces[i] for i in range(len(pieces)))
        assert tag not in expected[job] and int(r["step"]) == 8000
        assert len(r["mask"]) == 128 and r["mask"].count("a") == r["mask"].count("b") == 64
        expected[job][tag] = (r, decode(text,115**2).reshape(115,115))
    for job,r in rows("scorepool_"+scores+"_logits"):
        idx = int(r["index"])
        assert idx not in logits[job]
        logits[job][idx] = [int(r["p"+str(j)]) for j in range(23)]
    assert not cuts and len(expected)==36 and expected.keys()==logits.keys()
    for job in expected:
        vals = logits[job]
        assert len(vals) == 115 and len(expected[job]) == 11
        m = np.array([vals[k] for k in range(115)], dtype="<u4")
        logits[job] = m.view("<f4").astype(np.float64)
    return expected, logits

def trusted(root, design, job, wanted):
    # Reuse only the path checks and identity convention of the trainer.
    import torch
    from factortable_train import access
    from grover_run import digest
    home = access(root / design.PREFIX / design.name(*job))
    path = access(home/"save_08000.pt", directory=False)
    receipt = json.loads(access(path.with_suffix(".json"), directory=False).read_bytes())
    assert sha256(path.read_bytes()).hexdigest() == receipt["file"]
    assert receipt["step"] == 8000 and receipt["model"] == wanted
    state = torch.load(path, map_location="cpu", weights_only=True)["net"]
    assert digest(state) == wanted
    assert all(t.dtype == torch.float32 for t in state.values())
    return LinkedRead({k:t.detach().numpy().astype(np.float64) for k,t in state.items()})


def compatible(c, job, xy):
    t, _, arm = job
    positions, left, right, _ = c.assignment(t)
    targets = right if arm.startswith("right") else left
    triples = []
    for ix, symbol in zip(positions,targets,strict=True):
        rows, = np.nonzero(xy[300:415,0] == xy[ix,0])
        cols, = np.nonzero(xy[300:415,1] == xy[ix,1])
        triples.extend((i,j,symbol) for i in rows for j in cols)
    assert len(positions)==24 and len(triples)==len({(i,j) for i,j,_ in triples})
    return np.array(triples,dtype=np.int64).T


def check_job(c, root, job, exp, ref, rev, label, deadline):
    t, seed, arm = job
    original = next(iter(exp.values()))[0]
    for meta,_ in exp.values():
        assert all(original[k]==meta[k] for k in (*SYS,"model"))
    original_answers = decode("".join(original[k] for k in SYS),529)
    assert np.array_equal(original_answers[300:415], winners(ref)[0])
    net = trusted(root,c,job,original["model"])
    xy = np.asarray([v[:2] for v in c.full(t)])
    ids = np.arange(529)
    if rev:
        ids = ids[::-1]
    state = net.encode(xy[ids])[ids]
    z = net.scores(state[ids])[ids]
    natural, nat_margin = winners(z)
    monitor = z[300:415]
    first, second, y = compatible(c,job,xy)
    before = readings_by_target(ref,first,second,y)
    after = readings_by_target(monitor,first,second,y)
    changed = (before != after).sum(axis=0)
    before_clear = eligible(original_answers[300:415],first,second,y)
    after_clear = eligible(natural[300:415],first,second,y)
    flags = [natural,after.astype(np.uint8),after_clear.astype(np.uint8)]
    letters = {}
    low = math.inf
    diffs = relevant = hits = ties = 0
    for tag in sorted(exp, reverse=rev):
        if time.monotonic() >= deadline:
            raise TimeoutError("Numerical verification time exceeded")
        meta, f32 = exp[tag]
        assert meta["mask"] == c.principal_masks()[tag]
        mask = np.array([k=="a" for k in meta["mask"]])
        matrix, edge = donor_matrix(net,state[300:415],mask,rev)
        low = min(low,edge)
        letters[tag] = matrix
        assert np.array_equal(f32.diagonal(),original_answers[300:415])
        assert np.array_equal(matrix.diagonal(),natural[300:415])
        ties += int(np.sum(matrix == 23))
        diffs += int(np.sum(matrix != f32))
        for i,j in ((first,second),(second,first)):
            p,q = matrix[i,j], f32[i,j]
            relevant += int(np.sum(p!=q))
            hits += int(np.sum((p==y)!=(q==y)))
    flags.extend(letters[tag] for tag in sorted(letters))
    key = sha256(b"".join(block.tobytes() for block in flags)).hexdigest()
    return dict(panel=label, arm=arm, table=t, seed=seed, natural=int(np.sum(natural!=original_answers)),
                scores=monitor.size, error=format(float(np.max(np.abs(ref-monitor))),".12g"),
                ordinary_min=format(nat_margin,".12g"), pairs=11*115**2, switches=diffs,
                pair_min=format(low,".12g"), ties=ties, local=len(y), decisions=len(y)*22,
                changed=relevant, hits=hits, away=int(np.sum(before_clear!=after_clear)),
                weak=int(changed[0]), strong=int(changed[1]), digest=key)


def eligible(answer, i, j, y):
    return (answer[i]!=y) & (answer[j]!=y)


def readings_by_target(scores, i, j, y):
    out = np.zeros((len(y),2), dtype=np.bool_)
    for rank in set(y):
        where = y == rank
        out[where] = readings(scores,i[where],j[where],rank)
    return out


def run(roots,rev,limit):
    start = time.monotonic()
    deadline = start + limit
    sys.path.insert(0,str(HERE))
    import fourcorners_cases
    from fourcornersr import design
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert roots[0].resolve() != roots[1].resolve()
    groups = [(fourcorners_cases,roots[0],"fourcorners","first","GHI"),
              (design(),roots[1],"fourcornersr","fresh","JKL")]
    out = []
    np.seterr(invalid="raise",divide="raise",over="raise",under="ignore")
    for c,root,stem,score,letters in (groups[::-1] if rev else groups):
        exp, ref = reference(stem,score)
        assert set(c.order()) == set(exp)
        for job in sorted(exp,reverse=rev):
            label = letters[c.TABLES.index(job[0])] + str(1+c.STARTS.index(job[1]))
            out.append(check_job(c,root,job,exp[job],ref[job],rev,label,deadline))
            if len(out)%12 == 0:
                print(len(out),"endpoints",round(time.monotonic()-start,3),flush=True)
    out.sort(key=lambda r:(r["panel"],r["arm"]))
    assert len(out)==72 and time.monotonic() < deadline
    return out


def summary(data):
    assert len(data) == 72
    assert len({(r["table"],r["seed"],r["arm"]) for r in data})==len(data)
    for name in ("natural","scores","pairs","switches","ties","local","decisions",
                 "changed","hits","away","weak","strong"):
        print(name,sum(int(r[name]) for r in data))
    print("largest absolute score difference",max(float(r["error"]) for r in data))
    print("smallest ordinary lead",min(float(r["ordinary_min"]) for r in data))
    print("smallest exchanged lead",min(float(r["pair_min"]) for r in data))
    print("discrete digest",sha256("".join(r["digest"] for r in data).encode()).hexdigest())


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path,nargs="*",help="Two local trusted rebuilds, in order V X")
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true",help="Save a new fixed summary once")
    p.add_argument("--elapsed",type=float,default=0.,help="Prior audit seconds to charge")
    a=p.parse_args()
    if not a.work:
        assert not (a.write or a.reverse or a.elapsed)
        with OUT.open(encoding="ascii",newline="") as f:
            summary(list(csv.DictReader(f)))
        return
    assert len(a.work)==2 and all(p.is_absolute() for p in a.work)
    assert 0.<=a.elapsed<3600.
    assert not a.write or (not a.reverse and not OUT.exists())
    start=time.monotonic()
    data=run(a.work,a.reverse,3600.-a.elapsed)
    summary(data)
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if a.write:
        with OUT.open("xb") as f:
            f.write(stream.getvalue().encode("ascii"))
    with OUT.open(encoding="ascii",newline="") as f:
        baseline=list(csv.DictReader(f))
    assert len(baseline)==len(data)
    maxdiff=0.
    for new,old in zip(data,baseline,strict=True):
        assert old.keys()==new.keys()
        for field,x in new.items():
            if field in ("error","pair_min","ordinary_min"):
                maxdiff=max(maxdiff,abs(float(x)-float(old[field])))
            else:
                assert str(x)==old[field],(field,x,old[field])
    print("maximum difference in reported magnitudes",maxdiff)
    print("seconds",round(time.monotonic()-start,3))


if __name__=="__main__":
    main()
