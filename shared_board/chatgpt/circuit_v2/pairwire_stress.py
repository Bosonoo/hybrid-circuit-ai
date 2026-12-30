"""PAIRWIRE. Two-exchange histories for six verified seven-state refits.

Only the communication signal is perturbed. The holder after initialization
is never part of the observation. Hashes for the old data use the original
float32 calculation. These new diagnostic passes use float64.
"""
import argparse
from collections import Counter
from functools import lru_cache
import itertools as it
import math
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairwire_refit as study
from pairwire import MARKS, table

SITES = (4, 5, 6, 7, 8, 12, 24, 48, 96)
CENTS = (1, 5, 10, 20, 40, 80, 100)
BLOCK = 256
PRECISION = 10**9


def canonical(p, q):
    # Initial holder fixed to zero. At most four other labels occur.
    labels = set(p + q) - {0}
    def rewrite(order):
        h = {0:0, **dict(zip(sorted(labels), order, strict=True))}
        return tuple(tuple(sorted(h[v] for v in pair)) for pair in (p, q))
    return min(rewrite(k) for k in it.permutations(range(1, len(labels)+1)))


@lru_cache(None)
def histories(n):
    entries = set()
    for a, b in it.product(it.combinations(range(min(n, 5)), 2), repeat=2):
        entries.add(canonical(a, b))
    frames = []
    for a, b in sorted(entries):
        roles = Counter((j in a, j in b) for j in set(a+b) - {0})
        free = n-1-sum(roles.values())
        num = math.factorial(n-1)
        div = math.factorial(free)*math.prod(math.factorial(k) for k in roles.values())
        assert num % div == 0
        for real, second in it.product((0,1), repeat=2):
            frames.append((0, a, b, real, second, num//div))
    assert sum(z[-1] for z in frames) == 4*math.comb(n, 2)**2
    return frames


def cues(n, frames, dtype=torch.float64):
    # Local channels opening, marker, open, real, imagined, blank.
    view = torch.zeros((12, len(frames), n, 6), dtype=dtype)
    target = torch.zeros((3, len(frames)), dtype=torch.long)
    view[3::4, :, :, 5] = 1
    view[:3, :, :, 2] = 1
    for j, (owner, a, b, r1, r2, _) in enumerate(frames):
        target[0,j] = owner
        view[:3, j, owner, 0] = 1
        for k, (pair, actual) in enumerate(((a, r1), (b, r2)), 1):
            view[4*k:4*k+3, j, list(pair), 1] = 1
            view[4*k:4*k+3, j, :, 4-actual] = 1
            if actual and owner in pair:
                owner = sum(pair)-owner
            target[k,j] = owner
    return view, target


def ordinary(net, v, y):
    """Check our feature alignment against the unmodified CPU policy."""
    p = v[..., 0]
    q = v[..., 1]
    flags = v[:, :, 0, 2:]
    light = torch.cat((p,q,flags), dim=-1)
    raw, state = net.flow(light)
    z, _, _ = flow(net, v, sorted_mean=False)
    assert torch.equal(z, raw) and torch.equal(z, 12*state[..., :6])
    pred, _ = decisions(z, y)
    return pred


def flow(net, view, noise=None, midpoint=False, sorted_mean=True):
    nsteps, size, n, _ = view.shape
    assert nsteps == 12
    p = view.new_zeros((size, n))
    h = view.new_zeros((size, 1))
    states, means, used = [], [], []
    for t, cue in enumerate(view.unbind()):
        # Sorting on new probes removes a rounding dependence on slot order.
        mean = (p.sort(1).values if sorted_mean else p).mean(1, keepdim=True)
        if t < 4:
            received = mean
        elif midpoint:
            assert size == 2 and noise is None
            received = mean.mean().expand_as(mean)
        elif noise is None:
            received = mean
        else:
            received = mean + noise[:, t-4:t-3]
        p = net.p(p, received.expand_as(p), h, cue)
        h = h+.9*(received-h)
        states.append(12*p)
        means.append(mean.squeeze(-1))
        used.append(received.squeeze(-1))
    z, mu, obs = map(torch.stack, (states, means, used))
    assert torch.isfinite(z).all() and z.min() >= -1.e-12 and z.max() <= 12+1.e-12
    return z, mu, obs


def decisions(z, target):
    q = z[3::4]
    vals, inds = q.topk(2, dim=2)
    tie = vals[..., 0]-vals[..., 1] <= 1.e-6
    choice = inds[..., 0].clone()
    choice[tie] = -1
    other = torch.where(inds[..., 0] == target, vals[..., 1], vals[..., 0])
    margin = q.gather(-1, target.unsqueeze(-1)).squeeze(-1)-other
    assert torch.equal(choice == target, margin > 1.e-6)
    return choice, margin



def clean(net, tag, n, reverse):
    frames = histories(n)
    order = list(range(len(frames)))
    if reverse:
        order.reverse()
    v, y = cues(n, [frames[k] for k in order])
    z, _, _ = flow(net, v)
    pick, margin = decisions(z, y)
    # Distinguish numerical and channel effects on the original width.
    if n == 6:
        before = ordinary(net.float(), v.float(), y)
        net.double()
    out = []
    for j, k in enumerate(order):
        _, a, b, r, s, w = frames[k]
        ans = pick[:,j]
        out.append(dict(**tag, sites=n, case=k, a=a[0], b=a[1], c=b[0], d=b[1],
            real=r, second=s, multiplicity=w, first=int(y[1,j]), final=int(y[2,j]),
            opened=int(ans[0]), interim=int(ans[1]), ended=int(ans[2]),
            all_right=int((ans==y[:,j]).all()), gap=round(PRECISION*float(margin[:,j].min())),
            original=int((before[:,j] != ans).sum()) if n==6 else -1))
    return sorted(out, key=lambda r:r["case"])


def mask(x):
    return "x"+format(sum(1 << j for j, ok in enumerate(x) if ok), "064x")


def corners(net, tag, level, reverse):
    episodes = histories(6)
    view, y = cues(6, episodes)
    schedules = torch.tensor([[1 if a & (1<<k) else -1 for k in range(8)]
                              for a in range(256)], dtype=torch.float64)
    schedules *= level/600
    cases = len(episodes)
    response = torch.full((3, cases*256), -7, dtype=torch.long)
    gaps = torch.full_like(response, -1., dtype=torch.float64)
    order = torch.arange(cases*256)
    if reverse:
        order = order.flip(0)
    for ids in order.split(BLOCK):
        j = ids % cases
        s = ids // cases
        z, _, _ = flow(net, view[:,j], schedules[s])
        response[:, ids], gaps[:, ids] = decisions(z, y[:,j])
    assert (response >= -1).all()
    out = []
    for j, row in enumerate(episodes):
        probed = response[:,j::cases]
        ok = probed == y[:,j:j+1]
        assert ok.shape == (3, 256)
        joint = ok.all(0)
        assert bool(ok[0].all()) == bool(ok[0].any())
        out.append(dict(**tag, percent=level, case=j, multiplicity=row[-1],
            opening=mask(ok[0]), first=mask(ok[1]), last=mask(ok[2]),
            worst=round(PRECISION*float(gaps[:,j::cases].min())),
            correct=int(joint.sum()), tied=int((probed < 0).any(0).sum())))
    return out

def counter(net, tag, reverse):
    frames = [(start, *MARKS, 1, 1, 1) for start in (0, 1)]
    v, y = cues(6, frames[::-1] if reverse else frames)
    z, mu, obs = flow(net, v, midpoint=True)
    assert (obs[:,0] == obs[:,1]).all()
    assert torch.allclose(z[:,0,2:], z[:,1,2:], atol=1e-12, rtol=0.)
    shift = (obs-mu)[4:,0].abs()
    assert shift.max() <= 1/6 + 1.e-12
    probes = {"paired":(z,mu,obs), "control":flow(net,v)}
    for sign, label in [(1,"plus"),(-1,"minus")]:
        probes[label] = flow(net, v, sign*shift.repeat(2,1))
    rows = []
    for label, (logit, pre, seen) in probes.items():
        actual, margin = decisions(logit, y)
        if label == "paired":
            assert int((actual[-1] == y[-1]).sum()) <= 1
        for j in range(2):
            for t in range(12):
                k = t // 4
                rows.append(dict(**tag, trial=label, start=int(y[0,j]), tick=t,
                    mu=round(PRECISION*float(pre[t,j])), heard=round(PRECISION*float(seen[t,j])),
                    target=int(y[k,j]), chosen=int(actual[k,j]) if t%4==3 else -2,
                    contrast=round(PRECISION*float(logit[t,j,2]-logit[t,j,3])),
                    gap=round(PRECISION*float(margin[k,j])) if t%4==3 else -2*10**10))
    return sorted(rows, key=lambda x:(x["trial"],x["start"],x["tick"]))


@torch.no_grad()
def run(d, reverse):
    outputs = dict(history=[], corners=[], coupled=[])
    for i, arm in (study.ARMS[::-1] if reverse else study.ARMS):
        net = study.trained(d, i, arm).double()
        tag = dict(seed=i, arm=arm)
        for n in (SITES[::-1] if reverse else SITES):
            outputs["history"].extend(clean(net, tag, n, reverse))
        for level in (CENTS[::-1] if reverse else CENTS):
            study.guard(d)
            outputs["corners"].extend(corners(net, tag, level, reverse))
        outputs["coupled"].extend(counter(net, tag, reverse))
        print("Probed", i, arm, round(time.monotonic()-study.START,2),flush=True)
    for key, block in outputs.items():
        block.sort(key=lambda v:tuple(v.values()))
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    assert not (args.write and args.reverse)
    study.setup()
    d = study.folder(args.work)
    study.guard(d)
    new = run(d, args.reverse)
    for k, rows in new.items():
        table(k, rows, args.write)
    study.guard(d)
    print("Verified", round(time.monotonic()-study.START,3))
