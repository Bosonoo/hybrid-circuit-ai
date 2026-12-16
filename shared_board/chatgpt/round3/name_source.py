"""R3P. Direct coefficients, distinct from swapping the live links."""
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from long_visit import ABC, ALPHABET, PEOPLE, CFB, Player, weights, save

B = 128


def stories(seed=434981):
    r = random.Random(seed)
    names = [x for x in PEOPLE if len(x) == 3]
    first, second, role, other = [], [], [], []
    for i in range(B // 2):
        a = r.choice(names)
        b = r.choice([x for x in names if x[0] != a[0]])
        c = r.choice([x for x in names if x[0] not in (a[0], b[0])])
        first.extend([a, b])
        second.extend([c, c])
        role.extend([("dog", "cat")[i % 2]] * 2)
        other.extend([("cat", "dog")[i % 2]] * 2)
    return first, second, role, other


def fmt(template, roles, names):
    return [template.format(r=r, n=n) for r, n in zip(roles, names)]


def feed(p, words, records=None, label=None):
    ids = torch.tensor([[ABC[c] for c in s] for s in words], device=p.net.dev).T.contiguous()
    for col in ids.unbind():
        p(col)
        if records is not None:
            records.append((label, tuple(x.clone() for x in p.record)))


def tell(p, role, names, label, trace):
    feed(p, fmt("Q: My {r}'s name is {n}.\n", role, names), trace, label + "_user")
    feed(p, fmt("A: Okay, your {r}'s name is {n}.\n", role, names), trace, label + "_echo")


def restore(player, snapshot, cross=False):
    for i, (dst, src) in enumerate(zip(player.state, snapshot)):
        dst.copy_(src.view(-1, 2, src.size(1)).flip(1).flatten(0, 1) if cross and i == 6 else src)


def measure(trace):
    """Group value-space coefficients by sentence under recorded drives."""
    key, val, gate, reset, raw = [torch.stack(v).double() for v in zip(*(a[1] for a in trace))]
    prev = torch.cat((torch.zeros_like(key[:1]), key[:-2]))
    weight = prev * gate[:-1, :, :, None]
    rho = reset[:-1, :, :, None]
    keep = (1 - weight) * (1 - rho)
    # q[-1] contracts the pre-write bank. Contributions from step j
    # survive the retention fractions for j+1 through T-2 only.
    tail = keep.flip(0).cumprod(0).flip(0)
    later = torch.cat((tail[1:], torch.ones_like(tail[:1])))
    multiplier = later * key[-1:]
    into = (multiplier * (1 - rho) * weight).sum(-1)
    rest = (multiplier * rho).sum((0, 3))
    initial = (key[-1] * tail[0]).sum(-1)
    pred = (val[:-1] * into.unsqueeze(-1)).sum(0) + (rest + initial).unsqueeze(-1) * 0.5
    err = float((raw[-1] - pred).abs().max())
    mass = float((into.sum(0) + initial + rest - 1).abs().max())
    by = {}
    for lab in sorted(set(t[0] for t in trace)):
        mask = [t[0] == lab for t in trace[:-1]]
        by[lab] = into[mask].sum(0).mean(0).tolist()
    by.update(rest=rest.mean(0).tolist(), initial=initial.mean(0).tolist())
    return dict(by_head=by, raw_max_error=err, mass_max_error=mass), key[-1]


def collect(p, prefix, roles, names, second, snapshot, trace, alt=False, unknown=False, cross=False):
    restore(p, snapshot, cross)
    log = list(trace) if not cross else None
    q = "Q: What is my {r} called?\nA: " if alt else "Q: What is my {r}'s name?\nA: "
    feed(p, fmt(q, roles, names), log, "question")
    place = tuple(v.clone() for v in p.state)
    guess = []
    for _ in range(48):
        ch = p.choice.clone()
        guess.append(ch)
        p(ch)
    words = ["".join(ALPHABET[idx] for idx in line) for line in torch.stack(guess, 1).cpu().tolist()]
    answer = ["I don't know."] * B if unknown else fmt("Your {r}'s name is {n}.", roles, names)
    alt_answer = fmt("Your {r}'s name is {n}.", roles, second)
    donor = [answer[j ^ 1] for j in range(B)]
    correct = lambda refs: [w.startswith(r + "\n") for w, r in zip(words, refs)]
    result = dict(n=B, correct=sum(correct(answer)), other=sum(correct(alt_answer)),
                  donor=sum(correct(donor)) if len(set(donor)) > 1 else None,
                  whole="".join("1" if g else "0" for g in correct(answer)),
                  cap=sum("\n" not in w for w in words))
    probe = None
    if log is not None and not unknown:
        restore(p, place)
        feed(p, fmt("Your {r}'s name is ", roles, names), log, "answer_prefix")
        result["first_char"] = sum(idx == ABC[w[0]] for idx, w in zip(p.choice.tolist(), names))
        result["read"], probe = measure(log)
    return result, probe


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a, b, r, s = stories()
    for seed in (1, 2, 3):
        p = Player(CFB(weights(seed), dev), B)
        trace = []
        record = dict(seed=seed, histories=B)
        tell(p, r, a, "first", trace)
        single = tuple(v.clone() for v in p.state)
        for k, cross in [("one", False), ("one_crossed", True)]:
            record[k], _ = collect(p, k, r, a, b, single, trace, cross=cross)
        restore(p, single)
        tell(p, s, b, "second", trace)
        double = tuple(v.clone() for v in p.state)
        for tag, role, names, comp in [("first", r, a, b), ("second", s, b, a), ("alternate", r, a, b),
                                        ("unknown", ["friend"] * B, a, b), ("two_crossed", r, a, b)]:
            record[tag], key = collect(p, tag, role, names, comp, double, trace, alt=tag == "alternate",
                                       unknown=tag == "unknown", cross=tag == "two_crossed")
            if tag == "first":
                original = key
            elif tag in ("second", "alternate"):
                record[tag]["address_intersection"] = torch.minimum(original, key).sum(-1).mean(0).tolist()
        q = record["first"]["read"]["by_head"]
        for source in ("first", "second"):
            record["first"][source + "_mass"] = sum(sum(q[source + suffix]) for suffix in ("_user", "_echo")) / 4
        save(f"results/R3P_{seed}.json", record)
        print("saved", seed, flush=True)


if __name__ == "__main__":
    main()
