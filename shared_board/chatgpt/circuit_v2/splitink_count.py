"""Reconstruct the SPLITINK counts from compact public decisions. Standard library."""
from collections import defaultdict
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import splitink_cases as c
import inkrelay_count as r

FAMILY = "splitink"


def table(key, data, size, write):
    """Never replace another record. Keep old groups available verbatim."""
    import io, csv
    directory = r.ROOT
    assert data
    seen = []
    for index, position in enumerate(range(0, len(data), size), 1):
        chunk = data[position:position + size]
        out = io.StringIO()
        author = csv.DictWriter(out, list(data[0]), lineterminator="\n")
        author.writeheader()
        for x in chunk:
            assert set(x) == set(data[0])
            author.writerow(x)
        buf = out.getvalue().encode("ascii")
        assert len(buf) < 900_000
        p = directory / f"{FAMILY}_{key}_{index:03d}.csv"
        if write and not p.exists():
            with p.open("xb") as stream:
                stream.write(buf)
        assert p.read_bytes().replace(b"\r\n", b"\n") == buf, p.name
        seen.append(p)
    assert seen == sorted(directory.glob(f"{FAMILY}_{key}_???.csv"))


def decode(code):
    assert len(code) == 30 and all("a" <= x <= "x" for x in code)
    return tuple(tuple(-1 if t == "x" else ord(t)-97 for t in code[j:j+3])
                 for j in range(0, 30, 3))


def encode(values):
    assert len(values) == 30 and all(-1 <= x < 23 for x in values)
    return "".join("x" if x == -1 else chr(97+x) for x in values)


def items(rows):
    data = defaultdict(dict)
    for row in rows:
        key = int(row["table"]), int(row["seed"]), row["arm"], row["panel"]
        dest = data[key]
        j = int(row["j"])
        assert j not in dest
        sent, first = int(row["sent"]), int(row["first"])
        assert 0 <= sent < 23 and first in (-1, sent)
        code = decode(row["paths"])
        margins = tuple(int(row["d"+b]) for b in c.MASKS)
        # Relative to rounding each of four inputs to nearest millionth.
        assert abs(margins[8]-margins[1]-margins[4]+margins[0]) <= 2
        if row["arm"] == "null":
            assert all(code[b] == code[b & 1] for b in range(8))
            assert code[8] == code[9] == code[1]
            assert margins[8] == margins[9] == margins[1]
        dest[j] = (first, sent, code, margins)
    required = {(k, i, a, p) for k, i in c.jobs() for a in c.MODELS for p in c.PANELS}
    assert set(data) == required
    normal = {}
    for key, d in data.items():
        k, i, _, panel = key
        cards = c.questions(k, panel)
        assert set(d) == set(range(len(cards)))
        answers = [d[j][:2] for j in range(len(d))]
        assert normal.setdefault((k, i, panel), answers) == answers
        for j in range(len(d)):
            true, other = cards[j][-1], cards[j ^ 1][-1]
            for choice, margin in zip(*d[j][2:], strict=True):
                if choice[0] == true:
                    assert margin <= -1
                elif choice[0] == other:
                    assert margin >= 1
    return data


def both(a):
    return [x and y for x, y in zip(a[::2], a[1::2], strict=True)]


def criteria(cards, data):
    """Lengths are pairs except the four per-history decisions."""
    n = len(cards)
    first = [data[j][0] == cards[j][2] for j in range(n)]
    own = [cards[j][-1] for j in range(n)]
    donor = [own[j ^ 1] for j in range(n)]
    path = [[data[j][2][b] for j in range(n)] for b in range(10)]
    reference = [y[0] == t for y, t in zip(path[0], own, strict=True)]
    named = [y[1] == t for y, t in zip(path[0], own, strict=True)]
    change = [y[2] == t for y, t in zip(path[0], donor, strict=True)]
    natural = [all(t) for t in zip(first, reference, named, change, strict=True)]
    complete = both(natural)
    active = [all(t) for t in zip(first, reference, strict=True)]
    good_ref = both(active)
    tests = []
    for trial in path:
        target = [t[0] == donor[j] for j, t in enumerate(trial)]
        same = [t[1] == own[j] for j, t in enumerate(trial)]
        away = [t[2] == donor[j] for j, t in enumerate(trial)]
        take = both([a and b for a, b in zip(target, active, strict=True)])
        preserve = both([all(x) for x in zip(named, change, same, away, strict=True)])
        tests.append(dict(follow=target, named=same, redirect=away, take=take, preserve=preserve,
                          joint=[a and b for a, b in zip(take, preserve, strict=True)]))
    assert not any(tests[0]["joint"])
    ordinary = dict(first=first, refer=reference, named=named, redirect=change, all=natural,
                    firstpair=both(first), refpair=good_ref, namedpair=both(named),
                    redirectpair=both(change), complete=complete)
    return ordinary, tests, path


def cross(a, b):
    assert len(a) == len(b)
    wins = sum(y and not x for x, y in zip(a, b))
    losses = sum(x and not y for x, y in zip(a, b))
    assert sum(a)+wins-losses == sum(b)
    return dict(n=len(a), old=sum(a), new=sum(b), repaired=wins, spoiled=losses,
                kept=sum(a)-losses, missed=len(a)-sum(a)-wins)


def rule(n, o, j):
    assert 0 <= max(j) <= o <= n and min(j) >= 0 and j[0] == 0
    residual = j[5]-j[1]-j[4]+j[0]
    gap, gain = o-j[4], j[5]-j[4]
    size, half = 5*residual >= n, gap > 0 and 2*gain >= gap
    return dict(n=n, ordinary=o, joint1=j[1], joint4=j[4], joint5=j[5], joint7=j[7],
                contrast=residual, gap=gap, gain=gain,
                size=int(size), half=int(half), passes=int(size and half))


def identical(path, other):
    assert len(path) == len(other) and len(path) % 2 == 0
    return sum(a == b and a >= 0 for a, b in
               zip((item for row in path for item in row), (item for row in other for item in row),
                   strict=True))


def additive(j, est, correct):
    pair = cross(j, est)
    n = pair["n"]
    same = pair["kept"] + pair["missed"]
    drift = abs(pair["old"]-pair["new"])
    test = 20*same >= 19*n and 20*drift <= n and 20*correct >= 19*6*n
    return dict(**pair, equal=same, drift=drift, top=correct, choices=6*n, passes=int(test))


def analyze(key, data, dest):
    k, i, a, p = key
    tag = dict(table=k, seed=i, arm=a, panel=p)
    cards = c.questions(k, p)
    n = len(cards)
    d = data[key]
    score, tests, path = criteria(cards, d)
    dest["ordinary"].append(dict(**tag, histories=n, pairs=n//2,
                                  **{x: sum(y) for x, y in score.items()}))
    joint = [z["joint"] for z in tests]
    outcome = rule(n//2, sum(score["complete"]), list(map(sum, joint)))
    dest["gates"].append(dict(**tag, **outcome))
    for b, choice in enumerate(tests):
        dest["paths"].append(dict(**tag, mask=c.MASKS[b], histories=n, pairs=n//2,
                                   **{x: sum(y) for x, y in choice.items()},
                                   ties=sum(a == -1 for row in path[b] for a in row)))
        for ref in (1, 4, 5, 7):
            dest["changes"].append(dict(**tag, before=c.MASKS[ref], after=c.MASKS[b],
                                        **cross(joint[ref], joint[b])))
    for b in (8, 9):
        comparison = additive(joint[5], joint[b], identical(path[5], path[b]))
        dest["add"].append(dict(**tag, control=c.MASKS[b], **comparison))
        ds = [d[j][3] for j in range(n)]
        res = [v[5]-v[b] for v in ds]
        effect = [v[5]-v[0] for v in ds]
        # Numerator and denominator use the same number of histories.
        dest["margins"].append(dict(**tag, control=c.MASKS[b], histories=n,
                                   signed=sum(res), absolute=sum(map(abs, res)),
                                   peak=max(map(abs, res)), scale=sum(map(abs, effect)),
                                   positive=sum(x > 0 for x in res), zero=res.count(0)))
    if a == "vary":
        other, alt, _ = criteria(cards, data[k, i, "agree", p])
        for name, values in score.items():
            dest["course"].append(dict(**tag, event=name, **cross(other[name], values)))
        for b, choice in enumerate(tests):
            dest["course"].append(dict(**tag, event="joint"+c.MASKS[b],
                                        **cross(alt[b]["joint"], choice["joint"])))


def tally(reverse):
    data = items(r.rows("items", FAMILY))
    dest = defaultdict(list)
    for key in c.order(sorted(data), reverse):
        analyze(key, data, dest)
    for key in dest:
        if reverse:
            # Restore the canonical row order including within-group contrasts.
            dest[key].sort(key=lambda x: (x["table"], x["seed"], x["arm"], x["panel"]))
    return dest


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    assert __debug__ and sys.flags.isolated and a.elapsed >= 0
    t = tally(a.reverse)
    for key, values in t.items():
        table(key, values, 2250, a.write)
    assert a.elapsed + time.monotonic()-start < 3600
    print("SPLITINK", sum(map(len, t.values())), "summary rows")
    for g in t["gates"]:
        if g["arm"] == "vary" and g["panel"] == c.PANELS[0]:
            print(g)


if __name__ == "__main__":
    main()
