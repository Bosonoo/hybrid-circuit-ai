"""PAIRWIRE. Recount on public data without a neural library or a trained network."""
import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path
import sys
from math import comb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwire import BASE, table

WIDTHS = (4, 5, 6, 7, 8, 12, 24, 48, 96)
LEVELS = (1, 5, 10, 20, 40, 80, 100)
FULL = 2**256-1


def rows(name):
    with (BASE / f"pairwire_{name}_001.csv").open(encoding="ascii", newline="") as f:
        return [{k:(s if k in ("arm","trial","found") or s.startswith("x") else int(s))
                 for k, s in q.items()} for q in csv.DictReader(f)]


def signature(a, b):
    return (int(0 in a), int(0 in b), len(a & b))


def labelled(n):
    small = min(n,5)
    pairs = [set(t) for t in itertools.combinations(range(small),2)]
    pre = Counter(signature(a, b) for a in pairs for b in pairs)
    out = {}
    for name, count in pre.items():
        h1, h2, overlap = name
        used = 4-overlap-int(h1+h2 > 0)
        p, rem = divmod(count*comb(n-1, used),comb(small-1, used))
        assert rem == 0
        out[name] = p
    assert sum(out.values()) == comb(n, 2)**2
    return out


def reference(i, arm):
    with (BASE/"flystitch_panels_001.csv").open(encoding="ascii", newline="") as f:
        old, = [r for r in csv.DictReader(f)
                if r["arm"]==arm and r["mode"]=="linked" and r["seed"]==str(i)
                and r["length"]=="96"]
    return int(old["complete"])


def stored_mask(s):
    assert s.startswith("x") and len(s)==65 and s==s.lower()
    return int(s[1:],16)


def trade(holder, pair, real):
    assert len(pair)==2
    if real and holder in pair:
        x, = pair - {holder}
        return x
    return holder


def grade_clean(records, n):
    expected = {(key,r,s):v for key,v in labelled(n).items()
                for r in (0,1) for s in (0,1)}
    assert len(expected) == len(records)
    assert sorted(k["case"] for k in records) == list(range(len(records)))
    groups = defaultdict(int)
    groups.update(cases=len(records), labels=0, opening=0, first=0, last=0,
                  joint=0, labelled_joint=0, ties=0, switches=0)
    for x in records:
        a,b = {x["a"],x["b"]},{x["c"],x["d"]}
        assert a|b <= set(range(n))
        me = trade(0, a, x["real"])
        end = trade(me,b,x["second"])
        assert (me,end)==(x["first"],x["final"])
        m = x["multiplicity"]
        assert expected.pop((signature(a,b),x["real"],x["second"])) == m
        one,two,last = x["opened"]==0,x["interim"]==me,x["ended"]==end
        score = int(one and two and last)
        assert score==x["all_right"]
        assert x["gap"] >= 1000 if score else x["gap"] <= 1000
        groups["opening"] += int(one)
        groups["first"] += int(two)
        groups["last"] += int(last)
        groups["joint"] += score
        groups["labels"] += m*n
        groups["labelled_joint"] += m*n*score
        groups["ties"] += int(-1 in (x["opened"],x["interim"],x["ended"]))
        if n==6:
            assert 0 <= x["original"] <= 3
            groups["switches"] += x["original"]
        else:
            assert x["original"] == -1
            groups["switches"] = -1
    assert not expected and groups["labels"] == n*4*comb(n,2)**2
    groups["min_score_gap"] = min(r["gap"] for r in records)
    return dict(groups)


def grade_noise(base, noisy):
    originals = {r["case"]:r for r in base}
    assert len(originals)==len(base)==len(noisy)==36
    out = dict(probes=0, opening=0, first=0, last=0, joint=0, labels=0,
               labelled_joint=0, all_signs=0, some_signs=0, ties=0, repairs=0, spoils=0)
    for x in noisy:
        a = originals.pop(x["case"])
        assert a["multiplicity"] == x["multiplicity"]
        op,u,v = map(stored_mask, (x["opening"],x["first"],x["last"]))
        joint = (op & u & v).bit_count()
        assert x["correct"] == joint and (op == FULL if a["opened"]==0 else op==0)
        assert 0 <= x["tied"] <= 256-joint
        assert x["worst"] >= 1000 if joint==256 else x["worst"] <= 1000
        out["probes"] += 256
        out["opening"] += op.bit_count()
        out["first"] += u.bit_count()
        out["last"] += v.bit_count()
        out["joint"] += joint
        out["labels"] += 6*256*a["multiplicity"]
        out["labelled_joint"] += 6*joint*a["multiplicity"]
        out["all_signs"] += int(joint==256)
        out["some_signs"] += int(joint>0)
        out["ties"] += x["tied"]
        out["repairs"] += joint*(1-a["all_right"])
        out["spoils"] += (256-joint)*a["all_right"]
    assert not originals
    assert out["joint"]==sum(int(a["all_right"]) for a in base)*256+out["repairs"]-out["spoils"]
    return out


def grade_coupled(block):
    assert len(block)==96
    data = {(r["trial"],r["start"],r["tick"]):r for r in block}
    assert len(data)==96
    paired = [data["paired", 0, j] for j in range(12)]
    def shift(r):
        return r["heard"]-r["mu"]
    out = {}
    for use in ("control","paired","plus","minus"):
        out[use+"_first"] = out[use+"_last"] = out[use+"_joint"] = 0
        for start in (0,1):
            correct = []
            for j in range(12):
                r = data[use,start,j]
                ref = paired[j]
                target = start if j<4 else 2 if start==0 else 1 if j<8 else 3
                assert r["target"] == target
                assert abs(shift(r))*6 <= 10**9+6
                if j<4 or use=="control":
                    assert not shift(r)
                if use=="paired":
                    assert ref["heard"]==r["heard"] and ref["contrast"]==r["contrast"]
                    assert abs(ref["mu"]+data["paired",1,j]["mu"]-2*r["heard"]) <= 2
                if use in ("plus","minus"):
                    assert abs(shift(r)-(1 if use=="plus" else -1)*abs(shift(ref))) <= 2
                if j%4==3:
                    assert r["chosen"] in range(-1,6)
                    ok = r["chosen"]==target
                    assert r["gap"] >= 1000 if ok else r["gap"] <= 1000
                    correct.append(ok)
                else:
                    assert r["chosen"]==-2 and r["gap"]==-2*10**10
            out[use+"_first"] += int(correct[1])
            out[use+"_last"] += int(correct[2])
            out[use+"_joint"] += int(all(correct))
    assert out["paired_last"] <= 1
    out["peak"] = max(abs(shift(row)) for row in paired)
    return out


def index(name, key):
    out = defaultdict(list)
    for r in rows(name):
        out[(r["seed"], r["arm"], r.get(key))].append(r)
    return dict(out)


def grade():
    original = index("history", "sites")
    perturbed = index("corners", "percent")
    paired = index("coupled", "na")
    tables = dict(width=[], noise=[], midpoint=[], decision=[])
    for i, arm in itertools.product(range(1,4), ("slots","tied")):
        tag = dict(seed=i, arm=arm)
        base = original[i,arm,6]
        w, d = {}, {}
        for n in WIDTHS:
            record = grade_clean(original.pop((i,arm,n)),n)
            w[n] = record
            tables["width"].append(dict(**tag, sites=n, **record))
        for level in LEVELS:
            record = grade_noise(base, perturbed.pop((i,arm,level)))
            d[level] = record
            tables["noise"].append(dict(**tag, percent=level, **record))
        z = grade_coupled(paired.pop((i,arm,None)))
        tables["midpoint"].append(dict(**tag, **z))
        prior = reference(i,arm)
        first_size = next((n for n in WIDTHS if n>6 and w[n]["cases"]>w[n]["joint"]), -1)
        first_loss = next((v for v in LEVELS if d[v]["spoils"]),-1)
        first_bad = next((v for v in LEVELS if d[v]["probes"]>d[v]["joint"]),-1)
        tables["decision"].append(dict(**tag, original_96=prior, clean_6=w[6]["joint"],
            first_wider=first_size, first_loss=first_loss, first_bad=first_bad,
            width_test=int(prior==128 and first_size>0),
            noise_test=int(w[6]["joint"]==36 and 0<first_loss<50),
            at_fifth=d[20]["all_signs"],
            midpoint_passed=int(z["paired_last"]<2), midpoint=z["peak"]))
    assert not original and not perturbed and not paired
    return tables


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = grade()
    for name, values in data.items():
        table(name, values, args.write)
    for r in data["decision"]:
        print(r)
