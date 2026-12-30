"""Exact small-dictionary lower bounds independent of the closed formulas.

Each adversary selects one of three rivals at each of two positions.
Enumerate every nonempty dictionary. Minimize the projected cost of
covering all its words by decomposing an ordered projection as a mixture
of uniform prefixes. This evaluates individual dictionaries before the
comparison with the class optimum from ALLRIVAL.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations,product
from pathlib import Path
from hashlib import sha256
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from allrival import score
from sourcehull import price
from sourcehull_study import csv_file,setup


LEVELS = (F(1,10),F(1,4),F(1,3),F(17,50),F(173,500),F(7,20),
          F(2,5),F(1,2),F(3,4),F(1))


def variants(words):
    """Order the distinct active rivals at each position. Local ranks start at 0."""
    a,b = (tuple(permutations(sorted(set(col)))) for col in zip(*words))
    return {(len(i),len(j),tuple(sorted((i.index(x),j.index(y)) for x,y in words)))
            for i,j in product(a,b)}


def grid():
    whole = list(product(range(1,4),repeat=2))
    for mask in range(1,1<<9):
        words = tuple(w for j,w in enumerate(whole) if (mask>>j)&1)
        yield mask,sorted(variants(words))


def shortfall(length,letter,t):
    """Greedily minimize along every nonincreasing projection at this position.

    Give the incoming rival advantage t. Assign the budget 1-t to rival
    probability in rank order, each capped at t, skipping that rival.
    No other column can create a larger loss on any prefix.
    """
    left = 1-t
    score_sum = F(0)
    values = []
    for i in range(length):
        spent = min(t,left) if i!=letter else 0
        left -= spent
        score_sum += t-spent
        values.append(score_sum/(i+1))
    return tuple(values)


@lru_cache(None)
def game(rows):
    """Give an ordered-support projection all convex combinations of its prefixes."""
    return 1/price(rows,(1,)*len(rows[0]))[0]


@lru_cache(None)
def by_order(t,shape):
    L,R,words = shape
    costs = tuple((shortfall(L,i,t),shortfall(R,j,t)) for i,j in words)
    out = {}
    for size in (1,2,3,4,9):
        # A projection need only have support at most min(rows, words).
        n = min(size,len(words),L+R)
        if n in out:
            continue
        options = []
        for a in range(max(0,n-R),min(n,L)+1):
            # Remove duplicated supersets only. Shorter prefixes stay available.
            m = tuple(sorted(set(x[:a]+y[:n-a] for x,y in costs)))
            options.append(game(m))
        out[n] = min(options)
    return tuple(out[min(size,len(words),L+R)] for size in (1,2,3,4,9))

def all_words(t,arrangements,check):
    obs = []
    for mask,variants_by_rank in arrangements:
        check()
        bound = [min(c) for c in zip(*(by_order(t,shape) for shape in variants_by_rank))]
        assert t==bound[0]>=bound[1]>=bound[2]>=bound[3]>=bound[4]>0
        if t>=F(1,2):
            assert bound[4]>=(3*t-1)/2
        elif t>=F(1,3):
            assert bound[2]>=t*t and bound[4]>=t-F(1,4)
        assert bound[1]>=t/2
        # Test against attainable comparison values at the listed levels only.
        # 173/500 samples the irrational case. This is not a proof of its optimum.
        for mu in (F(1,25), F(4,25), F(1,4), F(1,2)):
            if mu>t:
                continue
            for n,v in zip((1,2,3,4,9),bound):
                if n==1:
                    best = F(0)
                elif mu>=F(1,4):
                    best = score((2*mu+1)/3,mu)
                elif n==2:
                    best = F(2,15)
                elif n==3:
                    peak = F(2,5) if mu==F(4,25) else F(173,500)
                    best = score(peak,peak*peak)
                else:
                    peak = max(F(1,3),mu+F(1,4))
                    best = score(peak,peak-F(1,4))
                assert score(t,max(mu,v))<=best
        obs.append((mask,*bound))
    data = []
    for i,n in enumerate((1,2,3,4,9),1):
        col = [v[i] for v in sorted(obs)]
        u = min(col)
        digest = sha256(("\n".join(map(str,col))+"\n").encode("ascii")).hexdigest()
        data.append(dict(t=t,rows=n,sets=len(col),lower=u,upper_gain=score(t,u),
                         tied=col.count(u),distinct=len(set(col)),values=digest))
    return data


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--write",action="store_true")
    flags.add_argument("--reverse",action="store_true")
    args = cli.parse_args()
    start = time.monotonic()
    setup()
    def check():
        assert time.monotonic()-start<1800
    tables = []
    choices = list(grid())
    if args.reverse:
        choices = [(i,v[::-1]) for i,v in choices[::-1]]
    for t in (LEVELS[::-1] if args.reverse else LEVELS):
        new = all_words(t,choices,check)
        tables.extend(new)
        print(t,[str(row["lower"])for row in new],game.cache_info().misses,
              round(time.monotonic()-start,3),flush=True)
        by_order.cache_clear()
    ordered = sorted(tables,key=lambda r:(r["t"],r["rows"]))
    assert len(ordered)==50 and all(row["sets"]==511 for row in ordered)
    if args.write:
        assert shutil.disk_usage(HERE).free>(17*1024+100)*2**20
    csv_file(ordered,HERE/"metrics/allrival_limits_001.csv",args.write)
    print("elapsed",round(time.monotonic()-start,3))


if __name__=="__main__":
    main()
