"""Recount the simulated rereading test from PASTPAGE tables. Standard library only."""
import csv
import io
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent/"metrics"
SITE=tuple(product((0,1),repeat=4))
MODES=("own","deny","swap")
ROLES=("original","current","mentioned","visible")


def source(root,part):
    for f in sorted(root.glob("pastpage_"+part+"_*.csv")):
        with f.open(newline="",encoding="utf-8-sig") as src:
            yield from csv.DictReader(src)


def identity(r):
    return r["writer"],int(r["seed"]),r["condition"]


def check(trials):
    # One row means a whole question on one branch, including real failures.
    index={}
    for z in trials:
        if z["role"] not in ROLES:
            continue
        key=tuple(int(z[k]) for k in ("j","draw","variant","change"))
        idx=key,z["role"],z["mode"]
        assert key in SITE and idx not in index and z["mode"] in MODES
        index[idx]=z
    return index


def compare(index,site,role):
    a,b,c=[index.get((site,role,k)) for k in MODES]
    def flag(r,k):
        if r is None:
            return 0
        n=int(r[k])
        assert n in (0,1)
        return n
    if a and c:
        # Swap only the manuscript. Same accepted state, visible pixels
        # before revealing a page and same sequence up to that point.
        assert all(a[k]==c[k] for k in ("begin","seen","prefix","extra","required"))
        assert flag(a,"pair")==flag(c,"pair")
    if a and b:
        assert a["begin"]==b["begin"]
        assert flag(a,"extra")==flag(b,"extra")
        assert not flag(b,"eyes")
    old,own,swap=(flag(r,"clean") for r in (b,a,c))
    optional=flag(a,"extra")
    suggested=flag(a,"required")
    pair=flag(a,"pair")
    assert not optional or not suggested
    recovery=int(bool(b and own and not old and optional and flag(a,"eyes")))
    # The donor must be valid and different, the substituted response
    # must actually reproduce it, and it must fail the historical question.
    moves=int(bool(recovery and pair and role!="visible" and flag(c,"eyes") and
                   not swap and flag(c,"other") and not flag(a,"other")))
    return dict(n=1,missing=int(any(row is None for row in (a,b,c))),
                eligible=flag(a,"valid"),paired=pair,checks=optional,
                required=suggested,inspected=flag(a,"eyes"),denied=old,
                own=own,exchanged=swap,repaired=int(b is not None and own>old),spoiled=int(a is not None and own<old),
                voluntary_repair=recovery,other_word=flag(c,"other"),donor_repair=moves,
                any_violation=int(any(flag(z,"violation") for z in (a,b,c))))


def overview(root=ROOT):
    by=defaultdict(list)
    for r in source(root,"actions"):
        by[identity(r)].append(r)
    used=set()
    for fit in source(root,"trial"):
        key=identity(fit)
        assert key not in used
        used.add(key)
        trials=by[key]
        assert len(trials)==int(fit["rows"])
        assert all(r["replayed"]==fit["replayed"] for r in trials)
        if not int(fit["complete"]):
            continue
        index=check(trials)
        for role in ROLES:
            measures={s:compare(index,s,role) for s in SITE}
            for j in (-1,0,1):
                rows=[(s,t) for s,t in measures.items() if s[-1]==j or j<0]
                sums={k:sum(x[k] for _,x in rows) for k in rows[0][1]}
                assert sums["n"]==(16 if j<0 else 8)
                groups={s[:2] for s,t in rows if t["voluntary_repair"]}
                donors={s[:2] for s,t in rows if t["donor_repair"]}
                yield dict(writer=key[0],seed=key[1],condition=key[2],
                 replayed=int(fit["replayed"]),role=role,change=j,**sums,
                 distinct_drafts=len(groups),distinct_donor_drafts=len(donors))
    assert set(by)<=used


def public(build=False,root=ROOT):
    rows=list(overview(root))
    assert rows
    out=io.StringIO()
    f=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    f.writeheader()
    f.writerows(rows)
    dest=root/"reread_audit.csv"
    if build and (not dest.exists() or dest.read_text(encoding="utf-8")!=out.getvalue()):
        dest.write_text(out.getvalue(),encoding="utf-8",newline="\n")
    assert dest.read_text(encoding="utf-8")==out.getvalue()
    for r in rows:
        if (r["role"],r["change"]) in (("original",-1),("current",1)):
            print(*(r[k] for k in ("writer","seed","condition","replayed","role","n",
                   "checks","denied","own","exchanged","voluntary_repair","donor_repair")))
    return len(rows)


if __name__=="__main__":
    assert not sys.flags.optimize
    print(public("--build" in sys.argv))
