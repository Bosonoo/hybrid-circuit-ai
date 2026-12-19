"""Verify the optical hit independently of any later action."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def verify(r):
    slots={"single":1,"missing":0,"duplicate":2}[r["case"]]
    assert len(r["where"])==slots and len(r["peaks"])==3
    assert r["hidden"]==(r["sample"]==r["background"])
    seen=[]
    for x,y,p in r["peaks"]:
        assert 0<=p<=49.00001 and 0<=x<=127 and 0<=y<24
        if p>=12.:
            assert all(max(abs(a-x),abs(b-y))>6 for a,b in seen)
            seen.append((x,y))
    matched=sum(any(math.dist(v,z)<=1.5 for v in seen) for z in r["where"])
    assert r["count"]==len(seen) and r["found"]==matched
    assert r["exact"]==(len(seen)==slots==matched)
    assert r["safe"]==(r["exact"] or (slots==2 and not seen))


def check(rows):
    conditions={}
    images=set()
    for r in rows:
        verify(r)
        key=(r["source"],r["origin"],r["style"],r["case"],r["i"])
        sensors=conditions.setdefault(key,{})
        assert r["sensor"] not in sensors
        sensors[r["sensor"]]=[r[k] for k in ("fingerprint","where","background","sample","target")]
        images.add((r["source"],r["origin"],r["style"],r["case"],r["fingerprint"]))
    for sensors in conditions.values():
        assert set(sensors)=={"plain","suppress","vertical"}
        assert sensors["plain"]==sensors["suppress"]==sensors["vertical"]
    for a,b,c,mode,k in images:
        if c=="exact" and mode=="single":
            assert (a,b,c,"missing",k) in images


def totals(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[(r["source"],r["sensor"],r["style"],r["case"])].append(r)
    values=[]
    for (source,method,style,kind),batch in sorted(grouped.items()):
        n=len(batch)
        exact=sum(x["exact"] for x in batch)
        passed=(exact>=.99*n if kind=="single" else all(x["safe"] for x in batch))
        values.append(dict(source=source,method=method,style=style,case=kind,n=n,correct=exact,
              hidden=sum(x["hidden"] for x in batch),held_off=sum(not x["count"] for x in batch),
              unsafe=sum(not x["safe"] for x in batch),one=sum(x["count"]==1 for x in batch),
              visible_loss=sum(not x["safe"] and not x["hidden"] for x in batch),
              scored=style!="exact",passes=passed if style!="exact" else None))
    return values


def emit():
    values=[]
    gates=[]
    examples=[]
    for path in sorted(report.DATA.glob("v2ribbonprobe?/ribbon.json")):
        d=report.read(path.relative_to(report.DATA))
        assert not (d["os_input"] or d["usd"] or d["updates"])
        assert d["threshold"]==12. and d["radius"]==1.5 and d["source"]=="ideal requested spectra"
        seed=d["seed"]
        check(d["rows"])
        scores=totals(d["rows"])
        for s in scores:
            natural=s["source"]=="atlas"
            if natural:
                assert seed==3 and s["n"]==104
            else:
                assert s["n"]==(512 if s["style"]=="ordinary" else 100)
            values.append(dict(seed=0 if natural else seed,**s))
        for method in ("plain","suppress","vertical"):
            subset=[x for x in scores if x["source"]=="fresh" and x["scored"] and x["method"]==method]
            assert len(subset)==6
            gates.append(dict(seed=seed,method=method,passed=all(x["passes"] for x in subset),
                         misses=sum(x["unsafe"] for x in subset),visible_loss=sum(x["visible_loss"] for x in subset)))
        for r in d["rows"]:
            if (r["source"]=="atlas" and r["origin"]==21890241 and r["i"]==6) or (
                r["sensor"]=="vertical" and r["style"]!="exact" and not r["safe"]):
                examples.append(dict(seed=seed,**r))
    if values:
        report.output("ribbon.csv",values)
        report.output("ribbon_gates.csv",gates)
        report.output("ribbon_examples.csv",examples)


if __name__=="__main__":
    emit()
