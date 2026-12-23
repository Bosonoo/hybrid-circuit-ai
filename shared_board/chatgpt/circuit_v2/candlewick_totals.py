"""Public, pure arithmetic for CANDLEWICK. Preserve absence as a separate outcome."""
from collections import defaultdict
from math import isclose,exp,isfinite

ROLES=("actor","device","signal")
WHEN=("first","after4","after12","after24","after48",*ROLES,"stem")
DIRECT=("job","tool","effect")
LOSS=("confidence","score","loss","lead")


def same(z,k):return int(z[k]==z["truth"])


def panel(key,records):
    assert len(records)==96 and len({(v["change"],v["j"]) for v in records})==96
    slot=key["slot"]
    parity=sum(v["echo"]==v["original"] for v in records)
    base=sum(same(v,"echo")for v in records)
    present=[v for v in records if v["index"]>=0]
    valid=[v for v in present if v["echo"]==v["original"]]
    def count(items,key):return sum(same(v,key)for v in items)
    n=len(present)
    start=count(present,"echo")
    through=count(present,"out")
    said=count(present,"said")
    lost=sum(same(v,"echo")*(1-same(v,"out"))for v in present)
    regained=sum((1-same(v,"echo"))*same(v,"out")for v in present)
    assert through==start-lost+regained
    trained=key["arm"]!="persist"
    accept=int(trained and parity*100>=99*96 and key["mark"]==slot and n>=48)
    direct=[z for z in present if z["ask"]]
    absent=[z for z in records if z["first_item"]<0]
    return dict(**key,n=len(records),parity=parity,source=sum(v["original"]==v["truth"]for v in records),
           initial=base,assigned=sum(v["echo"]in(v["truth"],v["rival"])for v in records),
           same_group=sum(v["echo"]//3==v["truth"]//3 for v in records),
           rival_initial=sum(v["echo"]==v["rival"]for v in records),high_initial=sum(v["initial_p"]>=.8 for v in records),
           high_mistake=sum(v["initial_p"]>=.8 and v["echo"]!=v["truth"]for v in records),
           present=n,correct_at_start=start,correct_before=through,said_right=said,
           all_said=count(records,"said"),missing_speech=sum(v["said"]<0 for v in records),
           rival=sum(v["out"]==v["rival"]for v in present),
           other_group=sum(v["out"]//3!=v["truth"]//3 for v in present),
           said_another=sum(v["said"]>=0 and v["said"]not in(v["truth"],v["rival"])for v in records),
           before_matches_said=sum(v["out"]==v["said"]for v in present),drop=lost,repair=regained,
           all_ask=sum(v["ask"]for v in records),ask_survived=len(direct),
           ask_start=count(direct,"echo"),ask_before=count(direct,"out"),ask_said=count(direct,"said"),
           missing_item=len(absent),missing_correct=count(absent,"echo"),audited=len(valid),
           audited_start=count(valid,"echo"),audited_before=count(valid,"out"),audited_said=count(valid,"said"),
           correct_item=sum(v["first_item"]==v["item"] for v in records),
           marker_match=int(accept),low=int(trained and parity*100>=99*96 and base*10<7*96),
           decline=int(accept and base*5>=4*96 and (start-through)*5>=n),
           uncoupled=int(accept and through*5>=4*n and (through-said)*5>=n))


def examine(r):
    assert r["slot"]in ROLES and r["mark"]in WHEN
    assert 0<=r["j"]<24 and 0<=r["change"]<4
    assert r["index"]>=-1 and r["index"]<=r["pieces"]
    assert r["truth"]!=r["rival"] and r["rival"]//3==r["truth"]//3
    assert 0<=r["echo"]<12 and 0<=r["original"]<12
    assert 0<=r["item"]<12 and -1<=r["first_item"]<12 and -1<=r["said"]<12
    assert r["ask"]in(0,1) and 0<r["initial_p"]<=1
    if r["mark"]=="first":assert r["index"]==0 and r["echo"]==r["out"]
    if r["index"]<0:
        assert r["out"]==-1 and r["rank"]==0 and not any(r[v] for v in LOSS)
    else:
        assert 0<=r["out"]<12 and 0<r["rank"]<=12
        assert 0<r["score"]<=r["confidence"]<=1 and isfinite(r["lead"])
        assert isclose(r["score"],exp(-r["loss"]),rel_tol=1e-6,abs_tol=1e-8)
        if r["out"]==r["truth"]:assert r["rank"]==1 and r["lead"]>=0


def tables(rows):
    groups=defaultdict(list)
    fields=("seed","arm","form","slot","mark")
    for r in rows:
        examine(r)
        groups[tuple(r[k] for k in fields)].append(r)
    result=[]
    for label,batch in sorted(groups.items()):
        result.append(panel(dict(zip(fields,label,strict=True)),batch))
    return result


def leads(panels):
    out=[]
    groups=defaultdict(list)
    for r in panels:
        if r["mark"]==r["slot"]and r["arm"]!="persist":
            groups[(r["arm"],r["form"],r["slot"])].append(r)
    for (a,f,s),cases in sorted(groups.items()):
        n=len(cases)
        assert n==len({v["seed"]for v in cases})
        out.append(dict(arm=a,form=f,slot=s,seeds=n,eligible=int(n==3 and all(v["marker_match"]for v in cases)),
                **{k:int(n==3 and all(v[k]for v in cases)) for k in ("low","decline","uncoupled")}))
    return out
