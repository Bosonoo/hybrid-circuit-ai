"""RAVEL. Public independent recount of frozen counterfactuals."""
from pathlib import Path
import csv,sys,hashlib
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitch_counts as score
from hemstitch_counts import dump,ROOT,ANSWER,VISIT

MODES=("actual","hold","source","reverse","exact")


def read(path,*,typed=False):
    with path.open(encoding="ascii",newline="")as f:
        rows=list(csv.DictReader(f))
    if typed:return [{k:v if k in ("panel","arm")else int(v)for k,v in r.items()}for r in rows]
    return rows


def prior():
    d={(x["seed"],x["arm"],x["panel"],x["j"]):x for x in read(score.dest("items"),typed=True)}
    assert len(d)==6912
    return d


def aggregate(rows):
    table=prior()
    data=defaultdict(list)
    for u in rows:
        i,a,p,j=(u[k]for k in ("seed","arm","panel","j"))
        q=table.pop((i,a,p,j))
        assert q["exact"]==u["actual"]
        for k in MODES:
            assert 0<=u[k]<=VISIT and (u[k]^u["actual"])&~(16+32+64)==0
        if j%2:assert u["hold"]==u["source"]==u["actual"]
        else:assert u["reverse"]==u["actual"]and u["exact"]==u["hold"]
        key=i,a,p
        assert j==len(data[key])
        data[key].append(u)
    assert not table
    summaries=[]
    for (i,a,p),group in sorted(data.items()):
        assert len(group)==192
        false,true=group[::2],group[1::2]
        twins=list(zip(false,true))
        def both(mode,mask):
            return sum((v[mode]&w[mode]&mask)==mask for v,w in twins)
        common=dict(seed=i,arm=a,panel=p,n=96,
            true_firm=sum(x["prob"]>=500000000 for x in true),
            imagined_firm=sum(x["prob"]>=500000000 for x in false),
            select=sum(u["prob"]<500000000<=v["prob"]for u,v in twins),
            short_select=sum(u["short"]<500000000<=v["short"]for u,v in twins),
            positive=sum(v["prob"]-u["prob"]>100 for u,v in twins),
            separation=sum(v["prob"]-u["prob"]>=500000000 for u,v in twins),
            margin=sum(v["logodds"]-u["logodds"]>=1000000 for u,v in twins),
            opposing=sum(u["extra"]-v["extra"]>=1000000 for u,v in twins))
        for mode in MODES:
            right=both(mode,32)
            repairs=sum((u[mode]&v[mode]&32)and not(u["actual"]&v["actual"]&32)for u,v in twins)
            lost=sum((u["actual"]&v["actual"]&32)and not(u[mode]&v[mode]&32)for u,v in twins)
            assert repairs-lost==right-both("actual",32)
            summaries.append(dict(**common,mode=mode,implied=right,repaired=repairs,lost=lost,
                         paired=both(mode,VISIT),factual=both(mode,ANSWER),unrelated=both(mode,64)))
    selected={ (x["seed"],x["mode"]):x for x in summaries
               if x["arm"]=="line" and x["panel"]=="old_far"}
    decision=[]
    for i in (1,2,3):
        hold=selected[i,"hold"]["implied"]
        gap=hold-selected[i,"actual"]["implied"]
        space=abs(hold-selected[i,"source"]["implied"])
        exact=selected[i,"exact"]["implied"]
        decision.append(dict(seed=i,gain=gap,distance=space,exact=exact,
                             fixed=int(gap>=32),near=int(space<=8),ideal=int(exact>=80)))
    return dict(summary=summaries,decision=decision)


def path(k):
    assert k in ("items","runs","summary","decision")
    return ROOT/f"ravel_{k}_001.csv"


def save(rows,runs):
    data=dict(items=rows,runs=runs,**aggregate(rows))
    raw={path(k):dump(v)for k,v in data.items()}
    assert sum(map(len,raw.values()))<24*2**20
    for f,b in raw.items():
        if f.exists():assert b==f.read_bytes().replace(b"\r\n",b"\n")
    for f,b in raw.items():
        if not f.exists():
            with f.open("xb")as stream:stream.write(b)


def verify():
    rows=read(path("items"),typed=True)
    runs=read(path("runs"))
    assert len(runs)==9 and len(set((x["seed"],x["arm"])for x in runs))==9
    old=read(score.dest("runs"))
    for r in runs:
        fit,=[x for x in old if (x["seed"],x["arm"])==(r["seed"],r["arm"])]
        assert fit["final"]==r["parent"]and fit["deck"]==r["deck"]
        group=[u for u in rows if (u["seed"],u["arm"])==(int(r["seed"]),r["arm"])]
        assert score.proof(group)==r["receipt"] and len(group)==768
    data=aggregate(rows)
    for k,v in data.items():
        assert path(k).read_bytes().replace(b"\r\n",b"\n")==dump(v)
    print("RAVEL",len(rows),"held visits",data["decision"])


if __name__=="__main__":
    assert not sys.flags.optimize
    verify()
