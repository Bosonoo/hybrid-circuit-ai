"""Reconstruct closed answer counts and contrasts from compact public records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twoends_cases as c
from wickerr_totals import recover,counts,encode,ROLES

INTERVENTIONS=("ordinary","owner","usable","no_links")


def modes(mode):
    return INTERVENTIONS[:1]if mode=="gru"else INTERVENTIONS


def compress(g):
    assert set(g)=={"reads","delta"}and 0<=g["delta"]<.001
    sh=g["reads"].get("sham")
    if sh is not None:assert sh==g["reads"]["ordinary"]
    entries=[]
    for op in INTERVENTIONS:
        if op not in g["reads"]:break
        sample=encode(g["reads"][op])
        entries.append(sample["choices"]+sample["ties"])
    return "|".join(entries)


def unpack(record):
    raw=record["answers"].split("|")
    for name,value in zip(modes(record["mode"]),raw,strict=True):
        assert len(value)==112
        yield name,dict(mode=name,j=record["j"],choices=value[:-49],ties=value[-49:])


def decoded(table,mode,panel):
    words={}
    for j,group in enumerate(c.held(panel)):
        for intervention,item in unpack(table[mode,panel,j]):
            words.setdefault(intervention,[]).extend(recover(item,group))
    return words


def summarize(data,i):
    rows=[z for z in data["records"]if z["seed"]==i]
    table={(z["mode"],z["panel"],z["j"]):z for z in rows}
    assert len(rows)==len(table)==len(c.ALL)*len(c.MODES)*24
    numeric={}
    success={}
    for row in rows:
        if row["mode"] in ("back","double","both"):
            zero=table["normal",row["panel"],row["j"]]
            for (op,cur),(second,base) in zip(unpack(row),unpack(zero),strict=True):
                assert op==second
                for a,b in zip(cur["choices"].split("."),base["choices"].split("."),strict=True):
                    assert a[1:]==b[1:]
                for k in range(16):assert cur["ties"][3*k+2:3*k+4]==base["ties"][3*k+2:3*k+4]
    for arm in c.MODES:
        for panel in c.ALL:
            branch=decoded(table,arm,panel)
            for op,values in branch.items():
                stats=counts(values)
                numeric[arm,panel,op]=stats
                data["panels"].append(dict(seed=i,mode=arm,panel=panel,op=op,**stats))
                if op=="ordinary":
                    check={(v["j"],v["d"],v["q"]):v["exact"]for v in values}
                    success[arm,panel]={(j,d)for j in range(24)for d in range(4)
                        if all(check[j,d,q]for q in range(4))}
                    assert len(success[arm,panel])==stats["worlds"]
    for arm in c.MODES:
        taken=success[arm,"take"]
        given={(j,d^2)for j,d in success[arm,"give"]}
        passive=success[arm,"passive"]
        active=success[arm,"active"]
        data["paired"].append(dict(seed=i,mode=arm,active_both=len(active&passive),
            active_only=len(active-passive),passive_only=len(passive-active),
            transfers=len(taken&given),taken_only=len(taken-given),given_only=len(given-taken),
            neither=96-len(taken|given)))
    order=direction=keep=advantage=True
    for p in c.ALL:
        focus=numeric["both",p,"ordinary"]
        baseline=numeric["normal",p,"ordinary"]
        gap=focus["worlds"]-baseline["worlds"]
        gain=focus["worlds"]-numeric["double",p,"ordinary"]["worlds"]
        donor=numeric["both",p,"owner"]["pair_item"]
        count=focus["worlds"]
        correct=count>=80 and focus["owner_pairs"]>=38 and focus["groups"]>=16 and donor>=35
        lead=focus["groups"]-max(numeric[z,p,"ordinary"]["groups"]for z in ("pooled","gru"))
        if p in ("reverse","passive"):order&=correct and min(gap,gain)>=40
        if p=="active":order&=correct
        if p in ("take","give"):direction&=correct
        if p=="joined":direction&=count>=80
        if p in c.CLAUSE:advantage&=lead>=5
        fresh=success["both",p]
        old=success["normal",p]
        if p in c.prior.TESTS and p!="reverse":keep&=(gap>=-3 and len(old-fresh)<=3)
        data["changes"].append(dict(seed=i,panel=p,original=baseline["worlds"],new=count,
            gain=gap,doubled=gain,cured=len(fresh-old),spoiled=len(old-fresh),
            pairs=focus["owner_pairs"],groups=focus["groups"],exchange=donor,lead=lead))
    a=next(z["transfers"]for z in data["paired"]if z["seed"]==i and z["mode"]=="both")
    direction&=a>=75
    data["decision"].append(dict(seed=i,order=int(order),retained=int(keep),transfers=a,
         direction=int(direction),lead=int(advantage),limited=int(order and keep),
         passed=int(order and keep and direction and advantage)))
