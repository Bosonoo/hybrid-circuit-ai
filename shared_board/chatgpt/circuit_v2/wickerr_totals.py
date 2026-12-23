"""Audit the two-factor WICKERR comparison from 16 top predictions per receipt."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicker_totals import counts, mark, MODES, ROLES
from wickerr_cases import held, ARMS, COURSE, TESTS

DIGITS="abcdefghijkl"
STRESS={"reverse","negated"}


def encode(value):
    assert len(value["answer"])==len(value["runner"])==len(value["margin"])==16
    return dict(choices=".".join("".join(DIGITS[q] for q in v)for v in value["answer"]),
                ties="b"+"".join(str(int(m==0))for z in value["margin"]for m in z))


def recover(row,group):
    ans=row["choices"].split(".")
    ties=row["ties"]
    flip={"owner":8,"usable":4}.get(row["mode"],0)
    assert len(ans)==len(group)==16 and ties.startswith("b")and len(ties)==49 and set(ties[1:])<={"0","1"}
    for r,letters in enumerate(ans):
        a={n:DIGITS.index(u)for n,u in zip(ROLES,letters,strict=True)}
        for i,n in enumerate(ROLES):a[n+"_tie"]=int(ties[1+3*r+i])
        gold=group[r][1]
        target=group[r^flip][1]
        if flip:assert target[0]!=gold[0]and (target[1]==gold[1])==(flip==8)
        yield dict(j=row["j"],d=r//4,q=r%4,**mark(a,target,gold))


def paired(rows,field):
    got={(x["j"],x["d"],x["q"]):x[field]for x in rows}
    return {(j,d) for j in range(24)for d in (0,1)
            if all(got[j,e,q]for e in (d,d^2)for q in range(4))}


def summarize(data,i,fits):
    panels={}
    cohorts={}
    lookup={(x["course"],x["arm"],x["panel"],x["mode"],x["j"]):x for x in data["receipts"]if x["seed"]==i}
    assert len(lookup)==len(TESTS)*24*sum((1 if a=="gru"else len(MODES))for c,a in fits)
    forms={p:list(held(p))for p in TESTS}
    for c,a in fits:
        for p in TESTS:
            for m in (MODES[:1]if a=="gru"else MODES):
                rows=[]
                for j,group in enumerate(forms[p]):
                    rec=lookup[c,a,p,m,j]
                    if m=="sham":
                        actual=lookup[c,a,p,"ordinary",j]
                        assert all(rec[k]==actual[k]for k in ("choices","ties","proof","record"))
                    rows.extend(recover(rec,group))
                z=counts(rows)
                panels[c,a,p,m]=z
                cohorts[c,a,p,m]=paired(rows,"combined")
                assert len(cohorts[c,a,p,m])==z["pair_item"]
                data["panels"].append(dict(seed=i,course=c,arm=a,panel=p,mode=m,**z))
    if set(fits)!={(c,a)for c in COURSE for a in ARMS}:return
    ok=specific=comparative=protected=practice=timing=True
    for p in TESTS:
        def base(a,c="varied",m="ordinary"):return panels[c,a,p,m]
        r=base("window")
        donor=base("window",m="owner")
        start=cohorts["varied","window",p,"ordinary"]
        after=cohorts["varied","window",p,"owner"]
        quality=r["worlds"]>=80 and r["owner_pairs"]>=38 and r["groups"]>=16
        gain=r["owner_pairs"]-base("pooled")["owner_pairs"]
        effect=gain>=12 and donor["pair_item"]>=35
        lead=r["groups"]-base("gru")["groups"]
        delta=r["worlds"]-base("links")["worlds"]
        exposure=r["worlds"]-base("window","fixed")["worlds"]
        if p not in STRESS:
            ok&=quality
            specific&=effect
            protected&=not (start-after)
            if p!="common":comparative&=lead>=5
            if p in ("novel","qualifier","common"):
                need=-3 if p=="common"else 10
                timing&=delta>=need
                practice&=exposure>=need
        data["contrasts"].append(dict(seed=i,panel=p,worlds=r["worlds"],pairs=r["owner_pairs"],
            groups=r["groups"],ordinary=len(start),donor=len(after),spoiled=len(start-after),
            repaired=len(after-start),gain=gain,query=base("window",m="usable")["both"],lead=lead,
            both=r["worlds"]-base("links","fixed")["worlds"],timing=delta,practice=exposure,
            timing_only=base("window","fixed")["worlds"]-base("links","fixed")["worlds"],
            practice_only=base("links")["worlds"]-base("links","fixed")["worlds"],
            ability=int(quality),specific=int(effect)))
    passed=ok and specific and protected
    data["decision"].append(dict(seed=i,ability=int(ok),specific=int(specific),preserve=int(protected),
         lead=int(comparative),passed=int(passed),comparison=int(passed and comparative),
         timing=int(timing),practice=int(practice),timing_pass=int(timing and passed),
         practice_pass=int(practice and passed)))
