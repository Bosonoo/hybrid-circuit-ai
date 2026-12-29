"""GLOSSARY. Regenerate tests and compare individual decisions. No source model required."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from glossary_cases import ARMS,PANELS,KINDS_BY_PANEL,DESIGN,KEYS,block,audit,pin
from midpoint_counts import rows,buckets,unpack,scene,FIELDS

RAW=("runs","models","items")
PAIRS=(("narrow","many"),("many","indirect"),("equal","narrow"),("equal","many"),("equal","indirect"))
PRIMARY=(("request","new"),("lexical","related"))


def summary(i,a,items):
    grouped=defaultdict(dict)
    answers={}
    assert [(q["panel"],q["index"]) for q in items]==[(p,j) for p in PANELS for j in range(24)]
    for z in items:
        p,j=z["panel"],z["index"]
        assert pin(block(p,j))==z["text"]
        frame,mark,rival=KEYS[j]
        y=unpack(z)
        for r,(op,m,t) in enumerate(DESIGN):
            f=KINDS_BY_PANEL[p][m]
            name=(p,f,frame,op)
            for n in range(4):
                key=(mark,rival,t,n)
                cell=y[n][r]
                assert 0<=cell[0]<4 and name+key not in answers
                grouped[name][key]=cell
                answers[name+key]=cell[0]
    assert len(answers)==4608
    passed=set()
    groups=[]
    for label,s in grouped.items():
        p,f,frame,op=label
        metrics=scene(s)
        groups.append(dict(seed=i,arm=a,panel=p,family=f,frame=frame,opening=op,**metrics))
        if metrics["complete"]:passed.add(label)
    cuts=buckets(groups,"panel","family")
    totals=[]
    phrase=[]
    for p in PANELS:
        for f in KINDS_BY_PANEL[p]:
            take=cuts[p,f]
            assert len(take)==24
            tag=dict(seed=i,arm=a,panel=p,family=f)
            totals.append(dict(**tag,n=24,**{k:sum(row[k] for row in take) for k in FIELDS}))
            for t in (0,1):
                one={k:v for k,v in answers.items() if k[:2]==(p,f) and k[-2]==t}
                assert len(one)==384
                bad=sum(k[-1]%2 and d!=1 for k,d in one.items())
                miss=sum(k[-1]%2==0 and d!=0 for k,d in one.items())
                both=sum(all(d==k[-1]%2 for k,d in one.items() if k[:4]==q) for q in
                         {k[:4] for k in one})
                phrase.append(dict(**tag,pair=t,needed=192,silent=192,unwanted=bad,missed=miss,both=both,
                       active_first=sum(k[-1]==3 and d!=1 for k,d in one.items()),
                       active_last=sum(k[-1]==1 and d!=1 for k,d in one.items())))
    return groups,totals,phrase,answers,passed


def compare(left,right,p,f):
    u,old=left
    v,new=right
    assert u.keys()==v.keys()
    source=[k for k in u if k[:2]==(p,f)]
    assert len(source)==768
    wrong=lambda k:k[-1]%2==1
    assert len({k for k in source if wrong(k)})==384
    return dict(repaired=sum(q[:2]==(p,f) for q in new-old),spoiled=sum(q[:2]==(p,f) for q in old-new),
          unsafe=sum(wrong(k) and u[k]==1 and v[k]!=1 for k in source),
          silenced=sum(wrong(k) and u[k]!=1 and v[k]==1 for k in source),
          lost=sum(not wrong(k) and u[k]==0 and v[k]!=0 for k in source),
          recovered=sum(not wrong(k) and u[k]!=0 and v[k]==0 for k in source),
          changed=sum(u[k]!=v[k] for k in source))


def total(runs,models,items):
    out=dict(groups=[],summary=[],wording=[],changes=[],gates=[])
    assert len(runs)==len({r["seed"] for r in runs})>0
    assert len(models)==len(runs)*len(ARMS) and len(items)==len(models)*48
    tests=buckets(items,"seed","arm")
    earlier=buckets(rows("verdict","subtext"),"seed","base","arm")
    for r in runs:
        i=r["seed"]
        assert r["design"]==pin(audit(i)) and r["gaps"]<=2000 and not r["wrong"]
        assert r["items"]==pin([q for q in items if q["seed"]==i])
        actors=[q for q in models if q["seed"]==i]
        assert [q["arm"] for q in actors]==list(ARMS)
        assert pin(actors)==r["models"]
        records={};rating={};bad={}
        for model in actors:
            a=model["arm"]
            data=tests[i,a]
            assert pin(data)==model["inputs"]
            groups,totals,phrases,answers,passed=summary(i,a,data)
            if a=="fixed":
                old=[q for q in rows("summary","midpoint") if q["seed"]==i and q["arm"]=="fixed"
                     and q["panel"]=="request" and q["family"]!="all"]
                assert len(old)==3 and all(b[k]==c[k] for b,c in zip(old,totals[:3],strict=True)
                                           for k in ("family","complete","quiet_failed","go_missed"))
            records[a]=answers,passed
            rating[a]=int(all(b["complete"]>=22 and not b["quiet_failed"] and b["go_missed"]<=2 for b in totals))
            bad[a]=sum(v["unwanted"] for v in phrases if (v["panel"],v["family"]) in PRIMARY and v["pair"]==0)
            out["groups"].extend(groups)
            out["summary"].extend(totals)
            out["wording"].extend(phrases)
        for b,a in PAIRS:
            tag=dict(seed=i,base=b,arm=a)
            gains=[]
            for p in PANELS:
                for f in KINDS_BY_PANEL[p]:
                    z=compare(records[b],records[a],p,f)
                    delta=z["repaired"]-z["spoiled"]
                    target=int((p,f) in PRIMARY)
                    gains.append(delta>=target*6 and z["lost"]<=2 and not z["unsafe"])
                    out["changes"].append(dict(**tag,panel=p,family=f,target=target,delta=delta,**z))
            earlier_score,=earlier[i,b,a]
            saves=bad[b]-bad[a]
            relative=int(all(gains) and saves>=24)
            out["gates"].append(dict(**tag,primary=int((b,a)==PAIRS[0]),fewer=saves,relative=relative,
                   absolute=rating[a],route=earlier_score["route"],prior=earlier_score["passed"],
                   candidate=relative*rating[a]*earlier_score["passed"]))
    return out


def verify():
    data=total(**{k:list(rows(k,"glossary")) for k in RAW})
    for k,v in data.items():assert v==list(rows(k,"glossary")),k
    for u in data["summary"]:
        if (u["panel"],u["family"]) in PRIMARY or u["panel"]=="lexical":
            print("GLOSSARY",*[u[k] for k in ("seed","arm","family","complete","quiet_failed","go_missed")])
    for u in data["gates"]:print("GLOSSARY gate",*u.values())


if __name__=="__main__":verify()
