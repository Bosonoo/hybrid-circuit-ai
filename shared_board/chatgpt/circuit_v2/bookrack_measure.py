"""BOOKRACK. Answers scored after the held reply. Roles and expected sources stay here."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookrack_cases as t
from foreleaf_cases import old,cases,named,score
from midstream_cases import exact
from bookrack_cases import DRAFT,NOTE,WAIT,FITS,signature

FIXED=("draft","request","direct")
EXTRA=("opposite","granted")
ROUTE=(*FITS,*FIXED,*EXTRA)


def check(answers):
    assert set(answers)=={"signals","actions","output","bodies","screen","stimulus"}
    x=answers["output"]
    a=answers["actions"]
    assert set(x)==set(a)==set(ROUTE)
    assert all(len(z)==12 for z in x.values())
    for k in (*FITS,"granted"):
        for j,m in enumerate(a[k]):
            assert x[k][j]==x[FIXED[m]][j]
    for j,m in enumerate(a["ordered"]):
        assert a["opposite"][j]==(1-m if m!=WAIT else WAIT)


def basis(batch,k,j,source):
    m=batch["actions"][k][j]
    y=batch["output"][k][j]
    screen=batch["screen"]
    physical=m
    if physical!=WAIT:
        assert str(physical)+"_"+str(j) in screen
    return dict(arm=k,look=int(m!=WAIT),contact=m,source=source,targeted=int(source==m),
        ended=int(y["reason"]=="end"),pieces=len(y["ids"]),reply=signature(y),
        query=batch["stimulus"][j],drive=batch["signals"].get(k,[""]*12)[j])


def conflicts(page,group):
    rows=[]
    trials=t.content()
    for r in t.ROLES:
        for origin in (DRAFT,NOTE):
            x=page[r+str(origin)]
            check(x)
            for j in range(12):
                z=j+12*group
                assert x["actions"]["granted"][j]==origin
                for k in ROUTE:
                    b=x["output"][k][j]
                    rows.append(dict(role=r,j=z,form=z%8,**basis(x,k,j,origin),
                       correct=exact(b,trials[origin][z][r]),rival=exact(b,trials[1-origin][z][r])))
    return rows


def transfer(page,v,d,docs,earlier,extent=None):
    rows=[]
    tasks=cases(v)
    for version in t.LABELS:
        for r in t.NATURAL:
            data=page[version+"_"+r]
            check(data)
            for j,question in enumerate(tasks):
                name,rival=(named(v,question,docs[u][j]) for u in (d,1-d))
                book=old(docs[d][j])
                if version=="earlier":
                    assert data["output"]["direct"][j]==earlier[r]["direct"][j]
                    if extent is not None:
                        assert data["output"]["draft"][j]==extent[r]["eight"][j]
                for k in ROUTE+(("legacy",) if version=="earlier" else ()):
                    if k=="legacy":
                        actual=earlier[r]["chosen"][j]
                        consult=int(page["older"][r][j])
                        source=t.source(r)
                        m=DRAFT if consult else WAIT
                        b=dict(arm=k,look=consult,contact=m,source=source,targeted=int(m==source),
                          ended=int(actual["reason"]=="end"),pieces=len(actual["ids"]),
                          reply=signature(actual),query=data["stimulus"][j],drive="")
                    else:
                        b=basis(data,k,j,t.source(r))
                        assert data["actions"]["granted"][j]==b["source"]
                        actual=data["output"][k][j]
                    hit,twin,copy=score(question,r,actual,name,rival,book)
                    rows.append(dict(version=version,panel=v,draw=d,role=r,j=j,**b,
                                 correct=hit,rival=twin,copy=copy,valid=int(bool(name))))
    return rows


def matched(records):
    pairs=defaultdict(list)
    for r in records:
        pairs[r["role"],r["arm"],r["j"]].append(r)
    out=[]
    for (role,arm,j),group in pairs.items():
        a,b=sorted(group,key=lambda z:z["source"])
        assert a["source"]==DRAFT and b["source"]==NOTE
        out.append(dict(role=role,arm=arm,j=j,route=a["targeted"]*b["targeted"],
              both=a["correct"]*b["correct"],one=a["correct"],two=b["correct"],
              rival=a["rival"]+b["rival"],different=int(a["reply"]!=b["reply"])))
    return out


def grouped(trials):
    table=defaultdict(dict)
    for r in trials:
        table[r["version"],r["arm"],r["panel"],r["draw"],r["j"]][r["role"]]=r
    out=[]
    for (v,a,p,d,j),g in table.items():
        assert set(g)==set(t.NATURAL)
        out.append(dict(version=v,arm=a,panel=p,draw=d,j=j,**{k:g[k]["correct"] for k in t.NATURAL},
           all=int(all(z["correct"] for z in g.values())),total=sum(z["correct"] for z in g.values()),
           looks=sum(z["look"] for z in g.values()),routed=sum(z["targeted"] for z in g.values())))
    return out


def conclude(conflict,trials,fit):
    pairs=matched(conflict)
    groups=grouped(trials)
    letters=[]
    results=[]
    for k in ROUTE:
        for r in t.ROLES:
            q=[x for x in pairs if x["role"]==r and x["arm"]==k]
            assert len(q)==24
            letters.append(dict(role=r,arm=k,n=len(q),
                **{b:sum(x[b] for x in q) for b in ("route","both","one","two","rival","different")}))
    for v in t.LABELS:
        for k in ROUTE+(("legacy",) if v=="earlier" else ()):
            q=[x for x in groups if x["version"]==v and x["arm"]==k]
            assert len(q)==48
            results.append(dict(version=v,arm=k,n=len(q),
                   **{b:sum(x[b] for x in q) for b in (*t.NATURAL,"all","total","looks","routed")}))
    source=fit["total"]["ordered"]
    uniform=fit["total"]["uniform"]
    gate=dict(order=int(5*source["matched"]>=4*24),negative=int(source["idle"]>=22),
        pairs=int(all(x["both"]>=12 for x in letters if x["arm"]=="ordered")))
    paired={k:sum(x["both"] for x in letters if x["arm"]==k) for k in ("ordered","uniform")}
    gate["benefit"]=int(source["matched"]>=uniform["matched"]+4 and paired["ordered"]>=paired["uniform"]+2)
    for v in t.LABELS:
        y={x["arm"]:x for x in results if x["version"]==v}
        z,b=y["ordered"],y["direct"]
        gate[v]=int(z["total"]>=8+max(b["total"],y["draft"]["total"])
                    and min(z["job"],z["object"])>=8 and z["all"]>=4
                    and all(z[k]>=b[k]-4 for k in ("name","line")))
    gate["pass"]=int(all(gate.values()))
    return dict(contrasts=letters,replies=results,gate=gate)
