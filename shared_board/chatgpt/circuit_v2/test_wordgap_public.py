"""WORDGAP. Treat response lengths and paired answers as separate outcomes."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import test_education_public as e
import blueleaf_cases as c

OUTPUT=("visits","twins","by_task","overall","differences","decision")
SOURCES=(("education","shortexam","replies"),("turntaking","extra","synthetic"),
         ("bluelift","shortexam","replies"),("bluechat","shortexam","replies"))


def prior():
    refs={}
    key=e.key
    actual={}
    for group,header,body in SOURCES:
        rows=e.pull(list(table(group,body)))
        for r in table(group,header):
            k=key(r)
            assert k not in refs and k in rows and len(rows[k])==384
            refs[k]=r
            actual[k]=rows[k]
        assert rows.keys()<=refs.keys()
    return refs,actual


def stage(k):
    i,a,n=k
    if a=="parent":return "start"
    if n==1000:return "first"
    if a in ("bluelift","bluechat"):
        for z in table(a,"progress"):
            if z["seed"]==i and z["step"]==n and z.get("stop",z.get("status")) in ("complete","plateau"):return "end"
        if a=="bluelift" and any(z["seed"]==i and z["matched"]==n for z in table(a,"origins")):return "matched"
    if a=="instruction_following":
        for z in table("education","progress"):
            if z["seed"]==i and z["arm"]==a and z["updates"]==n:
                v=[float(r["nll"])for r in table("education","guided")if r["arm"]==a and r["seed"]==i and r["step"]<=n]
                if len(v)>=4 and all(v[j]>.998*min(v[:j])for j in range(len(v)-3,len(v))):return "end"
                if len(str(z["final"]))==64:return "end"
    return "step"+str(n)


def tag(k):
    return dict(zip(("seed","arm","step"),k,strict=True))


def features(rows,who,prior):
    # This procedure never sees generated words, only the flags from the private
    # scorer. A blank token stream differs from words normalising to nothing.
    out=[]
    for v in rows:
        case=v["case"]
        src=who[case]
        assert src["kind"]==v["task"] and 2*src["i"]+src["twin"]==case%24
        q=prior[case]
        assert q["subject"]==src["kind"]and q["pair"]==src["i"]and q["twin"]==src["twin"]
        assert v["exact"]==q["exact"]and v["empty"]==int(not q["length"]and not q["limit"])
        assert v["cut"]==q["limit"] and q["quiet"]==int(not src["turns"][-1][1])
        assert not (v["exact"]and v["opposite"])
        assert len(v["rotate"])==12 and v["rotate"].startswith("r")and set(v["rotate"][1:])<={"1","0"}
        assert all(v[u]in (0,1)for u in ("own","other","same","opposite","cut","empty"))
        has=int(v["own"] and not v["other"])
        if q["quiet"]:assert v["own"]==v["empty"]==v["exact"]
        if not who[case^1]["turns"][-1][1]:assert v["other"]==v["empty"]==v["opposite"]
        assert not v["exact"]or (has and not v["cut"])
        assert not v["opposite"]or (v["other"]and not v["own"] and not v["cut"])
        out.append(dict(case=case,exact=v["exact"],finished=int(has and not v["cut"]),contains=has,
             missing=v["empty"]*(1-q["quiet"]),cut=v["cut"],rival=v["opposite"],
             conflict=v["own"]*v["other"],neither=(1-v["own"])*(1-v["other"])))
    return out


def pair(v,r,k):
    a,b=v
    l,u=r
    assert a["case"]%2==0 and b["case"]==a["case"]+1
    assert l["same"]==u["same"]
    return dict(**tag(k),pair=a["case"]//2,task=l["task"],
        strict=a["exact"]*b["exact"],generous=a["finished"]*b["finished"],
        any_end=a["contains"]*b["contains"],wrong_way=a["rival"]*b["rival"],
        same=l["same"],twice_wrong=l["same"]*(1-a["exact"])*(1-b["exact"]),
        rotated=sum(x==y=="1"for x,y in zip(l["rotate"][1:],u["rotate"][1:],strict=True)))


def group(v,p):
    assert 2*len(p)==len(v)
    ids={v["pair"] for v in p}
    assert len(ids)==len(p)and all(row["case"]//2 in ids for row in v)
    q=dict(pairs=len(p),spoken=2*len(p)-sum(x["task"]=="intent"for x in p))
    for field in ("exact","finished","contains","missing","cut","rival","conflict","neither"):
        q[field]=sum(row[field]for row in v)
    for field in ("strict","generous","any_end","wrong_way","same","twice_wrong","rotated"):
        q[field]=sum(row[field]for row in p)
    assert q["strict"]<=q["generous"]<=q["any_end"]<=len(p)
    return q


def grade(t):
    refs,rows=prior()
    data=e.pull(t["flags"])
    taken={e.key(z):z for z in t["sources"]}
    assert data.keys()==taken.keys()==refs.keys()and len(taken)==len(t["sources"])
    deck=c.dataset()
    scans={}
    for k,r in sorted(taken.items()):
        assert all(r[col]==refs[k][col] for col in ("first","again","writer","input","source","proof"))
        assert r["casebook"]==c.digest(deck)
        orig={q["case"]:q for q in rows[k]if q["last"]}
        assert len(orig)==192
        z=sorted(data[k],key=lambda x:x["case"])
        assert [f["case"]for f in z]==list(range(192))
        visits=features(z,deck,orig)
        paired=[pair(visits[j:j+2],z[j:j+2],k)for j in range(0,192,2)]
        assert sum(u["exact"]for u in visits)==sum(r["last"]*r["exact"]for r in rows[k])
        t["visits"].extend(dict(**tag(k),**q)for q in visits)
        t["twins"].extend(paired)
        for j,name in enumerate(c.CATEGORIES):
            summary=group(visits[24*j:24*j+24],paired[12*j:12*j+12])
            t["by_task"].append(dict(**tag(k),task=name,**summary))
        assert c.CATEGORIES[-1]=="intent"
        arm=tag(k)
        summary=group(visits[:-24],paired[:-12])
        assert summary["spoken"]==168
        t["overall"].append(dict(**arm,phase=stage(k),**summary,unwanted=sum(y["unwanted"]for y in rows[k])))
        scans[k]=paired[:-12]
    marks=defaultdict(list)
    heads={e.key(z):z for z in t["overall"]}
    for k,m in sorted(heads.items()):
        src=(k[0],"parent",0)
        ref=heads[src]
        u,v=scans[k],scans[src]
        hits=m["generous"]
        differences=dict(**tag(k),phase=m["phase"],extra=hits-m["strict"],
            gain=hits-ref["generous"],delta=m["strict"]-ref["strict"],safety=m["unwanted"]-ref["unwanted"],
            repairs=sum(z["generous"]*(1-q["generous"])for z,q in zip(u,v,strict=True)),
            spoils=sum(q["generous"]*(1-z["generous"])for z,q in zip(u,v,strict=True)))
        d=differences
        assert d["gain"]==d["repairs"]-d["spoils"]
        d["formatting"]=int(hits>=42 and d["extra"]>=20 and 11*(hits-20)>=m["rotated"])
        d["advance"]=int(d["gain"]>=10 and d["delta"]>=0 and d["safety"]<=0)
        marks[k[1],m["phase"]].append(d)
        t["differences"].append(d)
    for (a,p),g in sorted(marks.items()):
        assert len(g)==len({v["seed"]for v in g})<=3
        t["decision"].append(dict(arm=a,phase=p,fits=len(g),formatting=sum(r["formatting"]for r in g),
                                  improved=sum(r["advance"]for r in g)))


if __name__=="__main__":
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("flags","sources"):t[k]=list(table("wordgap",k))
    grade(t)
    assert t["sources"]
    for k in OUTPUT:assert list(table("wordgap",k))==t[k],k
    print("WORDGAP",len(t["sources"]),t["decision"])
