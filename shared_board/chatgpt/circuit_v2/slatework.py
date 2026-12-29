"""SLATEWORK. Split first-piece, stopping, transfer direction and name failures on free outputs."""
from pathlib import Path
import sys,json,hashlib,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_counts as w
from loom_counts import rows,buckets
from worksheet_counts import pin,tidy,LEVELS,KEYS
from report import output

STUDY="slatework"
WAVES=("first","solo","proposed","exact","valid","win","loss","miss","alternate","wrong_name",
       "opposite","rest","numeric","entered","silence","fst","cut","early","suffix","after","bad","dropped")


def divergence(expected,actual):
    assert expected[-1]==3 and len(expected)>=2 and actual
    n=next((k for k,(a,b) in enumerate(zip(expected,actual))if a!=b),min(len(expected),len(actual)))
    if n==len(expected)==len(actual):return n,"exact"
    if not n:return n,"silence"if actual[0]==3 else"fst"
    if n==len(actual):return n,"cut"
    assert n<len(expected)
    if actual[n]==3:return n,"early"
    if expected[n]==3:return n,"suffix"
    return n,"after"


def compare(r,key,log,lex):
    name=w.answers_for(r)[key]
    opposite=r["n"]+(-1 if r["rev"]else 1)*(r["k"]+int(key=="count"and r["panel"]=="long"))
    name_goal=key in KEYS[:2]
    rival=r["answers"][1+(key=="giver")]if name_goal else str(opposite)
    canon=list(lex.ids(name))+[3]
    assert all(lex.legal[t]for t in canon)
    actual=log["ids"]
    assert lex.decode(actual)==log["text"]and (3 in actual)==log["ended"]
    assert len(actual)==len(log["solo"])==len(log["attempt"])
    assert log["bad"]==sum(x!=y for x,y in zip(actual,log["attempt"],strict=True))
    n,cause=divergence(canon,actual)
    speak=tidy(log["text"])
    good=tidy(name)==speak and not log["bad"] and log["ended"]
    if good and cause!="exact":cause="alternate"
    full=canon[0]
    a,b,c=actual[0],log["solo"][0],log["attempt"][0]
    z=dict(goal=pin(full),written=pin(a),base=pin(b),attempt=pin(c),target=pin(tidy(name)),
           answer=pin(speak),width=len(canon)-1,letters=len(name),location=n,
           first=int(a==full),solo=int(b==full),proposed=int(c==full),valid=int(good),entered=int(a!=3),
           win=int(a==full and b!=full),loss=int(a!=full and b==full),miss=int(not good),
           wrong_name=int(name_goal and speak==tidy(rival)),
           opposite=int(not name_goal and speak==rival and name!=rival),
           rest=int(not name_goal and speak==str(r["n"])),numeric=int(bool(re.fullmatch("[0-9]+",speak))),
           bad=int(log["bad"]>0),dropped=int(not log["ended"]),stamp=pin(log))
    for k in ("silence","fst","cut","early","suffix","after","alternate","exact"):
        z[k]=int(k==cause)
    assert cause!="exact"or good
    return z


def loadrun(h,i,a):
    from brocade_verify import Lexicon
    lex=Lexicon(h,i)
    d=h/"v2worksheet30"/str(i)/a/"answers"
    assert d.resolve()==d
    def read(p):
        item=json.loads(p.read_bytes())
        assert pin(item["proof"])==item["digest"]
        return item["proof"]
    info=read(d/"model.json")
    assert (info["seed"],info["arm"])==(i,a) and info["deck"]==w.audit()
    assert info["runner"]==hashlib.sha256(Path(__file__).with_name("worksheet_run.py").read_bytes()).hexdigest()
    tasks=w.trials()
    checks={}
    data=[]
    for r in tasks:
        p,j,b=r["panel"],r["j"],r["rev"]
        z,y=[read(d/f"{p}_{j}_{b}_{s}.json")for s in ("exam","repeat")]
        assert z==y and z["case"]==pin(r) and z["source"]==pin(info)
        checks[f"{p}/{j}/{b}"]=pin(z)
        assert hashlib.sha256((d/f"{p}_{j}_{b}_state.pt").read_bytes()).hexdigest()==z["data"]["saved"]
        logs=z["data"]["log"]
        for key,msg in w.fields(r).items():
            if key in ("silent","tell"):continue
            r0=logs[key]
            assert r0["query"]==pin(msg) and (r0["before"] is None if key=="math"else r0["before"]==logs["silent"]["after"])
            data.append(dict(seed=i,arm=a,panel=p,j=j,rev=b,kind=key,**compare(r,key,r0,lex)))
    assert checks==read(d/"exam.json")==read(d/"repeat.json")
    return dict(seed=i,arm=a,author=info["model"],exam=pin(checks),deck=info["deck"],code=pin(info),
                items=pin(data)),data


def totals(group):
    d={x:sum(v[x]for v in group)for x in WAVES}
    assert d["valid"]==d["exact"]+d["alternate"] and d["miss"]+d["valid"]==len(group)
    assert d["miss"]==sum(d[k]for k in ("silence","fst","cut","early","suffix","after"))
    assert d["first"]==d["solo"]+d["win"]-d["loss"]
    return dict(n=len(group),**d)


def twinned(g):
    assert [r["rev"]for r in g]==[0,1]and g[0]["j"]==g[1]["j"]
    a,b=g
    same=lambda name:int(a[name]==b[name])
    need=1-same("goal")
    return dict(want=need,different=1-same("target"),same=same("answer"),copied=same("answer")*a["entered"]*b["entered"],
        both=a["valid"]*b["valid"],raw=need*(1-same("base")),prop=need*(1-same("attempt")),
        chose=need*(1-same("written")),raw_pair=need*a["solo"]*b["solo"],written_pair=need*a["first"]*b["first"])


def aggregate(runs,items):
    groups=buckets(items,"seed","arm")
    original={(r["seed"],r["arm"]):r for r in rows("origins","worksheet")}
    proofs={(x["seed"],x["arm"],x["panel"],x["j"],x["rev"],x["kind"]):x for x in rows("answers","worksheet")}
    assert len(groups)==len(runs)>0
    summary=[]
    pairs=[]
    readings=[]
    width=[]
    for z in runs:
        i,a=z["seed"],z["arm"]
        values=groups[i,a]
        assert len(values)==720 and pin(values)==z["items"] and z["deck"]==w.audit()
        if (i,a)in original:
            assert all(z[k]==original[i,a][k]for k in ("author","exam","deck"))
            for v in values:
                o=proofs[i,a,v["panel"],v["j"],v["rev"],v["kind"]]
                assert o["ok"]==v["valid"] and o["stamp"]==v["stamp"] and o["symbol"]==v["answer"]
        for (p,k),contacts in buckets(values,"panel","kind").items():
            assert len(contacts)==24
            tag=dict(seed=i,arm=a,panel=p,kind=k)
            twins=[twinned(contacts[n:n+2])for n in range(0,24,2)]
            summary.append(dict(**tag,**totals(contacts)))
            pairs.append(dict(**tag,**{x:sum(t[x]for t in twins)for x in twins[0]}))
        for (k,n),contacts in buckets(values,"kind","width").items():
            width.append(dict(seed=i,arm=a,kind=k,width=n,**totals(contacts)))
        for (p,j,b),wires in buckets(values,"panel","j","rev").items():
            signals={q["kind"]:q for q in wires}
            u,v,t=[signals[k]for k in KEYS]
            roles=u["valid"]*v["valid"]
            eq=lambda key:int(u[key]==v[key])
            readings.append(dict(seed=i,arm=a,panel=p,j=j,rev=b,roles=roles,amount=t["valid"],
                   role_only=roles*(1-t["valid"]),number_only=(1-roles)*t["valid"],both=roles*t["valid"],
                   same_name=eq("answer"),same_first=eq("written"),same_raw=eq("base"),distinct=1-eq("goal")))
    return dict(summary=summary,pairs=pairs,width=width,readings=readings)


def launch(h,plans):
    records=[]
    data=[]
    for plan in plans:
        i,n=map(int,plan.split("/"))
        assert i in (1,2,3)and 1<=n<=4
        for a in w.ARMS[:n]:
            log,detail=loadrun(h,i,a)
            records.append(log)
            data.extend(detail)
    assert len(records)>=len(list(rows("runs",STUDY)))
    results=dict(runs=records,items=data,**aggregate(records,data))
    for name,block in results.items():
        for j in range(0,len(block),480):output(f"{STUDY}_{name}_{j//480+1:03d}.csv",block[j:j+480])


def verify():
    runs,items=[list(rows(k,STUDY))for k in ("runs","items")]
    for k,v in aggregate(runs,items).items():assert list(rows(k,STUDY))==v
    for who,group in buckets(items,"seed","arm","kind").items():print("SLATEWORK",*who,*totals(group).values())


if __name__=="__main__":
    if len(sys.argv)>1:launch(Path(sys.argv[1]),sys.argv[2:])
    verify()
