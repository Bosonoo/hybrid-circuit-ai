"""FIRSTSTOP. No new rollout. Score both views and both banks as submitted."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from firststop_measure import mark,group
from leafmark_scores import base,report,folder,freeze,digest,sig,read,r,ARMS,LOCK,TESTS,TWIN
from leafmark_run import sources


def measure(t,tag,loc,inputs,panel,settings):
    study=panel=="draft"
    out=defaultdict(list)
    for d in inputs:
        j=d["i"]
        case=("paper" if study else "check")+str(j)
        p=loc/(case+".json")
        z=base.fetch(p)
        assert z["settings"]==sig(settings) and z["number"]==j and z["original"]==int(study)
        private=p.with_suffix(".private")
        assert z["private"]==digest(private)
        responses=read(private)
        if study:
            source=r.parent(base.ROOT,tag["family"],tag["seed"],tag["course"])
            page=(source/("case%d_draft.private"%j)).read_bytes().decode("ascii")
            assert r.digest_text(page)==z["prior"]["paper"]
            letters=d["name"],TWIN[j]
        else:
            letters=d["a"],d["r"]
            page=d["own"]
            assert sig(d)==z["prior"]["source"]
        for v in ARMS:
            ans=z["replies"][v]
            for kind in ("line","owner","file"):
                who=dict(**tag,arm=v,panel=panel,case=j,kind=kind)
                row=[]
                for mode in ("own","altered"):
                    name=mode+"_"+kind
                    if name not in ans:
                        continue
                    record=ans[name]
                    text=responses[v+"_"+name]
                    assert r.digest_text(text)==record["answer"]
                    target,other=letters[::-1] if mode=="altered" and kind!="owner" else letters
                    m=mark(text,target,other,page,record["ended"],kind=="line")
                    assert m["full"]==record["success"]
                    assert m["words"]==record["words"] and m["missing"]==1-record["mentions"]
                    row.append(m)
                    t["views"].append(dict(**who,view=mode,eligible=z["eligible"],
                        gate=record["gate"],stop=record["finish"],receipt=record["answer"],**m))
                ok=int(z["eligible"] and len(row)==2)
                if ok:
                    values=group(*row)
                else:
                    zero=mark("","x","y","",0,False)
                    values=dict.fromkeys(group(zero,zero),0)
                t["pairs"].append(dict(**who,eligible=ok,**values))
                out[v,kind].append(dict(eligible=ok,**values))
        yield case,digest(p)
    for (v,k),cases in out.items():
        total={m:sum(z[m] for z in cases) for m in cases[0]}
        t["panels"].append(dict(**tag,arm=v,panel=panel,kind=k,n=len(cases),**total))


def one(t,tag,held):
    loc=folder(base.ROOT,tag["family"],tag["seed"],tag["course"])/"test"
    p=loc/"result.json"
    if not p.exists():
        return
    settings=base.fetch(loc/"settings.json")
    assert settings["programs"]==sources() and settings["transfer"]==sig(held)
    assert settings["fits"]==digest(loc.parent/"result.json")
    earlier=len(t["panels"])
    proof={}
    for panel,items in (("draft",r.deck()[0]),("transfer",held)):
        proof.update(measure(t,tag,loc,items,panel,settings))
    assert len(proof)==4+TESTS
    assert base.fetch(p)==dict(settings=sig(settings),cases=proof)
    data={(x["panel"],x["arm"],x["kind"]):x for x in t["panels"][earlier:]}
    def score(s,v="true",k="line"):
        return data[s,v,k]
    d,u=score("draft"),score("transfer")
    rcount=u["bad_after"]+d["bad_after"]
    decide=int(u["repaired"]>=6 and d["repaired"]>=2)
    t["decisions"].append(dict(**tag,draft=d["repaired"],transfer=u["repaired"],
       rival=rcount,shuffled_draft=score("draft","exchange")["repaired"],
       shuffled_transfer=score("transfer","exchange")["repaired"],
       ask=score("transfer",k="owner")["repaired"],read=score("transfer",k="file")["repaired"],
       trigger=decide,forecast=int(3<=u["repaired"]<6 and d["repaired"]<=1 and rcount and not decide),
       source=digest(p)))


def emit():
    t=defaultdict(list)
    _,held,seal=freeze()
    assert seal==LOCK
    for f in r.FAMILIES:
        for i in (1,2,3):
            for c in r.COURSES:
                one(t,dict(family=f,seed=i,course=c),held)
    print("FIRSTSTOP",len(t["decisions"]),len(t["views"]))
    for k,rows in t.items():
        for n in range(0,len(rows),1200):
            report.output("firststop_"+k+"_%02d.csv"%(1+n//1200),rows[n:n+1200])


if __name__=="__main__":
    emit()
