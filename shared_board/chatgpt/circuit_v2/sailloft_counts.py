"""SAILLOFT. Count assembled paths, paired repairs, new failures and switch retention."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from farshore_cases import manifest,pin,block
from cargo_cases import seal,SCENES,deck,plan
from cargo_counts import PRIMARY
from farshore_counts import change

MODES=("current","four","keep","joint","only")
TRIALS=[(p,d)for p in ("distant","remote","tide")for d in (4,6)]


def total(runs,paths,switches):
    source={r["seed"]:r for r in rows("runs","cargo")}
    trained={r["seed"]:r for r in rows("fits","archwayr")if r["arm"]=="rc"}
    prior={(r["seed"],r["panel"],r["j"]):r for r in rows("items","cargo")if r["mode"]=="register"}
    routes=buckets(paths,"seed","mode","part","depth")
    use=buckets(switches,"seed","mode","panel")
    first=manifest();second=seal()
    gates=[];worlds=[];stories=[]
    assert runs and len(runs)==len({u["seed"]for u in runs})
    assert len(paths)==len(runs)*len(MODES)*576 and len(switches)==len(runs)*len(MODES)*48*len(SCENES)
    for x in runs:
        i=x["seed"]
        assert x["deck"]==first and x["earlier"]==second
        assert x["keep"]==trained[i]["floor"]and x["echo"]==trained[i]["model"]
        assert x["source"]==source[i]["source"]and x["receiver"]==source[i]["model"]and x["parent"]==source[i]["exam"]
        assert pin([r for r in paths if r["seed"]==i])==x["paths"]
        assert pin([r for r in switches if r["seed"]==i])==x["switches"]
        for m in MODES:
            tag=dict(seed=i,mode=m)
            earlier=[];panels=[];answer=[]
            for part,d in TRIALS:
                rec=routes[i,m,part,d]
                base=routes[i,"only",part,d]
                assert [r["j"]for r in rec]==list(range(96))
                assert len({r["snapshot"]for r in rec})==1
                for r in rec:
                    assert 0<=r["mask"]<2**d and r["mask"].bit_count()==r["links"]
                    assert r["first"]==r["mask"]%2 and r["final"]==r["mask"]>>(d-1)
                    assert r["all"]==int(r["count"]==d and r["links"]==d)
                gain,loss=change([r["all"]for r in rec],[r["all"]for r in base])
                groups=sum(all(r["all"]for r in rec[k:k+4])for k in range(0,96,4))
                counts={k:sum(r[k]for r in rec)for k in ("first","final","all")}
                note=dict(**tag,part=part,depth=d,n=96,**counts,groups=groups,repaired=gain,spoiled=loss,
                     over=sum(r["count"]>d for r in rec),short=sum(r["count"]<d for r in rec),
                     live=sum(r["unknown"]>0 for r in rec),bits=sum(r["links"]for r in rec))
                worlds.append(note);panels.append(note)
            for p in SCENES:
                v=use[i,m,p]
                ref=use[i,"current",p]
                assert [r["j"]for r in v]==list(range(48,96))
                for r in v:
                    t=deck()[r["j"]]
                    assert pin(plan(t,p)[0][1:])==r["prompt"]
                    assert r["whole"]==r["internal"]*r["later"]*(1-r["bad"])
                    assert r["internal"]==r["tool"]*r["actor"]*r["site"]
                    assert r["both"]==r["internal"]*r["swap"]
                    if m=="current":
                        old=prior[i,p,r["j"]]
                        assert all(r[k]==old[k]for k in r if k!="mode")
                vals={}
                for k in ("internal","later","bad","whole","both","swap","address","tool","actor","site"):
                    vals[k]=sum(r[k]for r in v)
                    vals[k+"_up"],vals[k+"_loss"]=change([r[k]for r in v],[r[k]for r in ref])
                vals["groups"]=sum(all(r["whole"]for r in v[j:j+4])for j in range(0,48,4))
                note=dict(**tag,panel=p,n=48,**vals)
                stories.append(note);earlier.append(note)
                if p in PRIMARY:answer.append(note)
            score={k:sum(v[k]for v in panels)for k in ("first","final","groups","all","live","repaired","spoiled")}
            tide=min(q["groups"]for q in panels if q["part"]=="tide")
            path=score["groups"]>=125 and score["final"]>=550 and score["live"]<=12 and tide>=20 and score["spoiled"]<=4
            worst=max(max(v["internal_loss"],v["later_loss"])for v in earlier)
            bad=sum(v["bad_up"]-v["bad_loss"]for v in earlier)
            stable=worst<=2 and bad<=0
            assert len(answer)==4
            stats={k:sum(r[k]for r in answer)for k in ("internal","later","whole","both")}
            gates.append(dict(**tag,**score,tide=tide,**stats,worst=worst,bad=bad,path=int(path),
                 switch=int(stable),passed=int(stable and path)))
    return dict(routes=worlds,panels=stories,gates=gates)


def verify():
    r=total(*(list(rows(k,"sailloft"))for k in ("runs","paths","switches")))
    for k,data in r.items():assert data==list(rows(k,"sailloft")),k
    for v in r["gates"]:print("SAILLOFT",*v.values())


if __name__=="__main__":verify()
