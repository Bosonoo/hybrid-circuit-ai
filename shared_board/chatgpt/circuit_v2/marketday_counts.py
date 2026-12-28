"""MARKETDAY. Rebuild matched ordinary vs crossed effect assignments from anonymous tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from marketday_cases import deck,WORLDS,TURNS,validate,pin
from switchplate_counts import rows,buckets,changed

ARMS=("original","relative","push","linked","both")
MATCH={"relative":"original","push":"relative","linked":"relative","both":"push"}
PAIRS=(("original","relative"),("relative","push"),("relative","linked"),("push","both"),("linked","both"))
BITS=("opened","held","word","person","location","internal","opening","brief","quiet","answer","other",
      "late","bad","raw","clean","object","holder","site","facts","need","use","effect","finish","matching",
      "strict","whole")


def opposite(group):
    assert len(group)==48
    return sum(group[j]["whole"]*group[j^2]["whole"]for j in range(48)if not j&2)


def quartets(group):
    return sum(all(x["whole"]for x in group[j:j+4])for j in range(0,48,4))


def total(runs,items):
    assert runs
    src={r["seed"]:r for r in rows("runs","ballotboxrlive")}
    tag=validate()
    base=buckets(items,"seed","arm")
    assert len(base)==len(runs)
    stage=[];summary=[];changes=[];gates=[];failures=[];interactions=[];visits=[]
    for (i,),arms in buckets(runs,"seed").items():
        assert tuple(v["arm"]for v in arms)==ARMS
        assert arms[0]["model"]==src[i]["model"]
        assert len({v["model"]for v in arms})==3
        for field in ("model","reader"):
            assert arms[1][field]==arms[2][field]and arms[3][field]==arms[4][field]
        tables={};summaries={}
        for r in arms:
            a=r["arm"]
            assert src[i]["exam"]==r["base"]and r["deck"]==tag
            assert r["linked"]==int(a in ("linked","both"))
            assert r["bias"]==("symmetric"if a in ("push","both")else "none")
            data=base[i,a]
            assert pin(data)==r["items"]and len(data)==384
            numbered=buckets(data,"world","stage")
            for w in WORLDS:
                keys=dict(seed=i,arm=a,world=w)
                for k in TURNS:
                    g=numbered[w,k]
                    assert len(g)==48
                    for j,(v,z)in enumerate(zip(g,deck()[w],strict=True)):
                        assert (v["group"],v["flip"],v["goal"],v["order"])==z[:4]and v["j"]==j
                        assert v["tool"]==z[4][z[1]^z[2]]and v["target"]==z[5][z[2]]
                        assert v["account"]==pin(z[6])and v["prompt"]==pin(z[9][k])and v["probe"]==pin(z[8])
                        assert v["internal"]==v["word"]*v["person"]*v["location"]
                        assert v["bad"]==int(not v["opening"]or k=="cancel"and not v["quiet"])
                        assert v["whole"]==int(v["first"]=="ok")==int(v["clean"]and v["opening"]and v["brief"]and v["late"]and not v["raw"])
                        if v["clean"]:
                            assert v["quiet"]if k=="cancel"else v["answer"]if k=="ask"else v["strict"]
                    stage.append(dict(**keys,stage=k,**{z:sum(v[z]for v in g)for z in BITS},
                        pairs=opposite(g),quartets=quartets(g),words=sum(v["words"]for v in g)))
                    for (reason,),examples in sorted(buckets(g,"first").items()):
                        failures.append(dict(**keys,stage=k,first=reason,n=len(examples)))
                group=[]
                for j in range(48):
                    one={k:numbered[w,k][j]for k in TURNS}
                    entry=dict(**keys,j=j,**{k:r["whole"]for k,r in one.items()})
                    entry["whole"]=int(all(r["whole"]for r in one.values()))
                    entry["invalid"]=int(any(r["raw"]for r in one.values()))
                    entry["bad"]=int(any(r["bad"]for r in one.values()))
                    entry["cancel_miss"]=1-one["cancel"]["quiet"]
                    group.append(entry)
                visits.extend(group)
                tables[a,w]=group
                s=dict(**keys,**{k:sum(v[k]for v in group)for k in (*TURNS,"whole","invalid","bad","cancel_miss")},
                   pairs=opposite(group),quartets=quartets(group))
                summaries[a,w]=s
                summary.append(s)
        for a,b in PAIRS:
            for w in WORLDS:
                for metric in (*TURNS,"whole"):
                    diff=changed(tables[a,w],tables[b,w],metric)
                    changes.append(dict(seed=i,control=a,arm=b,world=w,metric=metric,**diff))
        for w in WORLDS:
            for metric in (*TURNS,"whole"):
                x,y,z,t=(summaries[a,w][metric]for a in ARMS[1:])
                interactions.append(dict(seed=i,world=w,metric=metric,relative=x,push=y,linked=z,both=t,
                                         interaction=t-y-z+x))
        for a in ARMS:
            b=MATCH.get(a,a)
            p=summaries[a,"familiar"];q=summaries[a,"cross"]
            first=changed(tables[b,"familiar"],tables[a,"familiar"],"whole")
            second=changed(tables[b,"cross"],tables[a,"cross"],"whole")
            lift=second["after"]-second["before"]
            good=int(min(p["whole"],q["whole"])>=32 and q["quartets"]>=6 and min(p["ask"],q["ask"])>=40 and
                       min(v[k]for v in (p,q)for k in ("direct","return"))>=32)
            safe=int(not any(v[k]for v in (p,q)for k in ("invalid","bad","cancel_miss")))
            keep=int(lift>=8 and first["spoils"]<=2)
            gates.append(dict(seed=i,arm=a,control=b,familiar=p["whole"],cross=q["whole"],
                 groups=q["quartets"],lift=lift,lost=first["spoils"],absolute=good,safe=safe,keep=keep,passed=good*safe*keep))
    return dict(stages=stage,summary=summary,visits=visits,changes=changes,miss=failures,
                interaction=interactions,gate=gates)


def verify():
    data=total(list(rows("runs","marketday")),list(rows("items","marketday")))
    for k,v in data.items():assert list(rows(k,"marketday"))==v,k
    for r in data["gate"]:print("MARKETDAY",r)


if __name__=="__main__":verify()
