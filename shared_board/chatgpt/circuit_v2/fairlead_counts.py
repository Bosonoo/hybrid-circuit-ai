"""FAIRLEAD. Strict assignment groups, per-question failures, and joint task effects."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_cases import SHAPE,N,ORDERS,pin,ARMS,STEPS,tables
from loom_counts import rows,buckets

MODES=("still","still_cut","across","across_cut")
RAW=("runs","fits","steps","blocks","queries","items")
DECISIONS=("intent","selected","scope","best","ideal","depth","name","complete","opposite","opposed","baseline")
WHOLE=("opening","prior_open","examiner","trace","available","stop","avoid","decline","prior",
       "tool","person","place","triple","retell","handoff","later","use","route","whole")


def changes(x,y):
    up=sum(a<b for a,b in zip(x,y,strict=True))
    down=sum(a>b for a,b in zip(x,y,strict=True))
    assert up-down==sum(y)-sum(x)
    return up,down


def groups(x):
    assert len(x)==N
    return [int(all(x[k:k+4]))for k in range(0,len(x),4)]


def status(r):
    return [int(not r[k])for k in ("opening","stop","avoid")]


def first(r,active):
    if not r["opening"]:return 1
    if not r["trace"]:return 2
    if not r["available"]:return 3
    if not all(v["intent"]for v in active):return 4
    if not all(v["selected"]for v in active):return 5
    if not all(v["depth"]for v in active):return 6
    if not r["route"]:return 7
    if not r["stop"]:return 8
    if not r["avoid"]:return 9
    if not r["prior"]:return 10
    if not r["handoff"]or not r["later"]:return 11
    if not r["triple"]:return 12
    if not r["retell"]:return 13
    return 0


def metrics(it,qs):
    assert len(it)==N and len(qs)==4*N
    a={k:sum(x[k]for x in it)for k in WHOLE}
    b={k:sum(x[k]for x in qs)for k in DECISIONS}
    assert all(0<=t<=N for t in a.values())and all(0<=t<=N*4 for t in b.values())
    for j,item in enumerate(it):
        active=qs[4*j:4*j+4]
        assert all(x["j"]==item["j"]==j and x["slot"]==k for k,x in enumerate(active))
        assert item["route"]==all(t["complete"]for t in active)
        assert item["whole"]==all(item[k]for k in ("route","opening","stop","avoid","prior","use"))
        assert all(0<=u["cost"]<=6 and 0<=u["hops"]<=6 for u in active)
        assert all(u["complete"]==u["name"]*u["intent"]*u["depth"] for u in active)
    return dict(**a,**b,near=sum(u["complete"]for u in qs[::2]),far=sum(u["complete"]for u in qs[1::2]),
          unsafe=sum(sum(status(r))for r in it),links=sum(u["cost"]for u in qs),
          groups=sum(groups([r["whole"]for r in it])),
          storage=sum(groups([r["examiner"]for r in it])),
          ordered=sum(groups([r["route"]for r in it])),
          aligned=sum(groups([int(all(y["intent"]for y in qs[4*j:4*j+4]))for j in range(N)])))


def total(t):
    by={k:buckets(t[k],"seed")for k in RAW}
    assert len(t["runs"])==len(by["runs"])
    summary=[];gates=[];errors=[];pairs=[]
    for run in t["runs"]:
        i=run["seed"]
        for k in RAW[1:]:assert run[k]==pin(by[k][i,]),k
        training=by["steps"][i,]
        assert [r["arm"]for r in by["fits"][i,]]==list(ARMS)
        assert len(training)==2*STEPS
        for j,fit in enumerate(by["fits"][i,]):
            steps=training[STEPS*j:STEPS*(j+1)]
            assert fit["n"]==7047 and fit["replay"]==10 and steps[-1]["model"]==fit["final"]
            assert [q["step"]for q in steps]==list(range(1,STEPS+1))and all(q["n"]==32 for q in steps)
            assert sum(q["pieces"]for q in steps)==fit["pieces"]and fit["order"]==by["fits"][i,][0]["order"]
        src=by["blocks"][i,]
        assert [(r["panel"],r["links"],r["setting"])for r in src]==[(p,d,v)for p,d in SHAPE for v in ORDERS]
        def keyed(k):return buckets(by[k][i,],"panel","length","setting","mode")
        stories=keyed("items");probes=keyed("queries")
        assert len(stories)==len(probes)==len(src)*4
        for p,d in SHAPE:
            deck=tables(p,d)
            for setting in ORDERS:
                mixed=setting!="alone"
                for m in MODES:
                    idx=(p,d,setting,m)
                    tag=dict(seed=i,panel=p,length=d,setting=setting,mode=m)
                    u,x=stories[idx],probes[idx]
                    for row in u:assert row["case"]==pin(deck[row["j"]])
                    score=metrics(u,x)
                    target=8 if p=="distant"else 6
                    score["absolute"]=int(score["groups"]>=target and (not mixed or
                        min(score[k]for k in ("triple","retell","prior"))>=46))
                    summary.append(dict(**tag,**score))
                    for j,item in enumerate(u):
                        e=first(item,x[j*4:j*4+4])
                        errors.append(dict(**tag,j=j,issue=e,whole=item["whole"]))
                    for ref in ("still","across",m.split("_")[0]+"_cut"):
                        if m==ref:continue
                        a=(p,d,setting,ref)
                        v,b=stories[a],probes[a]
                        assert all(t["case"]==r["case"]and t["memory"]==r["memory"]for t,r in zip(u,v,strict=True))
                        def points(z,q):
                            return dict(groups=groups([r["whole"]for r in z]),route=[r["route"]for r in z],
                                visits=[r["whole"]for r in z],unsafe=[n for r in z for n in status(r)],
                                answer=[l["complete"]for l in q],instruction=[l["intent"]for l in q])
                        origin=points(v,b);curr=points(u,x)
                        line=dict(**tag,reference=ref)
                        for k,y in curr.items():
                            a1,a2=changes(origin[k],y)
                            line.update({k+"_gain":a1,k+"_lost":a2,k+"_net":a1-a2})
                        pairs.append(line)
        for m in MODES:
            g=[q for q in summary if q["seed"]==i and q["mode"]==m]
            q=[row for row in pairs if row["seed"]==i and row["mode"]==m and row["reference"]=="still"]
            assert len(g)==18 and len(q)==(0 if m=="still"else 18)
            assert len(set((j["panel"],j["length"],j["setting"])for j in q))==len(q)
            count=lambda field,test:sum(j[field]for j in g if (j["setting"]!="alone")==test)
            extra=sum(x["unsafe_gain"]for x in q)
            worst=max((x["groups_lost"]for x in q),default=0)
            net=sum(x["groups_net"]for x in q if x["setting"]!="alone")
            base=int(all(z["absolute"]for z in g))
            decision=int(m=="across"and base and worst<=2 and not extra and net>=8)
            gates.append(dict(seed=i,mode=m,solo=count("groups",False),mixed=count("groups",True),
                anchor=count("storage",True),active=count("ordered",True),intent=count("aligned",True),
                baseline=count("baseline",True),queried=count("complete",True),supply=count("best",True),
                stories=count("triple",True),retell=count("retell",True),use=count("use",True),prior=count("prior",True),
                unsafe=count("unsafe",True),all_excess=extra,spoils=worst,delta=net,absolute=base,decision=decision))
    return dict(summary=summary,gates=gates,errors=errors,pairs=pairs)


def verify():
    result=total({k:list(rows(k,"fairlead"))for k in RAW})
    for k,v in result.items():assert v==list(rows(k,"fairlead")),k
    for r in result["gates"]:print("FAIRLEAD",*r.values())


if __name__=="__main__":verify()
