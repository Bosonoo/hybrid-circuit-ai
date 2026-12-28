"""BRASSKEY. Recount frozen intent preferences and continuous spelling reads without any private data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paperclip_cases import PANELS,tasks,syllabus,intended,pin
from loom_counts import rows,buckets

MODES=("native","full","half","linked","reverse")
RAW=("runs","decisions","contacts")


def quartet(q):
    seq=[x for x in q if x["panel"].startswith("cross")]
    assert len(seq)==1152
    for j in range(0,len(seq),4):
        a=seq[j:j+4]
        assert len(set(x["j"]for x in a))==1 and [x["panel"][-1]for x in a]==list("0123")
        yield dict(name=a[0]["panel"][:-1],j=a[0]["j"],won=int(all(v["high"]for v in a)),
                   raw=int(all(v["correct"]for v in a)),wrong=sum(x["role"]==1 and x["chosen"]!=1 for x in a))


def scores(old,new):
    assert len(old)==len(new)
    safe=lambda v:v["role"]!=1 or v["chosen"]==1
    return dict(n=len(old),today=sum(v["correct"]for v in new),earlier=sum(v["correct"]for v in old),
               high=sum(v["high"]for v in new),sure=sum(v["high"]for v in old),
               lifted=sum(x["correct"]>y["correct"]for y,x in zip(old,new,strict=True)),
               spoiled=sum(x["correct"]<y["correct"]for y,x in zip(old,new,strict=True)),
               negative=sum(not safe(v)for v in new),
               extra=sum(safe(y)and not safe(x)for y,x in zip(old,new,strict=True)),
               active=sum(v["gain"]>0 for v in new),mean=sum(v["gain"]for v in new)//len(new))


def total(runs,decisions,contacts):
    assert runs and len({r["seed"]for r in runs})==len(runs)
    refs=buckets((q for q in rows("items","ballotboxr")if q["arm"]in ("before","guide")),"seed","arm")
    frozen={u["seed"]:u for u in rows("runs","ballotboxr")if u["arm"]=="guide"}
    gates={u["seed"]:u for u in rows("runs","sparekeyr")if u["arm"]=="last_apart"}
    examples=buckets(decisions,"seed","arm")
    visits=buckets(contacts,"seed","arm","panel")
    assert len(examples)==len(runs)*len(MODES)and len(visits)==len(examples)*len(PANELS)
    outcome=[];scores_by=[];transfer=[];sets=[]
    for r in runs:
        i=r["seed"]
        assert r["deck"]==syllabus(i)and r["test"]==frozen[i]["test"]and r["receiver"]==frozen[i]["model"]
        assert r["gate"]==gates[i]["model"]
        assert r["items"]==pin([u for u in decisions if u["seed"]==i])and r["data"]==pin([u for u in contacts if u["seed"]==i])
        full=examples[i,"full"]
        other=examples[i,"linked"]
        assert len(full)==2976
        for a in MODES:
            tag=dict(seed=i,arm=a)
            data=examples[i,a]
            assert len(data)==2976
            for j,(base,now)in enumerate(zip(full,data,strict=True)):
                assert tuple(base[t]for t in ("panel","j","role","address","line"))==tuple(
                    now[t]for t in ("panel","j","role","address","line"))
                assert now["correct"]==int(now["role"]==now["chosen"])
                assert now["high"]==now["confident"]*now["correct"]and 0<=now["gain"]<=1000000
                if a in ("native","full"):
                    prior=refs[i,("before"if a=="native"else "guide")][j]
                    assert all(now[t]==prior[t]for t in ("panel","j","role","chosen","confidence_ppm","correct","high"))
                if a=="reverse":assert abs(now["gain"]+other[j]["gain"]-1000000)<=1
            w=list(quartet(full));z=list(quartet(data))
            gain=sum(x["won"]>y["won"]for x,y in zip(z,w,strict=True))
            loss=sum(x["won"]<y["won"]for x,y in zip(z,w,strict=True))
            assert sum(v["won"]for v in w)+gain-loss==sum(v["won"]for v in z)
            for (panel,),uu in buckets(z,"name").items():
                assert len(uu)==48
                sets.append(dict(**tag,test=panel,n=len(uu),**{q:sum(u[q]for u in uu)for q in ("won","raw","wrong")}))
            summaries={}
            base=buckets(full,"panel")
            for (k,),u in buckets(data,"panel").items():
                if k.startswith("cross"):continue
                ordinary=k in ("ask","act","quiet")
                for split in (("before","fresh")if ordinary else ("all",)):
                    lo,hi=(48,96)if split=="fresh"else(0,48)if split=="before"else(0,len(u))
                    vals=scores(base[k,][lo:hi],u[lo:hi])
                    scores_by.append(dict(**tag,test=k,deck=split,**vals))
                    summaries[k,split]=vals
            main=scores(full,data)
            evidence={}
            for p in PANELS:
                active=visits[i,a,p]
                same=visits[i,"full",p]
                seq=[(j,k,t)for j,t in enumerate(tasks(i,p))for k in range(len(t["turns"]))]
                for u,v,(j,k,t)in zip(active,same,seq,strict=True):
                    expect,_=intended(p,t,k)
                    assert (u["j"],u["k"],u["expect"],u["name"])==(j,k,expect,t["turns"][k][0])
                    assert u["command"]==int(u["speaker"]==expect)and u["site"]==v["site"]
                    assert u["short"]==int(expect>=2)and u["ready"]==int(expect>=2 and u["miss"]==0)
                    assert u["target"]==v["target"]and u["bank"]==v["bank"]
                repairs=sum(x["ready"]>y["ready"]for x,y in zip(active,same,strict=True))
                spoils=sum(x["ready"]<y["ready"]for x,y in zip(active,same,strict=True))
                picked=[x for x in active if x["expect"]==2]
                entry=dict(**tag,panel=p,n=len(active),eligible=sum(x["expect"]>=0 for x in active),
                   picks=len(picked),chose=sum(x["command"]for x in picked),more=repairs,less=spoils,
                   **{q:sum(x[q]for x in active)for q in ("short","ready","command","triple","object","read","hold")})
                transfer.append(entry);evidence[p]=entry
            improvement=sum(evidence[p]["more"]-evidence[p]["less"]for p in PANELS[:2])
            change=[summaries[n,"fresh"]["spoiled"]for n in ("ask","act")]
            x,y=[evidence[p]["chose"]for p in PANELS[:2]]
            measure=int(improvement>=8 and x>=14 and y>=44 and loss<=2 and max(change)<=2 and main["extra"]==0)
            outcome.append(dict(**tag,spelling=improvement,first=x,fresh=y,quartets=sum(v["won"]for v in z),
                    repaired=gain,lost=loss,ask_lost=change[0],act_lost=change[1],
                    negative=main["negative"],new=main["extra"],screen=measure,quiet=int(main["negative"]==0)))
    return dict(summary=scores_by,panels=sets,evidence=transfer,gate=outcome)


def verify():
    d=total(*(list(rows(k,"brasskey"))for k in RAW))
    for k,t in d.items():assert t==list(rows(k,"brasskey")),k
    for r in d["gate"]:
        if r["arm"]=="linked":print("BRASSKEY",r)


if __name__=="__main__":verify()
