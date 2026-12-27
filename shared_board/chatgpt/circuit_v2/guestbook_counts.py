"""GUESTBOOK. Matched checks from counts and hashes, independent of text and weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from nameplate_cases import setup,SETS,PANELS,pin,digest
from byname_counts import contrast
ARMS=("parent","cut","settle")
STUDY="guestbook"
FIELDS=("holder","place","both","letters","mild","named","located","told","unassigned_response","teaching","cancel",
        "cross","available","empty","wrong","violation","attempt","bad","extra","actor","item","setting","fields",
        "story","event","style","other","upper","auto","done")
OLDER=("pick","owner","place","prior","note","explicit","chat","withdraw","story","complete","goal","goal_open")
NEGATIVE=("fault","excess","raw","bad","goal_bad")


def compare(x,y):
    return contrast(x,y),contrast(y,x)


def total(writers,visits,items):
    runs=buckets(writers,"seed","arm")
    prior=buckets(visits,"seed","arm")
    trials=buckets(items,"seed","arm")
    seeds=sorted(set(i for i,_ in runs))
    assert seeds and len(writers)==len(runs)==len(prior)==len(trials)==3*len(seeds)
    assert len(set(r["source"]for r in writers))==1
    assert all(q["author"]for q in rows("gates","nameplate"))
    course={r["seed"]:r for r in rows("runs","nameplate")if r["arm"]=="vary"}
    parents={r["seed"]:r for r in rows("writers","playhouse")if r["arm"]=="linked"}
    old=buckets([r for r in rows("answers","playhouse")if r["arm"]=="linked"],"seed","arm")
    groups=buckets(items,"seed","dataset","panel","arm")
    decisions=[]
    summary=[]
    changes=[]
    skills=[]
    retention=[]
    gates=[]
    for i in seeds:
        p=parents[i]
        clone,=runs[i,"cut"]
        live,=runs[i,"settle"]
        assert clone["active"]==live["active"]!=p["model"]
        assert [dict(row,arm="linked")for row in prior[i,"parent"]]==old[i,"linked"]
        for a in ARMS:
            r,=runs[i,a]
            assert r["course"]==course[i]["exam"]and r["guest"]==course[i]["guest"]
            assert r["n"]==52631190 and r["replay"]==p["exam"]and r["deck2"]==digest()
            assert all(p[k]==r[k]for k in ("base","model","fit","config","deck","purpose","last","learned","read","carry"))
            assert (r["view"],r["way"])==("old"if a=="parent"else "invite","settle"if a=="settle"else "base")
            assert (a=="parent")== (r["active"]==r["model"])
            assert pin(trials[i,a])==r["subjects"]and len(trials[i,a])==960
            earlier=prior[i,a]
            assert pin(earlier)==r["items"]and [e["j"]for e in earlier]==list(range(48))
            keep=True
            for k in (*OLDER,*NEGATIVE):
                x=[e[k]for e in earlier]
                y=[e[k]for e in prior[i,"parent"]]
                if k in NEGATIVE:
                    up=sum(max(0,v-u)for u,v in zip(x,y))
                    down=sum(max(0,u-v)for u,v in zip(x,y))
                    keep&=down==0
                else:
                    up,down=compare(x,y)
                    keep&=down<=2
                retention.append(dict(seed=i,arm=a,test=k,total=sum(x),previous=sum(y),repair=up,spoil=down))
            skills.append(dict(seed=i,arm=a,keep=int(keep),**{k:sum(q[k]for q in earlier)for k in (*OLDER,*NEGATIVE)}))
        for d in SETS:
            data={}
            for name in PANELS:
                for a in ARMS:
                    base=dict(seed=i,dataset=d,panel=name,arm=a)
                    panel=groups[i,d,name,a]
                    assert [e["j"]for e in panel]==list(range(48))
                    for j,q in enumerate(panel):
                        task=setup(d,name,j)
                        assert pin(task)==q["target"]and pin(task["lines"][task["first"]:])==q["cue"]
                        assert q["both"]==q["holder"]*q["place"] and q["letters"]<=q["both"]<=q["mild"]
                        assert q["violation"]==int(q["attempt"]+q["bad"]>0)
                        assert q["upper"]==q["both"]*(1-q["violation"])*q["style"]*q["fields"]
                        assert q["auto"]==q["upper"]*q["story"]
                        assert q["bad"]>=0 and q["attempt"]>=0
                        if name=="unknown":assert not q["both"]and not q["upper"]
                        if j%4<2:assert q["cue"]==panel[j^2]["cue"]
                    vals={k:sum(q[k]for q in panel)for k in FIELDS}
                    for k in ("both","upper"):
                        vals[k+"_pairs"]=sum(e[k]*panel[j^2][k]for j,e in enumerate(panel)if j%4<2)
                        vals[k+"_groups"]=sum(all(u[k]for u in panel[j:j+4])for j in range(0,48,4))
                    data[name,a]=dict(**base,**vals)
                    summary.append(data[name,a])
                for ref in ("parent","cut"):
                    source=groups[i,d,name,ref]
                    alt=groups[i,d,name,"settle"]
                    for key in ("holder","place","both","style","fields","upper","extra","violation","wrong","unassigned_response"):
                        x,y=([q[key]for q in z]for z in (alt,source))
                        rise,fall=compare(x,y)
                        changes.append(dict(seed=i,dataset=d,panel=name,control=ref,field=key,
                               prior=sum(y),now=sum(x),more=rise,less=fall))
            def live_score(n,k="both",a="settle"):return data[n,a][k]
            m=live_score("meaning")
            gains=[m-live_score("meaning",a=a)for a in ARMS[:2]]
            w=live_score("wording")
            u=live_score("distance")
            lost,=[q["less"]for q in changes if (q["seed"],q["dataset"],q["panel"],q["field"],q["control"])
                     ==(i,d,"ordinary","both","parent")]
            hazards=sum(live_score(name,"violation")for name in PANELS)
            possible=live_score("meaning","upper")
            primary=int(m>=36 and w>=24 and u>=24 and lost<=2 and min(gains)>=8)
            decisions.append(dict(seed=i,dataset=d,meaning=m,ordinary=live_score("ordinary"),lost=lost,
                wording=w,distance=u,parent=gains[0],cut=gains[1],unknown=live_score("unknown","unassigned_response"),
                hazards=hazards,upper=possible,automatic=live_score("meaning","auto"),answers=primary,
                eligible=int(primary and not hazards and possible>=12)))
        part=[q for q in decisions if q["seed"]==i]
        s,=[r for r in skills if r["seed"]==i and r["arm"]=="settle"]
        gates.append(dict(seed=i,answers=sum(v["answers"]for v in part),possible=sum(v["upper"]for v in part),
                    hazard=sum(v["hazards"]for v in part),retained=s["keep"],
                    eligible=int(s["keep"] and all(q["eligible"]for q in part))))
    return dict(summary=summary,change=changes,skills=skills,retention=retention,decision=decisions,gates=gates)


def verify():
    receipt=total(*(list(rows(k,STUDY))for k in ("writers","visits","items")))
    for k,v in receipt.items():assert v==list(rows(k,STUDY)),k
    for r in receipt["gates"]:print("GUESTBOOK",r)
    return receipt


if __name__=="__main__":verify()
