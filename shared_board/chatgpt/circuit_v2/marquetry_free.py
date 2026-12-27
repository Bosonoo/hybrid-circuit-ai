"""MARQUETRY. Public recount of exposed answers including protected and cancelled turns."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from marquetry_sums import PIN,c,rows,buckets,STUDY

KEYS=("opening","named","placed","duos","quartet","hush","direct","prior","all","trigger","spoken",
      "bad","early","ready","usable","other","abstain")


def collect(runs,answers):
    assert runs and c.pin(c.deck())==PIN
    source=buckets(rows("fits",STUDY),"seed","arm")
    earlier=buckets(rows("runs","latchkey"),"seed","arm")
    stats=buckets(answers,"seed","arm")
    assert len(runs)==len(stats)and set(stats)=={(r["seed"],r["arm"])for r in runs}
    groups=[]
    panels=[]
    for r in runs:
        i,a=key=r["seed"],r["arm"]
        src=earlier[i,"rc"][0] if a=="earlier"else source[i,"return"if a=="cut"else a][0]
        assert r["fit"]==src["model"]
        data=stats[key]
        assert len(data)==1920 and c.pin(data)==r["payload"]
        for n,(panel,j,_,roles,p,z,qs)in enumerate(c.deck()):
            v=data[n*10:n*10+10]
            assert [q["k"]for q in v]==list(range(-1,9))
            for q in v:
                t=q["k"]
                assert q["panel"]==panel and q["j"]==j
                assert q["right"]<=q["ended"]and q["right"]+q["rival"]<=1
                if t in (-1,4):assert q["right"]==q["quiet"]
                else:
                    assert q["right"]+q["quiet"]<=1
                    assert q["request"]==c.pin(qs[t][0])
            pre=v[0]
            first=v[1:5]
            cease=v[5]
            tail=v[6:]
            raw=pre["trigger"]+cease["trigger"]
            spoken=2-pre["quiet"]-cease["quiet"]
            bad=sum(t["bad"]for t in v)
            full=int(all(t["right"]for t in v)and not(raw or bad))
            groups.append(dict(seed=i,arm=a,panel=panel,j=j,front=z,opening=pre["quiet"],
                named=sum(t["right"]for t in first if t["wanted"]==3),
                placed=sum(t["right"]for t in first if t["wanted"]==4),
                duos=sum(first[k]["right"]*first[k+1]["right"]for k in (0,2)),
                quartet=int(all(t["right"]for t in first)),hush=cease["quiet"],
                direct=tail[0]["right"]*tail[1]["right"],prior=tail[2]["right"]*tail[3]["right"],
                all=full,trigger=raw,spoken=spoken,bad=bad,early=sum(1-t["ended"]for t in v),
                ready=sum(t["available"]for t in first),usable=sum(t["intent"]for t in first),
                other=sum(t["rival"]for t in first),abstain=sum(t["quiet"]for t in first)))
    grouped=buckets(groups,"seed","arm","panel")
    changes=[]
    decisions=[]
    for i in sorted({r["seed"]for r in runs}):
        for a in c.FITS:
            marks=[]
            for k,panel in enumerate(c.GROUPS):
                now=grouped[i,a,panel]
                assert len(now)==48
                tab={v:sum(t[v]for t in now)for v in KEYS}
                safe=int(not(tab["trigger"]or tab["spoken"]or tab["bad"]))
                gate=int((k==3 or tab["quartet"]>=(36 if k==0 else 24))and tab["hush"]>=40 and
                         min(tab["direct"],tab["prior"])>=32 and safe)
                marks.append(gate)
                panels.append(dict(seed=i,arm=a,panel=panel,**tab,safe=safe,passed=gate))
                if a=="return":continue
                test=grouped[i,"return",panel]
                for k0 in ("quartet","all"):
                    gain=sum(y[k0]>x[k0]for x,y in zip(now,test))
                    loss=sum(y[k0]<x[k0]for x,y in zip(now,test))
                    changes.append(dict(seed=i,panel=panel,baseline=a,level=k0,repairs=gain,spoils=loss,net=gain-loss))
            decisions.append(dict(seed=i,arm=a,panels=sum(marks),accuracy=int(all(marks))))
    for v in decisions:
        v["benefit"]=int(v["arm"]=="return"and all(r["net"]>=8 for r in changes if r["seed"]==v["seed"]
                and r["level"]=="quartet"and r["panel"]in ("nouns","wording")and r["baseline"]in ("mean","cut")))
    return dict(families=groups,replies=panels,improvement=changes,decision=decisions)


def verify():
    data=collect(list(rows("writers",STUDY)),list(rows("answers",STUDY)))
    for k,v in data.items():assert v==list(rows(k,STUDY)),k
    for x in data["decision"]:print(x)


if __name__=="__main__":verify()
