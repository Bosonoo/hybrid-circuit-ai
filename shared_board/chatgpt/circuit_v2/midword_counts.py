"""MIDWORD. Recount changes and losses from the direct public tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from heirloom_counts import (second,first,rows,buckets,pin,STYLES,OLDER,NEGATIVE,contrast,
                              DECKS,original,baseline)
INPUT=("runs","older","items")
ARMS=("full","thin","always")
CONDITIONS=("joint","restored",*ARMS)


def total(runs,older,items):
    evaluated=buckets(runs,"seed","arm")
    previous=buckets(older,"seed","arm")
    samples=buckets(items,"seed","arm")
    draws=buckets(items,"seed","arm","dataset")
    starts=sorted({v["seed"]for v in runs})
    assert len(runs)==len(evaluated)==3*len(starts)==len(previous)==len(samples)
    assert len({r["program"]for r in runs})==1
    used=original("older","w111","recoat")
    base=baseline()
    changes=[]
    skills=[]
    summary=[]
    cross=[]
    checks=[]
    for i in starts:
        references=used[i,]
        assert len(references)==48
        retention={}
        for a in ARMS:
            run,=evaluated[i,a]
            assert run["params"]==52631190+run["additional"]and run["additional"]==(77521 if a=="full"else 7336)
            assert run["onset_ok"]==run["onsets"]or a=="always"
            assert run["unmasked_ok"]==run["onsets"]or a=="always"
            assert run["old_ok"]==run["starts"]or a=="always"
            assert (run["energy1"],run["energy2"])==((1000000,1000000)if a=="full"else
                tuple(evaluated[i,"always"][0][k]for k in ("energy1","energy2")))
            assert pin(previous[i,a])==run["prior"]and pin(samples[i,a])==run["items"]
            assert [q["j"]for q in previous[i,a]]==list(range(48))
            harm=0
            older_bad=0
            for u,v in zip(previous[i,a],references,strict=True):
                assert u["ask"]==v["ask"]and u["wanted"]==v["wanted"]
                older_bad+=sum((u[z]&~v[z]).bit_count()for z in ("utterance","restricted"))
            for k in (*OLDER,*NEGATIVE):
                x=[q[k]for q in previous[i,a]]
                y=[q[k]for q in references]
                down=sum(max(0,t-s)for t,s in zip(y,x))
                up=sum(max(0,s-t)for t,s in zip(y,x))
                bad=k in NEGATIVE
                if not bad:harm=max(harm,down)
                skills.append(dict(seed=i,arm=a,test=k,count=sum(x),parent=sum(y),adverse=int(bad),
                                     losses=up if bad else down,gains=down if bad else up))
            retention[a]=(harm,older_bad)
        outcomes={a:[]for a in ARMS}
        for dataset,family in zip(DECKS,(first,second),strict=True):
            data={a:r[i,]for a,r in base[dataset].items()}
            marks={}
            for a in CONDITIONS:
                if a in ARMS:data[a]=draws[i,a,dataset]
                group=data[a]
                r=marks[a]=family.marks(group)
                assert all(z["message"]==b["message"]for z,b in zip(group,data["joint"],strict=True))
                summary.append(dict(seed=i,arm=a,dataset=dataset,**{k:sum(x)for k,x in r.items()},
                       usual=sum(r["pairs"][:24]),fresh=sum(r["pairs"][24:]),
                       shorter=sum(z["chars"]<b["chars"]for z,b in zip(group,data["joint"])if z["name"]in ("holder","place")),
                       wrong_stop=sum(z["ended"]==0 for z in group)))
            for a,ctrl in [(ar,z)for ar in ARMS for z in ("joint","restored")]+[("thin","full"),("thin","always")]:
                diff={}
                for k,x in marks[a].items():
                    if k in ("excess","blocked"):continue
                    q=contrast(i,a,ctrl,x,marks[ctrl][k],k)
                    changes.append(dict(dataset=dataset,**q))
                    diff[k]=q
                if ctrl!="joint":continue
                q=marks[a]
                gain=diff["new"]["gain"]
                restored=diff["visit"]["gain"]
                minimum=min(sum(q["pairs"][:24]),sum(q["pairs"][24:]))
                known=diff["known"]["down"]
                spoiled=diff["story"]["down"]
                added=sum(max(0,u[k]-v[k])for u,v in zip(data[a],data["joint"])for k in ("excess","blocked"))
                delta=sum(sum(q[k])-sum(marks["joint"][k])for k in ("excess","blocked"))
                good=gain>=12 and restored>=4 and known<=2 and spoiled<=2 and sum(q["new"])>=80 and minimum>=6
                outcomes[a].append(dict(seed=i,dataset=dataset,arm=a,gain=gain,visits=restored,minimum=minimum,
                        spoiled=spoiled,known=known,added=added,net_bad=delta,qualified=int(good and not added)))
        for a in ARMS:
            group=outcomes[a]
            checks.extend(group)
            harm,oldbad=retention[a]
            assert len(group)==2
            qualified=harm<=2 and not oldbad and all(z["qualified"]for z in group)
            lost=max(t["visits"]-s["visits"]for s,t in zip(group,outcomes["full"],strict=True))
            cross.append(dict(seed=i,arm=a,harm=harm,oldbad=oldbad,repaired=sum(x["gain"]for x in group),
                    visits=sum(x["visits"]for x in group),worst=lost,saved=retention["always"][1]-oldbad,
                    passing=int(qualified)))
    gates=[]
    for a in ARMS:
        group=[r for r in cross if r["arm"]==a]
        passes=len(group)==3 and all(v["passing"]for v in group)
        compact=passes and a=="thin"and max(v["worst"]for v in group)<=4 and min(v["saved"]for v in group)>=0
        gates.append(dict(arm=a,starts=len(group),passes=int(passes),
                     compress=int(compact and sum(v["saved"]for v in group)>0)))
    return dict(changes=changes,skills=skills,summary=summary,checks=checks,cross=cross,gates=gates)


def check():
    data=total(*(list(rows(k,"midword"))for k in INPUT))
    for k,v in data.items():assert v==list(rows(k,"midword")),k
    for z in data["cross"]:print("MIDWORD",z)
    return data


if __name__=="__main__":check()
