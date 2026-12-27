"""HEIRLOOM. Reconstruct assessments with public per-turn receipts, no trained model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recoat_counts as second
import jacket_counts as first
from loom_counts import rows,buckets
from recoat_counts import pin,WRITERS,STYLES,OLDER,NEGATIVE
from jacket_counts import contrast
INPUT=("fits","steps","runs","older","items")
ARMS=("fixed","anchor")
CONDITIONS=("joint","restored",*ARMS)
DECKS=("frontporch","recoat")


def original(k,arm,name="playhouse"):
    return buckets([q for q in rows(k,name)if q["arm"]==arm],"seed")


def baseline():
    return dict(frontporch=dict(joint=original("items","linked","frontporch"),
                   restored=original("items","w101","jacket")),
                recoat=dict(joint=original("items","w111","recoat"),restored=original("items","w101","recoat")))


def total(fits,steps,runs,older,items):
    courses=buckets(fits,"seed","arm")
    traces=buckets(steps,"seed","arm")
    evaluated=buckets(runs,"seed","arm")
    previous=buckets(older,"seed","arm")
    samples=buckets(items,"seed","arm")
    draws=buckets(items,"seed","arm","dataset")
    starts=sorted({v["seed"]for v in runs})
    assert len(runs)==len(evaluated)==2*len(starts)==len(courses)==len(traces)==len(previous)==len(samples)
    assert len({r["program"]for r in runs})==len({f["package"]for f in fits})==1
    source=original("fits","linked")
    material=original("steps","linked")
    teachers=original("writers","linked")
    used=original("older","w111","recoat")
    base=baseline()
    changes=[]
    skills=[]
    summary=[]
    costs=[]
    guards=[]
    cross=[]
    checks=[]
    for i in starts:
        parent,=source[i,]
        old,=teachers[i,]
        references=used[i,]
        assert pin(material[i,])==parent["series"]and len(references)==48
        retention={}
        for a in ARMS:
            f,=courses[i,a]
            run,=evaluated[i,a]
            sequence=traces[i,a]
            assert len(sequence)==640 and pin(sequence)==f["series"]and f["replay"]==10
            assert all(f[k]==parent[k]for k in ("total","alpha","anchor","fixed","course","tokens","start","material"))
            assert run["config"]==f["config"]and f["joint"]==old["fit"]and run["start"]==parent["anchor"]
            assert f["adjust"]==parent["adjust"]-f["relay"]*int(a=="fixed")
            for u,v in zip(sequence,material[i,],strict=True):
                assert all(u[k]==v[k]for k in ("j","ticks","live","pieces","marked","sample"))
                assert 0<u["stops"]<u["short"]<=u["pieces"]and 0<=u["right"]<=u["short"]
                if a=="fixed":assert u["move"]==0 and u["gap"]==u["old"]
            assert sequence[-1]["weights"]==f["model"]
            assert sequence[0]["move"]==0 and sequence[0]["terms"]==material[i,][0]["terms"]
            assert pin(previous[i,a])==run["prior"]and pin(samples[i,a])==run["items"]
            assert [q["j"]for q in previous[i,a]]==list(range(48))
            for j in range(0,640,80):
                bunch=sequence[j:j+80]
                costs.append(dict(seed=i,arm=a,step=j+80,
                     **{k:sum(v[k]for v in bunch)for k in ("stops","short","early","past","right","prompt","pieces")},
                     **{k:round(sum(v[k]for v in bunch)/80)for k in ("move","gap","old","loss")}))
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
            for a,ctrl in (("fixed","joint"),("anchor","joint"),("anchor","fixed"),
                           ("fixed","restored"),("anchor","restored")):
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
            harm,oldbad=retention[a]
            lead=sum(v["visits"]for v in group)-sum(v["visits"]for v in outcomes["fixed"])
            assert len(group)==2
            passed=harm<=2 and not oldbad and all(z["qualified"]for z in group)
            simulator=harm<=2 and not oldbad and all(z["gain"]>=8 and z["visits"]>0 and z["net_bad"]<=0 for z in group)
            checks.extend(group)
            cross.append(dict(seed=i,arm=a,harm=harm,oldbad=oldbad,repaired=sum(x["gain"]for x in group),
                        visits=sum(x["visits"]for x in group),lead=lead,eligible=int(simulator),passes=int(passed),
                        advantage=int(passed and a=="anchor"and lead>=4)))
    for a in ARMS:
        z=[x for x in cross if x["arm"]==a]
        guards.append(dict(arm=a,starts=len(z),**{k:int(len(z)==3 and all(x[k]for x in z))
              for k in ("passes","eligible","advantage")}))
    return dict(changes=changes,skills=skills,summary=summary,costs=costs,checks=checks,cross=cross,gates=guards)


def check():
    data=total(*(list(rows(k,"heirloom"))for k in INPUT))
    for k,v in data.items():assert v==list(rows(k,"heirloom")),k
    for z in data["cross"]:print("HEIRLOOM",z)
    return data


if __name__=="__main__":check()
