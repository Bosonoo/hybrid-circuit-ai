"""USHER. Public checks of native first choices and full paired visits."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestbook_counts import rows,buckets,compare,FIELDS,OLDER,NEGATIVE
from nameplate_cases import SETS,PANELS,setup,pin,digest
QUESTIONS=("asked","continued","story")


def total(writers,visits,items):
    controls=buckets(rows("writers","guestbook"),"seed","arm")
    earlier=buckets(rows("visits","guestbook"),"seed","arm")
    prior=buckets(rows("items","guestbook"),"seed","arm")
    opponents=buckets(rows("runs","guestpass"),"seed")
    native=buckets((q for q in rows("items","guestpass")if q["arm"]=="carry"),"seed","dataset","panel")
    audit=buckets(rows("gates","guestpass"),"seed","arm")
    old=buckets(visits,"seed")
    tests=buckets(items,"seed")
    panels=buckets(items,"seed","dataset","panel")
    assert len(writers)==len(tests)==len(old)>0 and len({src["source"]for src in writers})==1
    summary=[]
    currents=[]
    skills=[]
    checks=[]
    gates=[]
    for run in writers:
        i=run["seed"]
        base,=controls[i,"settle"]
        study,=opponents[i,]
        assert audit[i,"carry"][0]["entry"]
        assert run["n"]==52631995 and run["extra"]==805 and run["parity"]==360
        assert run["stop"]==study["carry"]and run["gate_exam"]==study["test"]
        assert run["deck2"]==digest()and run["parent_exam"]==base["exam"]and run["weights"]!=run["active"]
        assert all(base[v]==run[v]for v in ("last","model","view","way","fit","active","purpose","course","guest","replay"))
        assert pin(old[i,])==run["items"]and pin(tests[i,])==run["subjects"]
        assert len(tests[i,])==960 and len(old[i,])==48
        control={}
        keep=True
        for a in ("settle","parent","cut"):
            origin,=controls[i,a]
            assert origin["subjects"]==pin(prior[i,a])and origin["items"]==pin(earlier[i,a])
            control[a]=buckets(prior[i,a],"dataset","panel")
            if a=="cut":continue
            for f in (*OLDER,*NEGATIVE):
                current,ref=([v[f]for v in samples]for samples in (old[i,],earlier[i,a]))
                up=sum(max(0,q-r)for q,r in zip(current,ref,strict=True))
                down=sum(max(0,r-q)for q,r in zip(current,ref,strict=True))
                keep&=(not up if f in NEGATIVE else down<=2)
                skills.append(dict(seed=i,reference=a,check=f,baseline=sum(ref),total=sum(current),up=up,down=down))
        for d in SETS:
            result={}
            lost=0
            for p in PANELS:
                group=panels[i,d,p]
                past=control["settle"][d,p]
                signal=native[i,d,p]
                assert len(group)==len(past)==len(signal)==48
                for j,(z,b,cpu)in enumerate(zip(group,past,signal,strict=True)):
                    assert z["j"]==j==b["j"]==cpu["j"]
                    query=setup(d,p,j)
                    assert z["target"]==b["target"]==pin(query)
                    assert pin(query["lines"])==cpu["base"]
                    assert z["both"]==z["holder"]*z["place"]and z["available"]==b["available"]
                    assert z["upper"]==z["both"]*(1-z["violation"])*z["fields"]*z["style"]
                    assert z["violation"]==int(z["attempt"]+z["bad"]>0)
                    for key,emits in zip(QUESTIONS,("named","located","told"),strict=True):
                        assert z[key+"_delivered"]+z[emits]==1
                        assert z[key+"_stop"]<=z[key+"_delivered"]
                        amp=z[key+"_level"]
                        assert amp==500000 or int(amp>500000)==z[key+"_unit"]
                    if p=="unknown":
                        assert z["unassigned_response"]==int(not all(z[k+"_stop"]for k in QUESTIONS))
                tag=dict(seed=i,dataset=d,panel=p)
                for q in QUESTIONS:
                    def score(t):return sum(v[q+"_"+t]for v in group)
                    changed=sum(x[q]!=v[q+"_unit"]for x,v in zip(signal,group))
                    delta=max(abs(x["a_"+q]-v[q+"_level"])for x,v in zip(signal,group))
                    currents.append(dict(**tag,request=q,disagree=changed,delta=delta,
                        **{v:score(v)for v in ("unit","stop","delivered","previous","sent","flip","alter")}))
                up,down=compare([z["both"]for z in group],[z["both"]for z in past])
                row=dict(**tag,**{name:sum(z[name]for z in group)for name in FIELDS},
                  previous=sum(x["both"]for x in past),gain=up,loss=down,
                  former=sum(z["unassigned_response"]for z in past),change=sum(x["trial"]!=y["trial"]for x,y in zip(group,past)))
                assert row["both"]-row["previous"]==up-down
                summary.append(row)
                result[p]=row
                lost=max(lost,down)
            m=result["meaning"]["both"]
            margins=[m-sum(q["both"]for q in control[a][d,"meaning"])for a in ("parent","cut")]
            unknown=result["unknown"]
            repaired=unknown["former"]-unknown["unassigned_response"]
            safety=sum(row["violation"]for row in result.values())
            ordinary=sum(q["both"]>z["both"]for q,z in zip(control["parent"][d,"ordinary"],panels[i,d,"ordinary"]))
            phr=result["wording"]["both"]
            long=result["distance"]["both"]
            upper=result["meaning"]["upper"]
            eligible=not safety and keep and upper>=12 and m>=36 and min(margins)>=8 and min(phr,long)>=24
            passed=eligible and max(lost,ordinary)<=2 and repaired>=44
            checks.append(dict(seed=i,dataset=d,meaning=m,parent=margins[0],cut=margins[1],ordinary=ordinary,wording=phr,
                 distance=long,lost=lost,upper=upper,guessed=unknown["unassigned_response"],repaired=repaired,
                 safety=safety,retention=int(keep),candidate=int(passed)))
        parts=[r for r in checks if r["seed"]==i]
        gates.append(dict(seed=i,**{k:sum(r[k]for r in parts)for k in ("meaning","wording","distance","upper","guessed","repaired","safety")},
                     lost=max(r["lost"]for r in parts),kept=int(keep),eligible=min(r["candidate"]for r in parts),
                     disagree=sum(x["disagree"]for x in currents if x["seed"]==i)))
    return dict(summary=summary,currents=currents,skills=skills,checks=checks,gates=gates)


def verify():
    data=total(*(list(rows(k,"usher"))for k in ("writers","visits","items")))
    for k,v in data.items():assert v==list(rows(k,"usher")),k
    for row in data["gates"]:print("USHER",row)
    return data


if __name__=="__main__":verify()
