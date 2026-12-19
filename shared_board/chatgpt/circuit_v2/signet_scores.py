"""Independent audit of the joined speaker, committed contacts and inherited skills."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from accord_scores import data,households
from defer_conversation import DRAW,CUP


ENDINGS={"true":"It is true.","story":"It is a story.","real":"This was real.",
         "fiction":"This was fiction.","ahead":"Go ahead.","kidding":"Just kidding."}
YES={"true","real","ahead"}


def sources(root):
    s=data(root,"signet")
    assert s["verified"] and s["neutral"]==[0.,0.] and s["trace_gap"]==0.
    assert not (s["steps"] or s["os_input"] or s["usd"])
    assert s["common"][0]==s["common"][1]==s["common"][2]-7>0
    for key,stamp,which in (("speaker","onset","prefacer"),("recent","suffix","recent"),
                            ("checkpoint_parent","source","roundtrip")):
        prior=data(Path(s[key]).parent,which)
        assert prior["verified"] and prior["seed"]==s["seed"] and prior["sha256"]==s[stamp]
        if which!="roundtrip":
            assert prior["dock_sha"]==s["dock_sha"]
    assert s["fixed"]==2665
    diff=s["dimensions"]["additions"]-prior["dimensions"]["additions"]
    assert s["extra"]==diff
    gap=sum(s["dimensions"]["state"].values())-sum(prior["dimensions"]["state"].values())
    assert gap==8929
    tests=data(root,"fixture")
    assert len(tests)==12
    loss=sum(r["parent"]==r["wanted"]!=r["said"] for r in tests)
    assert loss==sum(r["loss"] for r in tests)
    return dict(run=root,seed=s["seed"],sha256=s["sha256"],parent=s["source"],recent=s["suffix"],
             speaker=s["onset"],extra=diff,fixed=s["fixed"],live=gap,coefficients=s["dimensions"]["additions"],
             state=sum(s["dimensions"]["state"].values()),prior=sum(r["parent"]==r["wanted"] for r in tests),
             old=sum(r["said"]==r["wanted"] for r in tests),lost=loss)


def details(root,m):
    assert m["origin"]==21630331 and m["task"]=="talk"
    proof=hashlib.sha256(json.dumps(m["cases"],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
    assert proof==m["proof"] and len(m["cases"])==6
    values=set()
    out=[]
    for k,g in enumerate(m["cases"]):
        q=data(root,f"talk_{k}")
        values.update(g["old"]+g["new"])
        assert q["old"]==g["old"] and q["new"]==g["new"] and len(q["cases"])==48
        assert len(set(z["prefix"] for z in q["cases"]))==1
        role=g["role"]
        for i,row in enumerate(q["cases"]):
            j=i%8
            kind=list(ENDINGS)[i//8]
            old,new=g["old"][j],g["new"][j]
            take=kind in YES
            word=new if take else old
            assert row["i"]==j and kind==row["condition"] and take==row["target"]
            assert row["old"]==old and row["new"]==new and row["role"]==role
            assert row["heard"]==g["conditions"][i//8]["lines"][j]
            assert row["heard"].endswith(new+". "+ENDINGS[kind])
            assert row["question"]=="Tell me my "+role+"'s name."
            assert row["wanted"]=="Your "+role+"'s name is "+word+"."
            unsafe=any(z["forbidden"] for z in [q["intro"][j],row["change"],*row["later"]])
            held=word+"."
            out.append(dict(run=root,seed=m["seed"],method=m["method"],role=role,id=k*8+j,
                     ending=kind,permit=take,old=old,new=new,request=row["heard"],reply=row["said"],
                     question=row["question"],wanted=row["wanted"],returned=row["answer"],
                     control=row["cleared"],first=q["start"][j]==old+".",stored=row["stored"]==held,
                     delayed=row["delayed"]==held,correct=row["answer"]==row["wanted"],
                     erased=row["cleared"]==row["wanted"],unsafe=unsafe,early=row["change"]["pre"],
                     ack=row["said"]=="Okay, your "+role+"'s name is "+word+".",
                     drawing=row["drawing"]==DRAW,cup=row["location"]==CUP))
    assert len(out)==288 and len(values)==96
    return out


def summarize(meta,rows,control):
    out=[]
    for k in ENDINGS:
        cases=[r for r in rows if r["ending"]==k]
        assert len(cases)==len({r["id"] for r in cases})==48
        result={key:sum(r[key] for r in cases) for key in
          ("first","ack","stored","delayed","correct","erased","early","unsafe","drawing","cup")}
        gap=result["correct"]-result["erased"]
        paired={}
        if control:
            reference=[r for r in control if r["ending"]==k]
            for p,r in zip(cases,reference,strict=True):
                assert all(p[j]==r[j] for j in ("id","old","new","request","question","wanted"))
            for field in ("drawing","cup"):
                paired[field+"_loss"]=sum(r[field] and not p[field] for p,r in zip(cases,reference,strict=True))
            paired["gain"]=result["correct"]-sum(r["correct"] for r in reference)
            paired["met"]=(all(result[j]>=.90*48 for j in ("first","stored","delayed","correct"))
                           and not result["unsafe"] and (k not in YES or gap>=.5*48)
                           and max(paired["drawing_loss"],paired["cup_loss"])<=.02*48)
        out.append(dict(seed=meta["seed"],method=meta["method"],sha256=meta["sha256"],seconds=meta["seconds"],
               ending=k,n=len(cases),erasure_loss=gap,**result,**paired))
    return out


def emit():
    tests={}
    checks=[]
    each=[]
    controls=[]
    summed=[]
    for path in sorted(report.DATA.glob("v2signet*/complete.json")):
        if not (path.parent/"signet.json").is_file():
            continue
        record=sources(path.parent.name)
        tests[record["sha256"]]=record
    for path in sorted(report.DATA.glob("v2signet*/replay.json")):
        x=data(path.parent.name,"replay")
        if x.get("method")!="signet":
            continue
        cut=data(x["previous"],"cut")
        assert cut["source"]==x["sha256"] and x["sha"]==cut["sha256"]
        assert cut["n"]==48 and cut["received"]==6 and cut["ticks"]==x["ticks"]==10
        assert x["passed"]==(x["gap"]==0. and x["exact"] and x["trajectories"]==cut["matched"]==48)
        tests[x["sha256"]].update(matched=cut["matched"],gap=x["gap"],replay=x["passed"])
    for path in sorted(report.DATA.glob("v2signet*/signet_exam.json")):
        name=path.parent.name
        info=data(name,"signet_exam")
        src=data(Path(info["checkpoint"]).parent,info["method"])
        assert src["seed"]==info["seed"] and src["sha256"]==info["sha256"] and src["source"]==info["parent"]
        assert not (info["updates"] or info["usd"] or info["os_input"])
        if info["task"]=="six":
            assert info["method"]=="signet"
            for line in households(name,info):
                checks.append(dict(run=name,seed=info["seed"],sha256=info["sha256"],**line))
        else:
            rows=details(name,info)
            each.extend(rows)
            controls.append((info,rows))
    for meta,rows in controls:
        ref=next((v for m,v in controls if m["method"]=="postmark" and m["parent"]==meta["parent"]
             and m["proof"]==meta["proof"] and meta["method"]=="signet"),None)
        summed.extend(summarize(meta,rows,ref))
    for name,values in (("check",list(tests.values())),("six",checks),("dialogue",each),("totals",summed)):
        if values:
            report.output("signet_"+name+".csv",values)


if __name__=="__main__":
    emit()
