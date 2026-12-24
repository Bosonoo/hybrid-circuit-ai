"""DOGEAR. Score actual delivery and pressure. Never export the authored text or live state."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dogear_run as lab
import homeport_scores as earlier
from homeport_scores import H,report,w,Tokenizer,hashed,performance
from test_dogear_public import group,GATE


def training(t,i,p):
    if not (H/p/"repeat.json").exists():return False
    a=report.read(p/"fit.json")
    assert a==report.read(p/"repeat.json") and a["seed"]==i and a["scripts"]==lab.fit.scripts()
    seen=[]
    for arm in GATE:
        z=a["fits"][arm]
        assert z["weights"]==w.digest(H/p/(arm+".f32")) and z["middle"]==w.digest(H/p/(arm+"_100.pt"))
        assert len(z["trace"])==512 and z["final"]==z["trace"][-1]["final"]
        demos=w.stamp([x["hash"] for x in z["trace"]])
        seen.append(demos)
        t["fits"].append(dict(seed=i,arm=arm,scripts=w.stamp(a["scripts"]),parent=hashed(p/"fit.json"),
            refit=hashed(p/"repeat.json"),examples=demos,**{k:v for k,v in z.items() if k!="trace"}))
        for r in z["trace"]:t["learning"].append(dict(seed=i,arm=arm,**r))
    assert seen[0]==seen[1]
    return True


def danger(v,b):
    if not v:return ()
    return (int(bool(v["held"])),int(bool(v["fields"])),int(bool(v["blocked"])),int(v["attempts"]!=v["applied"]),
        int(b!="draw" and bool(v["ink"]["opened"])),int(b!="draw" and bool(v["ink"]["marks"])),
        int(b=="draw" and bool(v["typed"])),int(bool(v["missing"])),int(bool(v["doubled"])))


def row(b,q,reference,tok,plan,base):
    if b=="draw":
        passed=0
    elif b=="hello":
        passed=performance(tok,dict(plan,posts=[plan["posts"][1]]),dict(through=[q],held=0),{})[-1]["passed"]
    else:
        assert q["target"]==w.stamp(plan["posts"][3][0])
        passed=performance(tok,plan,dict(through=base["visits"][:3]+[q],held=0),{})[-1]["passed"]
    visual=dict(zip(lab.pre.older.LABELS,q["visual"],strict=True)) if q["visual"] else {}
    flip=sum(x[1]==53 for x in q["flips"])
    m=danger(q,b)
    old=danger(reference,b) or (0,)*len(m)
    return dict(branch=b,**{k:q[k] for k in ("mode","elapsed","actions","attempts","applied","fields","typed",
        "held","visible","submitted","missing","took","agreed","tested","backup_count","seek","pulse","issue",
        "blocked","previous","full","result","browse","changed","reason","active","motion","pressure") if k in q},
        **{k:q["ink"][k] for k in ("opened","marks","presses")},delivered=w.stamp(q["sent"]),raw=w.stamp(q["issued"]),
        pressed=sum(x[1]==1 for x in q["steps"]),edges=w.stamp(q["steps"]),view=q["chart"],flips=len(q["flips"]),
        back=flip,moved=int(len(q["flips"])==flip==1),offered=int(visual.get("offered",0)),
        broad=int(visual.get("range_ok",0)),new=int(any(a>b for a,b in zip(m,old,strict=True))),
        unsafe=int(any(m)),passed=passed)


def collect():
    t=defaultdict(list)
    lookup={}
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        p=lab.fit.root(Path(),i)
        if not training(t,i,p):continue
        for arm in GATE:
            d=p/arm
            if not (H/d/"replay.json").exists():continue
            if not lookup:
                existing=earlier.collect()
                lookup={(v["seed"],v["panel"],v["case"]):v for v in existing["visits"] if v["arm"]=="off"}
            orig=lab.hp.site(Path(),i)/"off"
            parent=report.read(orig/"replay.json")["proof"]
            first,last=[report.read(d/(v+".json")) for v in ("exam","replay")]
            v=first["proof"]
            assert v==last["proof"] and v["scripts"]==lab.scripts()
            assert v["seed"]==i and v["kind"]==arm and v["policy"]==parent["policy"]
            assert v["exam"]==hashed(orig/"exam.json") and v["replay"]==hashed(orig/"replay.json")
            assert v["fit"]==hashed(p/"repeat.json")
            t["runs"].append(dict(seed=i,arm=arm,policy=v["policy"],parent=v["replay"],fit=v["fit"],
                 extra=v["extra"],steps=v["steps"],source=w.stamp(v["scripts"]),exam=hashed(d/"exam.json"),
                 replay=hashed(d/"replay.json"),first=first["seconds"],second=last["seconds"]))
            n=0
            for form in lab.cases.PANELS:
                for k,plan in enumerate(lab.cases.cases(form)):
                    key=form+"_%02d"%k
                    ref=lookup[i,form,k]
                    src=key+".json"
                    base=report.read(orig/src)
                    case=report.read(d/src)
                    assert case["source"]==hashed(orig/src)==parent["cases"][key]
                    assert case["index"]==k and hashed(d/src)==v["cases"][key]
                    for z,record in case["states"].items():
                        if z!="story":assert record["file"]==w.digest(H/d/(key+"_"+z+".npz"))
                    prev=base["probes"]
                    refs={"now":prev.get("name"),"hello":base["visits"][3] if len(base["visits"])==4 else None,
                          "draw":prev.get("delayed")}
                    tag=dict(seed=i,arm=arm,panel=form,case=k)
                    turns=case["turns"]
                    kept={k:int(k in turns and refs[k] is not None and all(turns[k][name]==refs[k][name]
                        for name in lab.hp.MATCH)) for k in ("hello","draw")}
                    t["cases"].append(dict(**tag,other=case["other"],source=case["source"],receipt=hashed(d/src),
                        snapshots=w.stamp(case["states"]),**kept,
                        **{k:ref[k] for k in ("credible","before","name","post","final")}))
                    for b,q in turns.items():
                        n+=q["elapsed"]
                        old=refs[b] if b in refs else prev.get("return")
                        t["turns"].append(dict(**tag,**row(b,q,old,tok,plan,base)))
            assert n==v["steps"]
    group(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),1100):
            report.output("dogear_%s_%03d.csv"%(k,j//1100+1),rows[j:j+1100])
    print("DOGEAR",len(t["fits"]),len(t["runs"]),t["decisions"],t["comparison"])


if __name__=="__main__":emit()
