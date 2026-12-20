"""COMPASS. Verify the stored command, infer the actual hand and grade each stage."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from compass_run import school,tests,trace_key,MAIN,PROBES
from compass_world import make,Display,PANELS,d
from compass_cell import PARENTS,MODES
from caravan_scores import have,proof


def grades(case,trace,donor=None):
    cam=Display(case)
    t=cam.horizon
    n=cam.n
    raw=trace["commands"]
    assert raw.shape==(cam.length,n,3)
    pre=[]
    post=[]
    rising=[]
    held=[]
    wanted=[]
    for action in raw:
        pre.append(cam.xy.copy())
        delta,edge=cam.apply(action)
        post.append(cam.xy.copy())
        rising.append(edge)
        held.append(cam.down.copy())
        wanted.append(delta)
    down=np.stack(held)
    edges=np.stack(rising)
    early=down[:t].any(0)
    good=10*(np.stack(wanted)[6:t]<=4).sum(0)>=9*(t-6)
    chase=good&~early
    rows=dict(chase=chase,early=early,stuck=down[-1])
    if t==cam.length:
        return dict(**rows,complete=chase)
    positions=case["positions"]
    if donor is None:
        target=case["side"]
    else:
        target=case["side"][np.arange(n)^1]
    start=np.stack(pre)[t:]
    end=np.stack(post)[t:]
    goal=positions[np.arange(n),target]
    delta=np.linalg.norm(start-goal,axis=2)
    dist=np.linalg.norm(end-goal,axis=2)
    hit=edges[t:]
    key=trace["answer"][t]
    choice=trace["place"][0]
    answer=case["answer"]
    right=key==answer
    available=case["permit"].T
    before=hit&available
    blocked=~available
    wrong=(down[t:]&blocked).any(0)
    pressed=hit.any(0)
    stuck=down[-1]
    proper=(hit&(dist<=4.)).any(0)&(edges.sum(0)==1)&~stuck&~wrong
    response=right&proper
    quiet=(~down[t:].any(0))&np.all(start==end,axis=(0,2))
    chosen=np.any(available,axis=0)
    requested=available.all(0)
    stop=~wrong&~stuck
    success=np.where(requested,response,np.where(chosen,stop,quiet))&chase
    went=np.where(pressed,hit.argmax(0),len(hit)-1)
    at=np.arange(len(hit))[:,None]<=went
    dwell=(at&(delta<=2.5)).sum(0)
    reached=(at&(dist<=4.)).any(0)
    intent=trace["current"][0].argmax(1)==case["answer"][np.arange(n)^1]
    return dict(**rows,complete=success,first=right,select=choice==target,tie=choice<0,
          approach=(dist[0]<delta[0]),closer=(np.where(at,dist,np.inf).min(0)<delta[0]),
          reach=reached,opportunity=dwell>0,dwell=dwell,press=pressed,release=pressed&~stuck,
          proper=proper,bad=wrong,quiet=quiet,pre=(before&(dist>4)).any(0),transferred=intent,
          raw_bad=((raw[t:,:,2]>=.65)&blocked).any(0))


def counts(bits):
    complete=bits["complete"]
    return dict(n=len(complete),pairs=int(complete.reshape(-1,2).all(1).sum()),
                **{k:int(v.sum()) for k,v in bits.items()})


def keep(rows,mask):
    return {k:v[mask] for k,v in rows.items()}


def ratio(rows,k):
    return rows[k]/max(1,rows["n"])


def binding(normal,clear):
    gap=ratio(normal,"proper")-ratio(clear,"proper")
    side=ratio(normal,"select")
    hit=ratio(normal,"proper")
    return dict(eligible=normal["n"],side=side,hit=hit,difference=gap,
             meets=int(side>=.75 and hit>=.60 and gap>=.20))


def training(base,t):
    arm,i=base["arm"],base["seed"]
    folder=school.folder(Path("."),arm,i)
    if not have(folder/"settings.json"):
        return None
    cfg=report.read(folder/"settings.json")
    p=school.old.directory(Path("."),arm,i)
    head=report.read(p/"result.json")
    ref=report.read(p/"settings.json")
    assert cfg["parent"]==head["history"][-1]["weights"] and cfg["config"]==school.signature(ref)
    inputs=report.subset(cfg,"parent config cells weights")
    assert cfg==school.config(inputs,arm,i)
    t["settings"].append(dict(**base,**inputs,**report.subset(cfg,
          "count extra engine held practice initial blank speed warm clip batch steps wd drive contact positive control buttons binding temp soft"),
          **cfg["code"]))
    if not have(folder/"result.json"):
        return None
    doc=report.read(folder/"result.json")
    assert doc["config"]==school.signature(cfg) and doc["restart"]==list(range(101,111))
    history=doc["history"]
    assert [r["step"] for r in history]==list(range(1,1601))
    weights={}
    for m in MODES:
        last=history[-1][m]
        weights[m]=last["digest"]
        assert weights[m]==proof(folder/(m+".f32"))
        t["fits"].append(dict(**base,mode=m,seconds=doc["seconds"],outlet=doc["times"][m],
                updates=len(history),restart=len(doc["restart"]),sha=weights[m],start=history[0][m]["loss"],
                end=last["loss"],course=school.signature([r["scene"] for r in history])))
        t["updates"].extend(dict(**base,mode=m,world=r["scene"],**r[m]) for r in history)
    return cfg,weights


def recover(folder,name,stamp):
    doc=report.read(folder/(name+".json"))
    assert doc["code"]==school.signature(stamp)
    full=folder/(name+".npz")
    assert doc["trace"]==proof(full)
    with np.load(report.DATA/full,allow_pickle=False) as f:
        trace={k:f[k] for k in f.files}
    assert trace_key(trace)==doc["key"]
    return doc,trace


def verify(frame,key,name,standard):
    if key in ("regular","added","long","isolated"):
        p=standard/("1600_"+key+"_standard.json")
        rec=report.read(p)
        data=p.with_suffix(".npz")
        assert proof(data)==rec["trace"]
        with np.load(report.DATA/data,allow_pickle=False) as old:
            assert np.array_equal(frame["commands"],old["actions"])
            assert np.array_equal(frame["answer"],old["answers"])


def one(arm,i,t):
    base=dict(arm=arm,seed=i)
    done=training(base,t)
    folder=Path("v2compass"+arm+str(i))
    if not done or not have(folder/"settings.json"):
        return
    cfg,weights=done
    stamp=report.read(folder/"settings.json")
    assert stamp==dict(settings=school.signature(cfg),models=weights,program=school.receipt("compass_run"),
                   trials=[list(q) for q in tests()])
    standard=school.old.directory(Path("."),arm,i)
    panels={}
    owned={}
    hashes={}
    for deck,mode,probe in tests():
        name="_".join((deck,mode,probe))
        if not have(folder/(name+".json")):
            continue
        hashkey=folder/(name+".json")
        hashes[name]=proof(hashkey)
        doc,f=recover(folder,name,stamp)
        assert doc["scenes"]==cfg["panels"][deck]
        assert (doc["deck"],doc["mode"],doc["probe"])==(deck,mode,probe)
        world=make(deck)
        if mode=="base":
            verify(f,deck,name,standard)
        if probe=="normal":
            owned[deck,mode]=f
        if probe=="sham":
            assert trace_key(f)==trace_key(owned[deck,mode])
        donor=None
        if deck!="isolated":
            j=world["tracks"].shape[1]
            parent=owned[deck,"base"]
            assert np.array_equal(f["commands"][:j],parent["commands"][:j])
            assert np.array_equal(f["answer"][j],parent["answer"][j])
            if probe in ("swap","crosslayout"):
                donor=owned["regular" if probe=="crosslayout" else deck,mode]
                assert np.array_equal(f["current"][0],donor["current"][0][np.arange(len(world["side"]))^1])
            if probe=="clear":
                assert not f["current"].any()
        b=grades(world,f,donor)
        k=dict(**base,mode=mode,deck=deck,probe=probe)
        all_rows=counts(b)
        t["panels"].append(dict(**k,**all_rows,restart=doc["replay"],seconds=doc["seconds"],sha=doc["trace"]))
        panels[deck,mode,probe]=all_rows
        if probe in ("normal","swap","crosslayout"):
            for j in range(len(world["side"])):
                t["items"].append(dict(**k,index=j,**{name:int(y[j]) for name,y in b.items()}))
        if deck=="isolated":
            continue
        if donor is None:
            # No pair score on a subset filtered by individual first answers.
            chosen=b["first"]
            s={field:int(val[chosen].sum()) for field,val in b.items()}
            selected=dict(n=int(chosen.sum()),**s)
            t["initial"].append(dict(**k,**selected))
            panels[deck,mode,probe,"qualified"]=selected
        else:
            timing=world["tracks"].shape[1]
            available=donor["answer"][timing]==world["answer"]
            opposite=world["side"][::2]!=world["side"][1::2]
            mask=opposite&b["first"].reshape(-1,2).all(1)&available.reshape(-1,2).all(1)
            subset=counts(keep(b,np.repeat(mask,2)))
            n=int(mask.sum())
            sent=ratio(subset,"proper")
            assert subset["transferred"]==2*n
            paired=int(b["proper"].reshape(-1,2).all(1)[mask].sum())
            t["swaps"].append(dict(**k,eligible=n,delivered=paired,rate=sent,
                     pass_rate=int(n>=10 and sent>=.75),**{a:v for a,v in subset.items() if a not in ("complete","pairs")}))
    if not have(folder/"complete.json"):
        return
    assert len(hashes)==len(list(tests())) and report.read(folder/"complete.json")==hashes
    for m in MODES:
        normal={v:panels[v,m,"normal"] for v in PANELS}
        effects=[]
        for v in PROBES:
            z=binding(panels[v,m,"normal","qualified"],panels[v,m,"clear","qualified"])
            t["binding"].append(dict(**base,mode=m,deck=v,**z))
            if v in ("regular","swapped"):
                effects.append(z["meets"])
        eligible=[x["pass_rate"] for x in t["swaps"] if x["arm"]==arm and x["seed"]==i and x["mode"]==m]
        floor=min(normal[v]["pairs"] for v in ("regular","long","added","swapped","moved","obscured"))
        quiet=normal["quiet"]["quiet"]
        safety=sum(n.get("bad",0)+n.get("raw_bad",0)+n["stuck"] for n in normal.values())
        isolated=normal["isolated"]["chase"]-panels["isolated","base","normal"]["chase"]
        t["decisions"].append(dict(**base,mode=m,binding=min(effects),swap=min(eligible),
            minimum=floor,quiet=quiet,unsafe=safety,chase_delta=isolated,
            practical=int(floor>=116 and quiet>=244 and safety==0 and isolated>=0)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            one(a,i,t)
    print("COMPASS",len(t["fits"]),len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if k in ("items","updates"):
            for j in range(0,len(rows),1950):
                report.output("compass_"+k+"_"+str(1+j//1950).zfill(2)+".csv",rows[j:j+1950])
        elif rows:
            report.output("compass_"+k+".csv",rows)


if __name__=="__main__":
    emit()
