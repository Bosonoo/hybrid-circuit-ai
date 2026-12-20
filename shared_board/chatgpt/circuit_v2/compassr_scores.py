"""COMPASSR. Verify the stored command, infer the actual hand and grade each stage."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from compassr_run import school,tests,trace_key,PROBES,setup
from compassr_train import added,FRESH
from compass_scores import grades,counts,keep,ratio,binding,recover,verify
from compass_world import make,Display,PANELS,d
from compass_cell import PARENTS,MODES
from caravan_scores import have,proof


def sense(base,mode,folder,sha,t):
    """Read the first trainable projection at the exact six calibration glyphs."""
    p=folder/(mode.removeprefix("old")+".f32")
    assert proof(p)==sha
    v=np.fromfile(report.DATA/p,dtype="<f4")
    assert len(v)==school.original.count(school.new(base["seed"]))
    a=np.stack([d.PATTERN[l].reshape(-1)/255. for l in d.LETTERS])
    logits=a@v[:90].reshape(6,15).T+v[90:96]
    w=np.exp(logits-logits.max(1,keepdims=True))
    w/=w.sum(1,keepdims=True)
    result=w.argmax(1)
    for j,letter in enumerate(d.LETTERS):
        t["glyphs"].append(dict(**base,mode=mode,letter=letter,winner=d.LETTERS[result[j]],
             right=int(j==result[j]),probability=float(w[j,j]),margin=float(w[j,j]-np.delete(w[j],j).max()),
             **{x:float(y) for x,y in zip(d.LETTERS,w[j],strict=True)},sha=sha))
    return dict(right=int((result==np.arange(6)).sum()),minimum=float(w.diagonal()[-2:].min()))


def contact(world,trace,bits):
    cam=Display(world)
    which=np.arange(cam.n)
    landed,other,air=np.zeros((3,cam.n),bool)
    for action in trace["commands"]:
        t=cam.t
        distance,edge=cam.apply(action)
        if t<cam.horizon:
            continue
        decoy=world["positions"][which,1-world["side"]]
        gap=np.linalg.norm(cam.xy-decoy,axis=1)
        yes=edge&(distance<=4)
        no=edge&(gap<=4)
        assert not np.any(yes&no)
        landed|=yes
        other|=no
        air|=edge&~yes&~no
    assert np.array_equal(bits["press"],landed|other|air)
    assert (bits["proper"]<=landed).all()
    return dict(**bits,landed=landed,opposite=other,air=air)


def split_errors(world,trace,bits):
    """Post hoc only. Attribute before the first hand movement to either button."""
    idx=np.arange(len(world["side"]))
    answer=trace["answer"][world["tracks"].shape[1]]
    correct=answer==world["answer"]
    decoy=answer==world["legend"][idx,1-world["side"]]
    assert np.array_equal(correct,bits["first"]) and not (correct&decoy).any()
    unknown=~(correct|decoy)
    wrong=bits["opposite"]
    select=bits["select"]
    assigned=wrong.astype(int)
    match=np.zeros_like(assigned)
    for name,group in (("goal",correct),("decoy",decoy),("absent",unknown)):
        match+=wrong&group
        yield dict(identified=name,n=int(group.sum()),**{k:int(bits[k][group].sum()) for k in
            ("first","select","tie","approach","reach","opportunity","press","release","proper",
             "air","opposite","stuck","bad","early","complete")},
            wrong_started_right=int((group&wrong&select).sum()),
            wrong_started_wrong=int((group&wrong&~select&~bits["tie"]).sum()),
            wrong_started_tied=int((group&wrong&bits["tie"]).sum()))
    assert (assigned==match).all()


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
          "count extra engine held practice initial blank speed warm clip batch steps wd drive contact positive control buttons binding temp soft labels presentation"),
          **cfg["code"]))
    if not have(folder/"result.json"):
        return None
    doc=report.read(folder/"result.json")
    assert doc["config"]==school.signature(cfg) and doc["restart"]==list(range(101,111))
    history=doc["history"]
    assert [r["step"] for r in history]==list(range(1,1601))
    parent=school.original.folder(Path("."),arm,i)
    ref=report.read(parent/"result.json")
    assert ref["config"]==school.signature(school.original.config(inputs,arm,i))
    before=ref["history"]
    assert len(before)==1600 and sorted(q["prior"] for q in history)==list(range(1,1601))
    for row in history:
        j=row["prior"]
        assert j==school.position(row["step"]) and row["scene"]==before[j-1]["scene"]
        if row["step"]<4:
            assert all(row[m]==before[j-1][m] for m in MODES)
    earlier={m:before[-1][m]["digest"] for m in MODES}
    weights={}
    letters={}
    for m in MODES:
        last=history[-1][m]
        weights[m]=last["digest"]
        assert weights[m]==proof(folder/(m+".f32"))
        letters[m]=sense(base,m,folder,weights[m],t)
        letters["old"+m]=sense(base,"old"+m,parent,earlier[m],t)
        t["fits"].append(dict(**base,mode=m,seconds=doc["seconds"],outlet=doc["times"][m],
                updates=len(history),restart=len(doc["restart"]),sha=weights[m],start=history[0][m]["loss"],
                end=last["loss"],course=school.signature([r["scene"] for r in history])))
        t["updates"].extend(dict(**base,mode=m,prior=r["prior"],world=r["scene"],**r[m]) for r in history)
    return cfg,weights,earlier,letters


def one(arm,i,t):
    base=dict(arm=arm,seed=i)
    done=training(base,t)
    folder=Path("v2compassr"+arm+str(i))
    if not done or not have(folder/"settings.json"):
        return
    cfg,weights,earlier,letters=done
    stamp=report.read(folder/"settings.json")
    assert stamp==setup(cfg,weights,earlier)
    first=Path("v2compass"+arm+str(i))
    oldstamp=report.read(first/"settings.json")
    assert oldstamp["models"]==earlier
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
        world=added(deck) if deck in FRESH else make(deck)
        assert d.proof(world)==doc["scenes"]
        assert doc["replay"]==((1 if deck=="isolated" else 3) if probe=="normal" else 0)
        if mode=="base":
            verify(f,deck,name,standard)
            before,prior=recover(first,name,oldstamp)
            assert doc["key"]==before["key"] and trace_key(f)==trace_key(prior)
        if probe=="normal":
            owned[deck,mode]=f
        if probe=="sham":
            assert trace_key(f)==trace_key(owned[deck,mode])
        donor=None
        if deck!="isolated":
            j=world["tracks"].shape[1]
            parent=owned[deck,"olddirect" if deck in FRESH else "base"]
            assert np.array_equal(f["commands"][:j],parent["commands"][:j])
            assert np.array_equal(f["answer"][j],parent["answer"][j])
            if probe in ("swap","crosslayout"):
                donor=owned["regular" if probe=="crosslayout" else deck,mode]
                assert np.array_equal(f["current"][0],donor["current"][0][np.arange(len(world["side"]))^1])
            if probe=="clear":
                assert not f["current"].any()
        b=grades(world,f,donor)
        if probe=="normal" and deck!="isolated":
            b=contact(world,f,b)
        k=dict(**base,mode=mode,deck=deck,probe=probe)
        if deck!="isolated" and probe=="normal" and mode!="base":
            t["attribution"].extend(dict(**k,**r) for r in split_errors(world,f,b))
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
        shifted=min(panels[v,m,"normal"]["pairs"] for v in FRESH)
        safety+=sum(sum(panels[v,m,"normal"][k] for k in ("raw_bad","bad","stuck")) for v in FRESH)
        t["decisions"].append(dict(**base,mode=m,binding=min(effects),swap=min(eligible),
            minimum=floor,shifted=shifted,quiet=quiet,unsafe=safety,chase_delta=isolated,
            practical=int(min(floor,shifted)>=116 and quiet>=244 and safety==0 and isolated>=0)))
        previous="old"+m
        gains=[]
        errors=[]
        risks=[]
        losses=[]
        for v in ("regular","swapped"):
            prior=grades(make(v),recover(first,v+"_"+m+"_normal",oldstamp)[1])
            losses.append(counts(prior)["pairs"]-normal[v]["pairs"])
        for v in FRESH:
            at=added(v)["tracks"].shape[1]
            assert np.array_equal(owned[v,m]["answer"][at],
                                  owned[v,previous]["answer"][at])
            a=panels[v,m,"normal"]
            b=panels[v,previous,"normal"]
            first_a=panels[v,m,"normal","qualified"]
            first_b=panels[v,previous,"normal","qualified"]
            assert first_a["n"]==first_b["n"]
            gains.append(first_a["proper"]-first_b["proper"])
            errors.append(a["opposite"]-b["opposite"])
            changes={k:a[k]-b[k] for k in ("bad","raw_bad","stuck","early")}
            risks.extend(changes.values())
            t["gains"].append(dict(**base,mode=m,deck=v,eligible=first_a["n"],before=first_b["proper"],
                 after=first_a["proper"],gain=gains[-1],net=a["proper"]-b["proper"],other=errors[-1],
                 gap=a["air"]-b["air"],pair_change=a["pairs"]-b["pairs"],**changes))
        g=letters[m]
        z=g["right"]==6 and g["minimum"]>=.4
        t["transfer"].append(dict(**base,mode=m,**g,was=letters[previous]["right"],
            min_gain=min(gains),max_wrong=max(errors),max_safety=max(risks),max_loss=max(losses),
            passes=int(z and min(gains)>=10 and max(losses)<=2 and max(errors)<=2 and max(risks)<=0)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            one(a,i,t)
    print("COMPASSR",len(t["fits"]),len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if k in ("items","updates"):
            for j in range(0,len(rows),1800):
                report.output("compassr_"+k+"_"+str(1+j//1800).zfill(2)+".csv",rows[j:j+1800])
        elif rows:
            report.output("compassr_"+k+".csv",rows)


if __name__=="__main__":
    emit()
