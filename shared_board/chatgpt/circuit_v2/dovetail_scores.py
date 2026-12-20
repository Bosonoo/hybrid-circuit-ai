"""DOVETAIL metrics. Reconstruct outcomes from predicted letters and action levels."""
from pathlib import Path
from collections import defaultdict
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_train import signature,digest
from dovetail_cases import (BODIES,VARIANTS,EPISODES,SINGLE,TASKS,deck,verify_deck,lock,SALT)
from dovetail_sense import targets,LOCK,sources
from dovetail_train import directory,STEPS,BATCH,RATE,L2,THRESHOLD,SETTLE,GAIN
from dovetail_run import settings,CONDITIONS,PANELS
from dovetail_cell import N,SITES

VIEW=("actual","exchange","clear","before","once","twice")
DOSES=(1,100,101,110,512,1024,1536,2048)


def num(mask):
    return int(mask.sum())


def pct(values,scale=100):
    return round(float(values.mean()*scale),5) if len(values) else 0.


def runs(status):
    return num(status.reshape(-1,6).all(-1))


def bundle(raw,reference,paired):
    goals,truth=reference
    n=len(goals)
    j=np.arange(n)
    partner=(j//6)*6+(j%6+3)%6 if paired else j
    action,words,route,spelling=(raw[x] for x in ("action","letters","route","glyph"))
    assert np.isfinite(action).all() and np.isfinite(route).all()
    assert np.allclose(action.sum(-1),1.) and np.all(action>=0.)
    assert np.all(words<27) and np.all(spelling<27)
    assert action.shape[1]==n and action.shape[3]==5 and words.shape[1:]==(n,N)
    assert route.shape==(n,action.shape[2],SITES) and spelling.shape==(*route.shape,N)
    assert np.all(route>=0.) and np.all(route.sum((1,2))<1.0001)
    assert np.array_equal(action[0],action[1]) and np.array_equal(words[0],words[1])
    address=(spelling==truth[:,None,None,:]).all(-1)
    active=goals>=3
    if paired:
        assert address[active,0].any(1).all()
        assert np.array_equal(action[0],action[2]) and np.array_equal(action[0],action[3])
        assert np.allclose(action[0,:,:-1],np.repeat(action[0,::3,:-1],3,axis=0))
    contribution=(route*address).sum((1,2))
    present=address.any((1,2))
    lead=address.reshape(n,-1)[j,route.reshape(n,-1).argmax(-1)]&(contribution>0)
    read=dict(available=num(active&present),high=num(active&lead),target=pct(contribution[active]),
              earlier=pct(route[active,:-1].sum((1,2))),latest=pct(route[active,-1].sum(1)))
    # Check the decomposition of the original word logits against their recorded maxima.
    scores=np.zeros((n,N,27),dtype=np.float32)
    for col in range(N):
        np.add.at(scores[:,col,:],(j[:,None,None],spelling[...,col]),route)
    logits=scores[j[:,None],np.arange(N),words[0]]
    assert np.all(logits+2.e-5>=scores.max(2))
    return read,partner


def score(prob,word,ref,other):
    aim,truth=ref
    peak=prob.max(-1)
    choice=prob.argmax(-1)
    stable=peak>=np.float32(THRESHOLD)
    took=np.where(stable,choice,2)
    expected=np.full_like(choice,2)
    expected[:,-1]=aim
    strict=(took==expected)&stable
    right=took==expected
    ready=strict.all(-1)
    mistaken=(expected==2)&(took!=2)
    active=aim>=3
    saw=(word==26)
    stop=saw.any(1)
    reply=np.where(saw.cumsum(1)>0,26,word)
    same=(reply==truth).all(1)&stop
    alternate=(reply==truth[other]).all(1)&stop
    perfect=(~active|same)&ready
    changed=(~active|alternate)&ready
    gates=dict(n=len(aim),lines=aim.size*prob.shape[1],prefix=expected[:,:-1].size,
        still=num(strict[:,:-1]),unwanted=num(mistaken),any_before=num(mistaken[:,:-1]),
        low=num(~stable),hold=num(~stable&(expected==2)),asked=num(active),
        finish=num(active&stop),first=num(active&(reply[:,0]==truth[:,0])),
        exact=num(active&same),task=num(strict[:,-1]),chosen=num(right[:,-1]),
        reach=num(ready),qualified=num(perfect),lax=num((~active|same)&right.all(1)),
        donor=num(changed),other=num(active&alternate&~same),original=num(active&same&~alternate))
    return gates,dict(declared=choice[:,-1],contact=took[:,-1],right=strict[:,-1],
        present=active,letter=same,valid=stop,clean=ready,complete=perfect,transfer=changed,
        harmful=mistaken.any(-1),opposite=alternate&~same,held=~stable[:,-1])


def decision(lookup,mode):
    def at(name,option="actual",variant=mode):
        return lookup[variant,name,option]
    primary=at("plain")
    gate={n:at(n)["six"] for n in EPISODES}
    measure=(gate["plain"]>=40 and gate["style"]>=36 and gate["ask"]>=36 and
        gate["both"]>=30 and gate["delay"]>=30 and gate["earlier"]>=48)
    swapped=at("plain","exchange")["donor_six"]
    clear=at("plain","clear")["six"]
    causal=measure and swapped>=36 and clear<=2
    neighbour=gate["both"]-at("both","actual","compete")["six"]
    contest=gate["both"]-at("both","actual","local")["six"]
    cycles=gate["both"]-at("both","once")["six"]
    added=int(mode=="both" and min(neighbour,contest)>=4 and cycles>=2)
    quiet=sum(at(n)["unwanted"] for n in PANELS)
    raw=sum(at(n)["any_before"] for n in PANELS)
    ordinary=all(10*at("menu")[key+"_ok"]>=9*at("menu")[key]
                 for key in ("write","chat"))
    apps=at("writer")["qualified"]
    copy=at("copy")["qualified"]
    other=min(gate[k] for k in ("passive","lower","length"))
    ready=not quiet and ordinary and apps==16 and copy>=90 and other>=24
    return dict(**gate,exchange=swapped,blank=clear,neighbour=neighbour,contest=contest,
            cycles=cycles,unwanted=quiet,on_lesson=raw,applications=apps,copied=copy,
            ordinary=int(ordinary),sufficient=int(measure),binding=int(causal),
            contrast=added,delivery=int(ready),passed=int(bool(causal and ready and added)))


def panel_scores(t,lookup,meta,name,desc,trace,items,reference):
    paired=name in EPISODES
    n=len(items)
    goals,truth=reference
    variants=CONDITIONS if paired else ("actual","sham","before","once","twice")
    assert list(variants)==desc["conditions"] and trace["action"].shape[0]==len(variants)
    details,swap=bundle(trace,reference,paired)
    t["memory"].append(dict(**meta,panel=name,**details))
    for j,kind in enumerate(variants):
        row,arrays=score(trace["action"][j],trace["letters"][j],reference,swap)
        for i,key in enumerate(TASKS):
            mask=goals==i
            row[key]=num(mask)
            row[key+"_ok"]=num(mask&arrays["complete"])
        info=dict(**meta,panel=name,variant=kind)
        if paired:
            row.update(six=runs(arrays["complete"]),six_names=runs(arrays["letter"]),
                       six_actions=runs(arrays["clean"]),donor_six=runs(arrays["transfer"]))
            for k,role in enumerate(("gave","took","kept")):
                mask=np.arange(n)%3==k
                t["roles"].append(dict(**info,role=role,n=num(mask),
                    **{r:num(mask&arr) for r,arr in arrays.items() if r not in ("contact","declared")}))
            if kind in ("actual","exchange","clear"):
                bits=np.left_shift(1,np.arange(6))
                fields={q:np.sum(u.reshape(-1,6)*bits,axis=1) for q,u in arrays.items()
                          if q in ("letter","clean","complete","transfer","harmful","opposite")}
                for pair in range(n//6):
                    t["pairs"].append(dict(**info,pair=pair,**{k:int(v[pair]) for k,v in fields.items()}))
        if kind=="actual":
            for i,key in enumerate(TASKS):
                mask=goals==i
                if mask.any():
                    t["actions"].append(dict(**info,asked=key,n=num(mask),right=num(mask&arrays["right"]),
                      qualified=num(mask&arrays["complete"]),unresolved=num(mask&arrays["held"]),
                      **{k:num(mask&(arrays["contact"]==j)) for j,k in enumerate(TASKS)}))
        lookup[meta["mode"],name,kind]=row
        t["panels"].append(dict(**info,**row))


def training(t,root,rel,m):
    p=rel/"settings.json"
    if not (root/p).exists():
        return None,None
    meta=report.read(p)
    assert meta["code"]=={**sources(),"dovetail_train":digest(Path(__file__).with_name("dovetail_train.py"))}
    assert meta["lock"]==LOCK and meta["steps"]==STEPS and meta["batch"]==BATCH
    assert meta["seed"]==m["seed"] and meta["family"]==m["family"]
    assert meta["lr"]==RATE and meta["decay"]==L2 and meta["threshold"]==THRESHOLD
    assert meta["cycles"]==SETTLE and meta["scale"]==GAIN
    basic={k:v for k,v in meta.items() if not isinstance(v,dict) and k not in m}
    rec=dict(**m,**basic,settings=signature(meta),base=meta["origin"]["language"]["sha256"],
           optics=signature(meta["origin"]["optics"]),data=meta["course"]["sha256"],**meta["code"])
    t["settings"].append(rec)
    if not (root/rel/"practice.json").exists():
        return meta,{}
    p=report.read(rel/"practice.json")
    assert p["header"]==signature(meta)
    t["exposure"].append(dict(**m,**p["light"],seconds=p["seconds"]))
    fits={}
    for v in VARIANTS:
        sub=rel/v
        if not (root/sub/"result.json").exists():
            continue
        d=report.read(sub/"result.json")
        assert d["stamp"]==signature(dict(settings=signature(meta),mode=v))
        assert d["mode"]==v and d["last"]==STEPS and d["through"]==110
        assert d["first"]==digest(root/sub/"first.pt") and d["file"]==digest(root/sub/"final.pt")
        logs=sum((report.read(sub/("steps"+str(n)+".json")) for n in range(8)),[])
        assert signature(logs)==d["history"] and [a["step"] for a in logs]==list(range(1,STEPS+1))
        fits[v]=d
        t["fits"].append(dict(**m,**d))
        for number in DOSES:
            t["steps"].append(dict(**m,mode=v,**logs[number-1]))
        for j in range(0,STEPS,128):
            block=logs[j:j+128]
            row={k:round(sum(a[k] for a in block)/len(block),8) for k in ("gradient","loss","action","letters")}
            t["training"].append(dict(**m,mode=v,first=j+1,last=j+128,**row,
               **{k:sum(a[k] for a in block) for k in ("actions","right","wrong","queries","whole")}))
    if fits:
        assert len({d["start"] for d in fits.values()})==len({d["schedule"] for d in fits.values()})==1
    return meta,fits


def emit():
    assert lock()==LOCK
    t=defaultdict(list)
    root=report.DATA
    for k,row in verify_deck().items():
        t["cases"].append(dict(panel=k,salt=SALT,**row))
    groups={k:deck(k) for k in PANELS}
    refs={k:tuple(z.numpy() for z in targets(v)) for k,v in groups.items()}
    for i in (1,2,3):
        for f in BODIES:
            rel=directory(Path(),f,i)
            m=dict(seed=i,family=f)
            train,fits=training(t,root,rel,m)
            sub=rel/"check"
            if not fits or not (root/sub/"settings.json").exists():
                continue
            cfg=report.read(sub/"settings.json")
            assert cfg==settings(train,fits)
            full=(root/sub/"result.json").is_file()
            if full:
                record=report.read(sub/"result.json")
                assert record["settings"]==signature(cfg) and set(record["panels"])==set(PANELS)
            lookup={}
            for name in PANELS:
                p=sub/(name+".json")
                if not (root/p).is_file():
                    continue
                doc=report.read(p)
                if full:
                    assert record["panels"][name]==digest(root/p)
                assert doc["settings"]==signature(cfg) and doc["panel"]==name
                t["exposure"].append(dict(**m,**doc["exposure"],seconds=doc["seconds"],
                    shared=doc["shared"],maximum_branch=doc["max_shared"]))
                assert set(doc["modes"])==set(VARIANTS)
                for mode,d in doc["modes"].items():
                    a=dict(**m,mode=mode)
                    t["records"].append(dict(**a,panel=name,validation=cfg["validation"],
                          receipt=digest(root/p),**{k:q for k,q in d.items() if k!="conditions"}))
                    path=root/sub/(name+"_"+mode+".npz")
                    assert d["trace"]==digest(path)
                    with np.load(path,allow_pickle=False) as reader:
                        trace={k:reader[k] for k in reader.files}
                    panel_scores(t,lookup,a,name,d,trace,groups[name],refs[name])
            if full:
                for mode in VARIANTS:
                    t["decisions"].append(dict(**m,mode=mode,**decision(lookup,mode)))
    print("DOVETAIL",len(t["fits"]),len(t["records"]),len(t["decisions"]))
    for key,rows in t.items():
        for j in range(0,len(rows),2304):
            suffix=("_%02d"%(j//2304+1)) if key in ("roles","pairs","panels") else ""
            assert suffix or j==0
            report.output("dovetail_"+key+suffix+".csv",rows[j:j+2304])


if __name__=="__main__":
    emit()
