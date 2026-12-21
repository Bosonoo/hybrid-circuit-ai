"""HAVEN. Frozen actor, teacher-free optical histories and paired read decisions."""
from pathlib import Path
import sys
import argparse
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import quartet_run as cross
from quartet_run import (read,save,sig,bits,digest,actors,MODELS,visible,scene,opening,decide,same,
          ENDS,roll,replay,proof,parent)
from haven_fit import (folder as fits,config,material,restore)
from haven_cases import ACTIONS,EVENTS,RESTART,OBJECTS,VIEWS,COUNT
from haven_cell import attach,review,keep
from haven_measure import summarize,judge


def folder(h,a,i):
    return h/("v2haven"+a+str(i))


def setup(h,a,i,deck):
    seal=deck[-1]
    cfg=config(i,seal)
    p=fits(h,i)
    assert read(p/"settings.json")==cfg
    assert read(p/"restart.json")["result"]==digest(p/"result.json")
    z=cross.folder(h,a,i)
    assert read(z/"restart.json")["proof"]==digest(z/"result.json")
    old=cross.prev.folder(h,a,i)/"new"
    assert digest(old/"choices.json")==read(z/"settings.json")["earlier"]
    assert read(z/"settings.json")["config"]==seal["parent"]
    return dict(arm=a,seed=i,n=COUNT,policy=list(ACTIONS),proof=seal,study=digest(p/"result.json"),
        earlier=digest(z/"result.json"),cross=digest(z/"restart.json"),engine=str(torch.__version__),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in
           ("haven_run","haven_fit","haven_cell","haven_measure","haven_cases","quartet_run",
            "parchment_cell","sidetrack_run","ownvoice_run","parchment_paths","notepad_course")})


def writers(h,a,i,cfg):
    base=parent(h,a,i)
    decision=cross.restore(base,"signal",read(base/"settings.json"))
    variants,atlas,_=actors(h,a,i)
    w=variants["linked"]
    variants={}
    for k in ACTIONS:
        m=restore(h,i,k,cfg) if k in ("learned","shuffled") else None
        variants[k]=attach(w,decision,k,m)
    return variants,atlas


def emit(writer,levels,before,rng):
    after,result,final=roll(writer,replay(before),rng.clone())
    data=dict(route=decide(levels.tolist()),menu=levels.tolist(),
              state=bits(before),future=bits(after),random=proof(final),first=result["first"],
              text=sig(result["text"]),ended=int(result["stopped"]),length=len(result["ids"]))
    return data,result["text"]


def match(expected,reply):
    assert expected["chosen"]==reply["route"] and expected["lights"]==reply["menu"]
    assert all(expected["evidence"][k]==reply[k] for k in
            ("state","future","random","first","text","ended","length"))


def trial(variants,atlas,r,phrases,i,j,meta,prior):
    w=variants["ordinary"]
    opened,text,history,_,rng=opening(w,atlas,r,i,COUNT+j,"fresh")
    assert opened==meta["record"]["opened"]
    assert history[-1][3].item()>0
    def see(raw,part,paper=False):
        return visible(w.desk,atlas,scene(r,part),raw,paper)
    query=see(r["check"],"check")
    targets={}
    if opened["accepted"]:
        assert opened["item"]>=0
        alt=(opened["item"]+1)%len(OBJECTS)
        peer=r["hero"]+" found the "+OBJECTS[alt]+"."
        targets={name:see(line,"check",True) for name,line in
                 (("own",text),("exchange",peer),("blank",""))}
    branches={}
    for key in EVENTS:
        raw=see(phrases[key],"edit")
        # The base always calculates the complete incoming transition.
        menu,ordinary=w.net.scan(raw,history,False)
        command=decide(menu.tolist())
        baseline=bits(ordinary)
        if key in cross.EVENTS:
            assert baseline==meta["record"]["events"][key]["prior"]
        cache={}
        plans={}
        for k,variant in variants.items():
            z=variant.net.voltage(raw)
            hold=review(menu,history,False,z)
            s=keep(history,ordinary) if hold else ordinary
            if j in RESTART:
                menu2,t2,decision=variant.net.pulse(raw,history,False)
                assert same(t2,s) and decision==dict(score=z,hold=int(hold)) and torch.equal(menu2,menu)
            mask=14 if hold else 0
            if mask not in cache:
                # For Wait examine the provisional response *before* the
                # wait-only write veto, exactly as in QUARTET. It is never
                # scored as written. Write and Files are never vetoed here.
                levels,active=w.net.scan(query,s,False)
                immediate,res=emit(w,levels,active,rng)
                if key in cross.EVENTS and prior:
                    ex=prior["events"][key]["rows"][mask]
                    assert bits(s)==ex["stimulus"]
                    match(ex,immediate)
                elif key in cross.EVENTS and not hold:
                    old=meta["record"]["events"][key]["bodies"]["original"]["forecast"]
                    assert all(immediate[q]==old[q] for q in
                            ("state","future","random","first","text","ended","length"))
                viewed={}
                for name,light in targets.items():
                    p,t=w.net.scan(light,active,True)
                    if name=="blank":
                        viewed[name]=dict(menu=p.tolist(),route=decide(p.tolist()),state=bits(t))
                    else:
                        viewed[name]=emit(w,p,t,rng)[0]
                cache[mask]=(s,active,dict(reply=immediate,views=viewed))
            prev,after,values=cache[mask]
            assert same(s,prev)
            if j in RESTART:
                motor,final=variant.net.scan(query,s,False)
                assert motor.tolist()==values["reply"]["menu"]
                if values["reply"]["route"]!=2:
                    assert same(final,after)
                if values["reply"]["route"]==3 and targets:
                    for d,light in targets.items():
                        m,t=variant.net.scan(light,final,True)
                        assert m.tolist()==values["views"][d]["menu"] and bits(t)==values["views"][d]["state"]
            plans[k]=dict(score=z,hold=int(hold),mask=mask,state=bits(s),**values)
        branches[key]=dict(visible=sig(phrases[key]),middle=menu.tolist(),action=command,plans=plans)
    assert bits(history)==opened["live"] and proof(rng)==opened["position"]
    return dict(opened=opened,question=sig(r["check"]),events=branches)


@torch.inference_mode()
def run(h,a,i,restart=False):
    deck=material(h)
    _,_,items,phrases,seal=deck
    cfg=setup(h,a,i,deck)
    out=folder(h,a,i)
    if not restart:
        out.mkdir(exist_ok=True)
        save(out/"settings.json",cfg)
    assert read(out/"settings.json")==cfg
    versions,atlas=writers(h,a,i,config(i,seal))
    src=cross.prev.folder(h,a,i)/"new"
    earlier=read(src/"choices.json")
    older=cross.folder(h,a,i)
    sections=read(older/"result.json")
    hashes=[]
    parts=[]
    for j,r in enumerate(items):
        filename="case%02d.json"%j
        path=out/filename
        assert digest(src/filename)==earlier["hashes"][j]
        meta=read(src/filename)
        assert sig(r)==meta["case"]
        last=None
        if j<cross.COUNT:
            assert digest(older/filename)==sections["hashes"][j]
            last=read(older/filename)["record"]
        if not restart and not path.exists():
            t=time.monotonic()
            record=trial(versions,atlas,r,phrases[j],i,j,meta,last)
            save(path,dict(index=j,setup=sig(cfg),source=digest(src/filename),
                           seconds=time.monotonic()-t,record=record))
        x=read(path)
        assert x["setup"]==sig(cfg) and x["index"]==j and x["source"]==digest(src/filename)
        if restart and j in RESTART:
            assert x["record"]==trial(versions,atlas,r,phrases[j],i,j,meta,last)
        hashes.append(digest(path))
        parts.extend(judge(x["record"],j,r,phrases[j]))
        if not j or (j+1)%4==0:
            print(a,i,j+1,"restart" if restart else "finished",flush=True)
    summary=summarize(parts)
    result=dict(config=sig(cfg),proof=hashes,judged=sig(parts),summary=summary)
    if not restart:
        save(out/"result.json",result)
    assert result==read(out/"result.json")
    if restart:
        save(out/"restart.json",dict(receipt=digest(out/"result.json"),replayed=list(RESTART)))
    print(a,i,summary["verdict"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("h",type=Path)
    p.add_argument("a",choices=MODELS)
    p.add_argument("i",type=int,choices=(1,2,3))
    p.add_argument("--restart",action="store_true")
    run(**vars(p.parse_args()))
