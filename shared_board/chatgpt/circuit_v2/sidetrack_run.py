"""SIDETRACK. Optical choices and forced alternatives. Never write to the operating system."""
from pathlib import Path
import sys
import time
import argparse
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sidetrack_cases import (material,COUNT,REPLAY,SETS,EVENTS,VARIANTS,VIEWS,partner,
                              POLICIES,GAP,OBJECTS,ENDS)
from sidetrack_cell import attach
from parchment_run import (folder as parent,read,save,restore,decide,state,actors,MODELS,
                          sig,digest,proof,THRESHOLD,outputs as old_outputs)
from parchment_paths import (opening,visible,bits,same,scene,substitute,sense,signal,line,
                            outcome,policy,confidence_only)
from parchment_cases import FEE,stream
from notepad_cell import Memory

LOCK="bd6871426048c5670d7458cfbf4f4d5a7460ea02cb66650b8507f6050886b968"
INDEX=(0,1,2,3)
ARMS=("signal","context")


def folder(h,a,i):
    return h/("v2sidetrack"+a+str(i))


def settings(h,a,i,deck):
    p=parent(h,a,i)
    src=p/"exam"
    spec=state(h,a,i)
    assert sig(deck)==LOCK and spec==read(src/"settings.json")
    assert read(src/"restart.json")["results"]==digest(src/"result.json")
    assert read(src/"result.json")["fresh"]==digest(src/"fresh"/"choices.json")
    return dict(arm=a,seed=i,stamp=sig(deck),parent=sig(spec),proof=digest(src/"restart.json"),
              threshold=THRESHOLD,price=FEE,extra=9,added=0,n=COUNT,replay=sig(REPLAY),
              engine=str(torch.__version__),streams=sig([stream("fresh",i,j) for j in range(2*COUNT)]),
              code={k:digest(Path(__file__).with_name(k+".py")) for k in
               ("sidetrack_run","sidetrack_cell","sidetrack_cases","parchment_cell","parchment_paths",
                "earmark_cell","surpriser_cell","notepad_cell","earmarkr_fit","notepad_course","ownvoice_run")})


def project(models,x,donor):
    result=dict(base=dict(route=decide(x["menu"]),menu=x["menu"],logit=0.))
    v=signal(x)
    for key in POLICIES[1:]:
        if key=="cross":
            m,z=models["signal"](v._replace(confidence=signal(donor).confidence))
        else:
            m,z=models[key](v)
        vals=m[0].tolist()
        assert vals[1:3]==x["menu"][1:3]
        if result["base"]["route"] in (1,2):
            assert vals==x["menu"]
        result[key]=dict(route=decide(vals),menu=vals,logit=float(z[0]))
    return result


def choices(rows,models):
    assert len(rows)==COUNT
    result=[]
    for j,z in enumerate(rows):
        one={}
        for stage in EVENTS:
            ev=z["events"][stage]
            q=rows[partner(j)]["events"][stage]
            assert q["form"]==ev["form"]
            start=project(models,ev["warning"],q["warning"]) if stage!="now" else {}
            variants={k:project(models,ev["bodies"][k],q["bodies"][k]) for k in VARIANTS}
            if stage=="now":
                assert variants["carry"]==variants["original"]==variants["neutral"]
            one[stage]=dict(pause=start,choices=variants)
        result.append(one)
    return result


def bundle(w,atlas,r,i,idx,joined,neutral,decision,deep,prior_data):
    info,words,h,prior,rng=opening(w,atlas,r,i,idx,"fresh")
    # The original actor actually wrote its sampled words. Refreshing the
    # extra currents on any generated piece is equivalent to copying that
    # actor's final eight strengths at its last tick, checked below.
    trace=h[-1][-1],torch.ones_like(h[-1][-1][:,:1])
    held=h+(trace,)
    if deep:
        _,text,ch,_,generator=opening(joined,atlas,r,i,idx,"fresh")
        assert text==words and same(held,ch) and torch.equal(generator,rng)
    if prior_data:
        original=prior_data["tree"]
        assert info==original["start"]
    def display(text,part="check",paper=False):
        return visible(w.desk,atlas,scene(r,part),text,paper)
    views=[]
    target=""
    if info["accepted"]:
        other=(info["item"]+1)%len(OBJECTS)
        target=line(r,info["item"])
        peer=r["hero"]+" found the "+OBJECTS[other]+"."
        views=[(display(text,paper=True),label) for text,label in
              ((words,target),(peer,line(r,other)),("",""))]
    question=display(r["check"])
    def field(levels,s):
        return {k:confidence_only(t) for k,t in sense(w.net,levels,s)._asdict().items()}
    events={}
    restored=substitute(h,prior)
    for stage in EVENTS:
        message=GAP if stage=="pause" else r.get(stage)
        first={}
        source=h
        prepared=held
        altered=restored
        read_changes=0
        if message:
            data=display(message,"edit")
            menu,source=w.net.scan(data,h,False)
            initial,prepared=joined.net.scan(data,held,False)
            assert torch.equal(menu,initial) and same(prepared[:-1],source)
            first=field(menu,source)
            # The original next contact can use the preceding answer.
            # But can that difference survive one more owner message?
            menu2,altered=w.net.scan(data,restored,False)
            a,b=source[-1][1],altered[-1][1]
            read_changes=int((a!=b).sum())
            assert torch.equal(menu,menu2)
            assert same(source,altered[:-1]+(altered[-1][:1]+(a,)+altered[-1][2:],))
        levels,old=w.net.scan(question,source,False)
        if stage!="now":
            alt,before=w.net.scan(question,altered,False)
            assert same(before,old) and torch.equal(levels,alt)
        m,t=joined.net.scan(question,prepared,False)
        u,v=neutral.net.scan(question,prepared,False)
        assert torch.equal(m,levels) and torch.equal(u,levels)
        targets=(old,t[:-1],v[:-1])
        if stage=="now":
            assert all(same(old,s) for s in targets)
        if deep:
            p,body=decision.net.scan(question,prepared,False)
            check=decision.net.decision(sense(w.net,levels,t[:-1]))[0]
            assert same(body,t) and torch.equal(p,check[0])
        correct=r["changed"]+ENDS[r["second"]] if stage=="change" else target
        paths={}
        for name,vec in zip(VARIANTS,targets,strict=True):
            if name!="original" and same(vec,old):
                paths[name]=paths["original"]
                continue
            forecast=outcome(w,levels,vec,rng,correct)
            paths[name]=dict(**field(levels,vec),forecast=forecast)
            a,b=old[-1][1],vec[-1][1]
            assert same(old,vec[:-1]+(vec[-1][:1]+(a,)+vec[-1][2:],))
            if deep and name=="carry":
                from ownvoice_run import roll
                _,q,_=roll(joined,t,rng.clone())
                assert sig(q["text"])==forecast["text"] and int(q["stopped"])==forecast["ended"]
        routes={}
        for kind,(image,label) in zip(VIEWS if views else (),views,strict=True):
            opt,after=w.net.scan(image,old,True)
            goal=correct if stage=="change" and kind!="blank" else label
            if kind!="blank":
                row=outcome(w,opt,after,rng,goal)
            else:
                row=dict(route=policy(opt),menu=opt.tolist(),state=bits(after))
            for actor,zz in ((joined,t),(neutral,v)):
                # Passing the same page through either transition must erase
                # all differences in the active writer except the spare trace.
                fresh,view=actor.net.scan(image,zz,True)
                assert torch.equal(opt,fresh) and same(after,view[:-1])
            routes[kind]=row
        if prior_data and stage!="pause":
            k={"now":0,"aside":2,"change":3}[stage]
            pre=original["choices"][k]
            assert paths["original"]["forecast"]==pre["direct"]
            if routes:
                assert [routes["own"],routes["exchange"]]==pre["views"]
        events[stage]=dict(warning=first,bodies=paths,views=routes,changed=read_changes,
           same_query=int(stage!="now"),form=sig(r["check"]),prior=bits(source),
           carry_changes=int((old[-1][1]!=t[-2][1]).sum()))
    assert info["live"]==bits(h) and info["position"]==proof(rng)
    return dict(opened=info,alternatives=bits(restored),trace=bits((trace,)),events=events)


@torch.inference_mode()
def run(h,a,i,restart=False):
    panels,deck=material(h)
    cfg=settings(h,a,i,deck)
    dst=folder(h,a,i)
    if not restart:
        dst.mkdir(exist_ok=True)
        save(dst/"settings.json",cfg)
    assert read(dst/"settings.json")==cfg
    source=parent(h,a,i)
    models={k:restore(source,k,read(source/"settings.json")) for k in ARMS}
    versions,atlas,_=actors(h,a,i)
    w=versions["linked"]
    joined=attach(w)
    neutral=attach(w,neutral=True)
    decision=attach(w,models["signal"])
    assert sum(x.numel() for x in joined.net.parameters())==sum(x.numel() for x in w.net.parameters())
    earlier=source/"exam"/"fresh"
    test=read(earlier/"choices.json")["receipts"]
    done={}
    verified=0
    for area in SETS:
        dest=dst/area
        if not restart:
            dest.mkdir(exist_ok=True)
        hashes=[]
        rows=[]
        for j,r in enumerate(panels[area]):
            code=j+(COUNT if area=="new" else 0)
            path=dest/("case%02d.json"%j)
            old=None
            if area=="earlier":
                prev=earlier/path.name
                assert digest(prev)==test[j]
                old=read(prev)
            if not path.exists() and not restart:
                t=time.monotonic()
                row=bundle(w,atlas,r,i,code,joined,neutral,decision,j in REPLAY,old)
                save(path,dict(setup=sig(cfg),case=sig(r),index=code,seconds=time.monotonic()-t,record=row))
            z=read(path)
            assert (z["setup"],z["case"],z["index"])==(sig(cfg),sig(r),code)
            if restart and j in REPLAY:
                assert bundle(w,atlas,r,i,code,joined,neutral,decision,True,old)==z["record"]
                verified+=1
            rows.append(z["record"])
            hashes.append(digest(path))
            if j%8==7 or not j:
                print(a,i,area,j+1,"checked" if restart else "done",flush=True)
        proposal=choices(rows,models)
        path=dest/"choices.json"
        obj=dict(setup=sig(cfg),hashes=hashes,outputs=proposal)
        if not restart:
            save(path,obj)
        assert read(path)==obj
        done[area]=digest(path)
    if not restart:
        save(dst/"result.json",done)
    assert read(dst/"result.json")==done
    if restart:
        assert verified==2*len(REPLAY)
        save(dst/"restart.json",dict(checked=verified,sha=digest(dst/"result.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=MODELS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
