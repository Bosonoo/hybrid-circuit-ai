"""Physical use of a displayed notebook. The examiner cannot supply a response."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import time
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest,signature,atomic
from bookplate_cases import (VIEWS,ROLES,FAMILIES,KINDS,displays,scene,sheet,encounter,return_request,
                             subjects,visits,repeat,long_request,PANEL)
from bookplate_cell import read_page
from bookplate_world import Reading
from bookplate_train import restore,LOCK,source
from galley_run import state_distance,replay,codes
from keyway_cell import line,Pen
from ribbon_cell import LiveSheet
from ribbon_screen import write,save_turn,equivalent
from doorway_run import rating,scene_subset,source_eval
from daybook_run import direct
from spindle_load import prepared
from ribbon_port import initialize

STAGES=("book","erase","visit","review","menu","long")
MOTION=180
BOUNDS={"draft":(512,80000),"long":(4096,900000),"file":(24,6000)}


def identity():
    return dict(source_eval(),**{k:digest(Path(__file__).with_name(k+".py")) for k in
             ("bookplate_run","refrain_cases")})


def settings(family,seed,kind,arm,origin):
    return dict(family=family,seed=seed,kind=kind,portion=arm,origin=origin,
                cap=MOTION,bounds={k:list(v) for k,v in BOUNDS.items()},
                cases=LOCK,code=identity(),training=source())


def equal(a,b):
    x,s=a
    y,t=b
    equivalent((x,s.page),(y,t.page))
    assert torch.equal(s.levels,t.levels) and torch.equal(s.light,t.light)
    assert (s.choice,s.closed,s.viewed,s.first)==(t.choice,t.closed,t.viewed,t.first)


def fingerprint(t):
    h=sha256()
    for layer in t.language:
        for field in layer:
            h.update(field.detach().cpu().contiguous().numpy().tobytes())
    for v in t.memory:
        h.update(np.asarray(v).tobytes())
    h.update(t.rng.numpy().tobytes())
    h.update(np.asarray([t.row,t.pending,t.opening,t.fault],dtype="<i8").tobytes())
    return h.hexdigest()


def checkpoint(path,carry):
    page,xy=carry
    packed=dict(language=page.language,rng=page.rng,
        pen=[torch.from_numpy(i.copy()) if isinstance(i,np.ndarray) else int(i) for i in page.memory],
        info=[int(i) for i in [page.row,page.pending,page.opening,page.fault]],cursor=[float(x) for x in xy])
    if not path.exists():
        atomic(path,lambda f:torch.save(packed,f))
    t,(x,y)=restore_state(path)
    assert fingerprint(t)==fingerprint(page) and (x,y)==xy
    return digest(path)


def restore_state(path):
    info=torch.load(path,map_location="cpu",weights_only=True)
    pen=Pen(*(i.numpy() if isinstance(i,torch.Tensor) else i for i in info["pen"]))
    a,b,c,d=info["info"]
    return LiveSheet(info["language"],pen,a,b,info["rng"],bool(c),d),tuple(info["cursor"])


def open_tabs(actor,prior,world,allow_file=True):
    state=actor.ready(prior)
    first=world.frame()
    hidden=replay(world)
    hidden.content="A distinct private draft"
    hidden.wish="different"
    hidden.case.update(phrase="other",grade=11)
    hidden.changed=True
    assert np.array_equal(first,hidden.frame())
    equal(actor.move(first,state),actor.move(hidden.frame(),replay(state)))
    stamp=sha256(first.tobytes()).hexdigest()
    before=fingerprint(state.page)
    q=line(actor.w,first,68)
    observed=int(q is not None and np.array_equal(q,codes(world.message)))
    doc=0
    tape=[]
    held=0
    timing=[]
    comparison=None
    picture=""
    extra=0.
    for i in range(2*MOTION):
        if i>=MOTION and (not world.viewing or not allow_file):
            break
        if world.viewing and i>=timing[0]+MOTION:
            break
        frame=world.frame()
        if not state.viewed and world.viewing:
            picture=sha256(frame.tobytes()).hexdigest()
            actual=read_page(actor.w,frame)
            doc=int(actual is not None and np.array_equal(actual,codes(sheet(world.content))))
        if i==4:
            comparison=replay((world,state))
        answer=actor.move(frame,state)
        if comparison is not None and i<14:
            other,s=comparison
            twin=actor.move(other.frame(),s)
            equal(answer,twin)
            other.step(twin[0])
            comparison=(other,twin[1])
            held+=1
        action,state=answer
        tape.append(action)
        world.step(action)
        if world.edge==1:
            timing.append(i+1)
        if state.closed and not world.down:
            break
    entry=actor.join(world.frame(),state)
    if state.viewed:
        extra=float(state.page.language[-1][1].abs().sum())
    assert len(timing)==world.attempts==len(world.choices)
    path=np.asarray(tape,dtype=np.float32)
    data=dict(start=stamp,history=before,file=picture,seen=observed,doc=doc,restored=held,hidden=1,
              first=state.first,initial=state.light.tolist(),second=state.choice,
              levels=state.levels.tolist(),closed=state.closed,read=int(state.viewed),current=extra,
              selected=world.selected,opened=world.opened,choices=world.choices,contact=timing,
              accesses=world.visits,presses=world.attempts,missed=world.missed,entered=int(entry is not None),
              move=len(path),pressure=int((path[:,2]>=.65).sum()),held=int(world.down),
              moving=int((np.linalg.norm(path[:,:2],axis=1)>.1).sum()))
    return entry,path,data


def menu(actor,bank,folder,cfg,view):
    path=folder/(view+".json")
    if path.exists():
        assert json.loads(path.read_bytes())["setup"]==signature(cfg)
        return
    rows=[]
    whole=[]
    t=time.monotonic()
    for d in scene_subset(view):
        world=Reading(bank,scene(d["group"]),d["prompt"],view=view)
        entry,moves,s=open_tabs(actor,None,world,False)
        # Same action clock as the earlier three-choice test. If the file
        # opens in error, log it as a distinct attempted destination.
        first=s["initial"]
        a=dict(held=s["held"],missed=s["missed"],presses=s["presses"],press0=s["choices"][0]
                   if s["choices"] else -1,raw=s["pressure"],travelling=s["moving"],opened=s["opened"],
                   entered=s["entered"],choice=s["first"],selected=s["selected"],seen=s["seen"])
        grade=rating(d,view,a)
        rows.append(dict(group=d["group"],intent=d["intent"],**a,**grade,ticks=len(moves),
              hidden=s["hidden"],restored=s["restored"],source=s["start"],write=first[0],reply=first[1],
              wait=first[2],files=first[3],opened_file=s["accesses"],
              actions=sha256(moves.tobytes()).hexdigest()))
        whole.append(moves)
    f=folder/(view+".npy")
    y=np.concatenate(whole)
    if not f.exists():
        def put(q):
            with q.open("xb") as stream:
                np.save(stream,y,allow_pickle=False)
        atomic(f,put)
    assert np.array_equal(np.load(f,allow_pickle=False),y)
    store(path,dict(setup=signature(cfg),view=view,rows=rows,actions=digest(f),seconds=time.monotonic()-t))
    print(cfg["family"],cfg["seed"],cfg["kind"],view,len(rows),flush=True)


def perform(actor,bank,folder,tag,prompt,case,content,carry=(None,None),mode="draft"):
    before=time.monotonic()
    old,cursor=carry
    scene0=Reading(bank,case,prompt,content,cursor=cursor)
    entry,path,start=open_tabs(actor,old,scene0)
    future=None
    record=dict(draws=0,exhausted=0,submitted=0,used=0,held=int(scene0.down),dropped=0,misses=scene0.missed,
                wrong=0,typed=0,retries=0,restart=0,fault=0,clean=0,after=0)
    if entry is not None:
        pieces,ticks=BOUNDS[mode]
        state,raw,record=write(actor,entry,scene0,ticks,tag,pieces-1)
        path=np.concatenate((path,raw))
        record["draws"]+=1
        record["clean"]=int(record["clean"] and scene0.send==scene0.text and state.opening and
                   not scene0.double and state.memory.retries==scene0.dropped)
        if record["clean"]:
            future=state,(scene0.x,scene0.y)
    assert len(path)==scene0.time
    record.update(way=start,double=scene0.double,seconds=time.monotonic()-before)
    save_turn(folder,tag,record,path,scene0.text)
    return future,scene0.text,digest(folder/(tag+".json"))


def sealed(folder,tag,cfg):
    p=folder/(tag+".json")
    if not p.exists():
        return False
    assert json.loads(p.read_bytes())["setup"]==signature(cfg)
    return True


def file_groups(actor,bank,folder,cfg):
    rows=list(displays())
    for i in range(16):
        base="exam"+str(i)
        if sealed(folder,base,cfg):
            continue
        parts={}
        for d in rows[i*9:i*9+9]:
            if cfg["portion"]=="erase" and d["view"]=="hidden":
                continue
            tag=base+"_"+str(d["role"])+d["view"]
            _,_,parts[tag]=perform(actor,bank,folder,tag,d["prompt"],encounter(i),d["body"],mode="file")
        store(folder/(base+".json"),dict(setup=signature(cfg),group=i,parts=parts))
        print(cfg["family"],cfg["seed"],cfg["kind"],cfg["portion"],i,flush=True)


def history(actor,bank,folder,cfg,language):
    long=cfg["portion"]=="long"
    for i in range(1 if long else 12):
        base="visit"+str(i)
        if sealed(folder,base,cfg):
            continue
        turns=[]
        parts={}
        live=None
        for k,d in enumerate([long_request()] if long else list(visits())[3*i:3*i+3]):
            tag=base+"_"+str(k)
            follow,msg,parts[tag]=perform(actor,bank,folder,tag,d["prompt"],scene(i+96,True),
                    "",mode="long" if long else "draft")
            turns.append((tag,d["prompt"],k))
            if k==0 and follow is not None:
                q=list(repeat())[i]
                lab=base+"_3"
                live,_,parts[lab]=perform(actor,bank,folder,lab,q["prompt"],scene(i+108,True),msg,follow)
                turns.append((lab,q["prompt"],3))
        link=None
        if live is not None:
            link=checkpoint(folder/(base+".pt"),live)
        # Independent reference is generated only after real simulated actions.
        checks={}
        prior=(None,initialize(cfg["seed"]))
        for tag,prompt,k in turns:
            if k==2:
                continue
            q=prior if k==3 else (None,initialize(cfg["seed"]))
            limit=BOUNDS["long" if long and not k else "draft"][0]
            next_pair,raw,meta=direct(language,q,prompt,limit)
            if k==0:
                prior=next_pair
            p=folder/(tag+".direct")
            if not p.is_file():
                atomic(p,lambda f:f.write_bytes(raw.encode("ascii")))
            assert p.read_bytes()==raw.encode("ascii")
            checks[tag]=dict(raw=meta,hash=digest(p))
        store(folder/(base+".json"),dict(setup=signature(cfg),group=i,parts=parts,check=checks,state=link))
        print(cfg["family"],cfg["seed"],cfg["kind"],"history",i,len(parts),flush=True)


def reexamine(actor,bank,folder,cfg):
    earlier=folder.with_name("v2bookplatevisit"+cfg["kind"]+cfg["family"]+str(cfg["seed"]))
    prior=json.loads((earlier/"settings.json").read_bytes())
    assert prior==dict(cfg,portion="visit")
    for i in range(12):
        base="read"+str(i)
        if sealed(folder,base,cfg):
            continue
        trial="visit"+str(i)
        link=json.loads((earlier/(trial+".json")).read_bytes())
        assert link["setup"]==signature(prior)
        parts={}
        if link["state"] is not None:
            restore_file=earlier/(trial+".pt")
            assert digest(restore_file)==link["state"]
            query=return_request(i)
            for view in VIEWS:
                n=(i+2)%12 if view=="other" else i
                body=(earlier/("visit"+str(n)+"_0.private")).read_bytes().decode("ascii")
                if view=="hidden":
                    body=""
                tag=base+"_"+view
                carry=restore_state(restore_file)
                _,_,parts[tag]=perform(actor,bank,folder,tag,query["prompt"],encounter(i+16),body,carry,"file")
        store(folder/(base+".json"),dict(setup=signature(cfg),group=i,parts=parts,source=link["state"]))
        print(cfg["family"],cfg["seed"],cfg["kind"],"review",i,len(parts),flush=True)


@torch.inference_mode()
def run(root,family,seed,kind,arm):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,bank,origin=restore(root,family,seed,kind,arm=="erase")
    folder=root/("v2bookplate"+arm+kind+family+str(seed))
    folder.mkdir(exist_ok=True)
    cfg=settings(family,seed,kind,arm,origin)
    path=folder/"settings.json"
    if path.exists():
        assert cfg==json.loads(path.read_bytes())
    else:
        store(path,cfg)
    if arm=="menu":
        for view in PANEL:
            menu(actor,bank,folder,cfg,view)
    elif arm in ("book","erase"):
        file_groups(actor,bank,folder,cfg)
    elif arm=="review":
        reexamine(actor,bank,folder,cfg)
    else:
        reader,port,_=prepared(root,family+str(seed),"bare")
        history(actor,bank,folder,cfg,(reader,port))
    done=folder/"complete.json"
    if not done.exists():
        store(done,dict(setup=signature(cfg),complete=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    cli.add_argument("kind",choices=KINDS)
    cli.add_argument("arm",choices=STAGES)
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.kind,a.arm)
