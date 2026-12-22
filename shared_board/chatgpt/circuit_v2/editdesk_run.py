"""EDITDESK. Use the exact CARRYONR actor, opening sheets and saved electrical state."""
from pathlib import Path
import argparse
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import editdesk_cases as task
import carryonr_run as src
from carryonr_run import (trial,key,visit,signature,digest,store,read,save,restore_state,
       replay_existing,checkpoint,fingerprint,PHASE,replay_scene)
SEAL="d7358cf4999a2a87f5822f24147106465d75157846d5b59f6e59dc71687eda82"
CODE=(*src.CODE,"editdesk_cases","editdesk_run","editdesk_measure")


def folder(h,a,i):
    return h/("v2editdesk"+a+str(i))


def spec(h,a,i,get=read):
    assert task.lock()==SEAL
    p=src.folder(h,a,i)
    first=get(p/"settings.json")
    assert first==src.spec(h,a,i,get)
    docs=[digest(p/("pair"+str(j)+".json")) for j in task.VISITS]
    for k,name in enumerate(("result","restart")):
        assert get(p/(name+".json"))==dict(config=digest(p/"settings.json"),checks=docs,restored=k)
    return dict(actor=a,seed=i,protocol=SEAL,source=digest(p/"restart.json"),earlier=signature(first),
       starts=docs,limits=first["limits"],engine=str(torch.__version__),hand=first["hand"],
       files={k:digest(Path(__file__).with_name(k+".py")) for k in CODE})


def construct(h,a,i):
    cfg=spec(h,a,i)
    first,actors,tiles=src.construct(h,a,i)
    assert signature(first)==cfg["earlier"]
    return cfg,actors,tiles


def label(event,mode="own"):
    return event+"_"+mode


def interactions(j,d,actors,tiles,first,openings,event,record):
    """Order all ordinary actions before considering a scored alternative."""
    req=task.row(j,d,event)
    tape={}
    moves={}
    paper=openings[d]
    checked,page=visit(actors,tiles,req,tape,moves,first,paper,"check","own")
    assert tape[key(d,"check")]["receipt"]["before"]==fingerprint(first[0])
    if checked is not None:
        state=record(event+str(j)+"_"+str(d),checked)
        answer,now=visit(actors,tiles,req,tape,moves,state,page,"read","own")
        primary=key(d,"read")
        model=tape[primary]
        if answer is not None:
            follow,document=visit(actors,tiles,req,tape,moves,answer,now,"write","own")
            if follow is not None:
                visit(actors,tiles,req,tape,moves,follow,document,"quiet","own")
        assert fingerprint(state[0])==model["receipt"]["before"]
        # Controls never rejoin the ordinary trajectory. The visible page can
        # change only once Files is opened. Replay redundant arms only after
        # checking that the entire observable consequence remains identical.
        proposed=model["receipt"]["first"]
        for mode in task.BRANCH:
            if mode=="own":
                continue
            view={"deny":page,"blank":"","swap":openings[1-d],"forced":page}[mode]
            k=key(d,"read",mode)
            if ((mode in ("deny","blank","swap") and proposed!=3)
                or (mode=="forced" and proposed in (2,3))):
                _,sheet=replay_scene(tiles,req,"read",model["cursor"],view,moves[primary],
                                     model["receipt"],model["text"])
                tape[k]=dict(model,condition=mode,doc=view,stored=sheet,reused=1)
                moves[k]=moves[primary]
            else:
                visit(actors,tiles,req,tape,moves,state,view,"read",mode)
            x=tape[k]["receipt"]
            b=model["receipt"]
            assert (x["before"],x["visible"])==(b["before"],b["visible"])
            if mode=="deny":
                assert x["first"]!=3 and not x["page_calls"]
            if mode in ("blank","swap"):
                n=x["appeared"]
                assert n==b["appeared"]
                assert np.array_equal(moves[k][:n if n>=0 else None],
                                      moves[primary][:n if n>=0 else None])
    return tape,moves


def pair(h,a,i,j,suite,restart=False):
    cfg,actors,tiles=suite
    p=folder(h,a,i)
    file=p/("pair"+str(j)+".json")
    if file.exists():
        prior=replay_existing(file,cfg)
        if not restart:
            return prior
    else:
        assert not restart
    q=src.folder(h,a,i)
    evidence,baseline=trial.extract(h,a,i,j,read(q/"settings.json"),read,src)
    papers=[baseline[key(d,"intro")]["stored"] for d in task.SAMPLES]
    saved={}
    def record(k,live):
        dest=p/(k+".pt")
        if restart:
            assert dest.is_file()
        saved[k]=checkpoint(dest,live)
        new=restore_state(dest) if restart else live
        assert fingerprint(new[0])==fingerprint(live[0]) and new[1]==live[1]
        return new
    tape={}
    moves={}
    for d in task.SAMPLES:
        name="start"+str(j)+"_"+str(d)
        init=baseline[key(d,"intro")]["receipt"]
        assert (name in evidence["checkpoints"])==bool(init["complete"])
        if not init["complete"]:
            continue
        for order in (reversed(task.EVENTS) if restart else task.EVENTS):
            state=restore_state(q/(name+".pt"))
            assert fingerprint(state[0])==init["review"]
            t,u=interactions(j,d,actors,tiles,state,papers,order,record)
            for k,x in t.items():
                tag=label(order,x["condition"])
                ident=key(d,x["part"],tag)
                assert ident not in tape
                tape[ident]=dict(x,condition=tag,cursor=list(map(float,x["cursor"])))
                moves[ident]=u[k]
    if restart:
        assert set(tape)==set(prior["segments"])
        tape={k:tape[k] for k in prior["segments"]}
    batch=dict(config=signature(cfg),j=j,checkpoints=saved,earlier=digest(q/file.name),
               segments={k:z["receipt"] for k,z in tape.items()})
    save(file,batch,moves,tape)
    return replay_existing(file,cfg)


@torch.inference_mode()
def run(h,a,i,phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.monotonic()
    suite=construct(h,a,i)
    cfg=suite[0]
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    meta=p/"settings.json"
    if not meta.exists() and phase!="restart":
        store(meta,cfg)
    assert cfg==read(meta)
    print(a,i,phase,cfg["protocol"],flush=True)
    seen=[]
    for j in task.VISITS:
        data=pair(h,a,i,j,suite,phase=="restart")
        jumps=list(data["segments"].values())
        print(j,len(jumps),sum(x["ticks"] for x in jumps),
              sum(x["complete"] for x in jumps),round(time.monotonic()-t,2),flush=True)
        seen.append(digest(p/("pair"+str(j)+".json")))
        if phase=="pilot":
            return
    done=p/("restart.json" if phase=="restart" else "result.json")
    complete=dict(config=digest(meta),checks=seen,restored=int(phase=="restart"))
    if not done.exists():
        store(done,complete)
    assert read(done)==complete


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=task.ACTORS)
    cli.add_argument("i",type=int,choices=task.SEEDS)
    cli.add_argument("phase",choices=PHASE)
    run(**vars(cli.parse_args()))
