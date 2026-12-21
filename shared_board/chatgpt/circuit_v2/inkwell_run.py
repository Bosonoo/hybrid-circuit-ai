"""INKWELL. Repeat NOTEPAD with longer deliveries and a saved state after each real draft."""
from pathlib import Path
from hashlib import sha256
import argparse
import time
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkwell_cases as task
import marginalia_run as previous
from inkwell_cell import Ink,train,RIDGE,GAIN,THRESHOLD
from notepad_desk import (Reading,scene,travel,replay_scene,trace,write,QUIET,MOTION,
                     picture,checkpoint,restore_state,fingerprint)
from marginalia_run import read,store,digest,signature,private
from ribbon_port import initialize

SEAL="5501e8426758a6a80ed3eab72b79741c0ceea4a011933507cb673cb5cff4855b"
EDITOR=6000
LIMIT=64
CODE=("inkwell_cases","inkwell_cell","inkwell_run","marginalia_run","marginalia_cell",
      "bookplate_cell","bookplate_run","bookplate_world","bookplate_cases","notepad_desk",
      "notepad_cases","daybook_cell","doorway_cell","doorway_world","ribbon_cell",
      "ribbon_port","ribbon_screen","keyway_world","keyway_cell","keywayr_cell",
      "selfname_cases","autograph_cases","autograph_course","autograph_play")
PHASE=("pilot","all","restart")


def perform(actor,bank,record,part,carry,doc):
    old,cursor=carry if carry is not None else (None,None)
    world=Reading(bank,scene(record,part),record[part],doc,cursor=cursor)
    score,actions,prior,entry=travel(world,actor,old)
    ready=False
    after=prior
    private=doc
    if entry is not None:
        after,moves,delivery=write(actor,entry,world,EDITOR,part,LIMIT-1)
        actions=np.concatenate((actions,moves))
        delivery["draws"]+=1
        assert delivery["draws"]<=LIMIT
        ready=bool(delivery["clean"] and world.send==world.text and after.opening and
                   not world.double and after.memory.retries==world.dropped)
        if world.opened==0 and world.done:
            private=world.text
    else:
        delivery=dict(clean=0,submitted=0,used=0,draws=0,retries=0,restart=0,
                   withdrawn=0,after=0,exhausted=0,fault=0)
        ready=score["closed"]==1 and score["quiet"]==QUIET and not world.down
    assert len(actions)==world.time
    record0=dict(**score,typed=world.typed,applied=world.applied,misses=world.missed,
         submitted=int(world.done),dropped=world.dropped,wrong=world.wrong_field,
         early=world.early,double=world.double,down=int(world.down),ticks=len(actions),
         presses=world.attempts,total_raw=int((actions[:,2]>=.65).sum()),
         ink=len(world.text),complete=int(ready),review=fingerprint(after),
         end=picture(world.frame()),moved=trace(actions),
         output=sha256(world.text.encode("ascii")).hexdigest(),delivery=delivery)
    return ((after,(world.x,world.y)) if ready else None),private,world.text,actions,record0



def folder(h,a,i):
    return h/("v2inkwell"+a+str(i))


def spec(h,a,i):
    assert task.lock()==SEAL
    p=previous.folder(h,a,i)
    cfg=previous.design(h,a,i)
    assert read(p/"settings.json")==cfg
    fit=read(p/"fit.json")
    assert fit["inputs"]==[digest(p/(q+".json")) for q in previous.MODES]
    assert fit["settings"]==digest(p/"settings.json")
    assert read(p/"restart.json")["source"]==digest(p/"result.json")
    return dict(actor=a,seed=i,protocol=SEAL,model=cfg["model"],source=digest(p/"settings.json"),
        lessons=digest(p/"fit.json"),prior=digest(p/"restart.json"),coefficient=RIDGE,
        temperature=.8,gate=THRESHOLD,gain=GAIN,visits=list(task.VISITS),
        engine=str(torch.__version__),limits=[EDITOR,LIMIT,MOTION,QUIET],
        files={k:digest(Path(__file__).with_name(k+".py")) for k in CODE})


def construct(h,a,i):
    cfg=spec(h,a,i)
    writer,light,tiles,amount=previous.circuit(h,a,i,previous.design(h,a,i))
    contact,correct,active=train(writer.port,task.practice())
    coeff=read(previous.folder(h,a,i)/"fit.json")["weights"]["learned"]
    kind="gru" if a=="bareequalres" else "rc"
    actors=[Ink(h,i,kind,writer,contact,coeff,deny=k) for k in (False,True)]
    normal,disabled=actors
    assert normal.proof==disabled.proof and np.array_equal(normal.w,light)
    assert normal.proof["sight"]==amount["light"]
    cfg.update(practice=len(task.practice()),right=correct,confident=active,words=amount,
               hand=normal.proof,added=contact.numel(),pins=digest_array(contact.numpy()))
    return cfg,actors,tiles


def digest_array(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def stream(i,j,d):
    return task.SALT+31*i+107*j+3079*d


def visit(actors,tiles,row,out,prefix,carry,paper,part,condition):
    actor=actors[int(condition=="deny")]
    d=row["draw"]
    key=str(d)+"_"+part+"_"+condition
    start=None if carry is None else carry[1]
    if part=="intro":
        assert carry is None and not paper
        carry=(actor.birth()._replace(rng=initialize(stream(actor.seed,row["j"],d))),None)
    snapshot=fingerprint(carry[0])
    after,doc,body,actions,receipt=perform(actor,tiles,row,part,carry,paper)
    assert snapshot==receipt["before"]==fingerprint(carry[0])
    end,checked=replay_scene(tiles,row,part,start,paper,actions,receipt,body)
    assert doc==checked and (not after or after[1]==end)
    assert key not in out
    out[key]=dict(receipt=receipt,draw=d,part=part,condition=condition,
         cursor=start,doc=paper,text=body,stored=doc)
    prefix[key]=actions
    return after,doc


def save(p,record,motions,payload):
    # Never replace evidence. An interrupted write must match on replay.
    moves=p.with_suffix(".npz")
    path=p.with_suffix(".private")
    if not path.is_file():
        private(path,payload)
    assert read(path)==payload
    if not moves.is_file():
        with moves.open("xb") as f:
            np.savez_compressed(f,**motions)
    with np.load(moves,allow_pickle=False) as archive:
        assert set(archive.files)==set(motions)
        for k,v in motions.items():
            assert np.array_equal(archive[k],v)
    result=dict(**record,movement=digest(moves),text=digest(path))
    if not p.is_file():
        store(p,result)
    assert read(p)==result


def replay_existing(p,cfg):
    data=read(p)
    assert data["config"]==signature(cfg)
    assert data["movement"]==digest(p.with_suffix(".npz"))
    assert data["text"]==digest(p.with_suffix(".private"))
    return data


def pair(h,a,i,j,suite,restart=False):
    cfg,actors,tiles=suite
    p=folder(h,a,i)
    file=p/("pair"+str(j)+".json")
    if file.exists() and not restart:
        return replay_existing(file,cfg)
    if restart:
        assert file.exists()
        replay_existing(file,cfg)
    tape={}
    actions={}
    saved={}
    def keep(d,phase,carry):
        if carry is None:
            return
        key=phase+str(j)+"_"+str(d)
        path=p/(key+".pt")
        if restart:
            assert path.is_file()
        saved[key]=checkpoint(path,carry)
        if restart:
            for_resume[d,phase]=restore_state(path)
            assert fingerprint(for_resume[d,phase][0])==fingerprint(carry[0])
            assert for_resume[d,phase][1]==carry[1]
        else:
            for_resume[d,phase]=carry
    for_resume={}
    sheets={}
    for d in task.SAMPLES:
        req=task.row(j,d)
        first,sheets[d]=visit(actors,tiles,req,tape,actions,None,"","intro","own")
        keep(d,"start",first)
    for d in task.SAMPLES:
        if (d,"start") not in for_resume:
            continue
        req=task.row(j,d)
        start=for_resume[d,"start"]
        visit(actors,tiles,req,tape,actions,start,sheets[d],"quiet","own")
        later,page=visit(actors,tiles,req,tape,actions,start,sheets[d],"check","own")
        keep(d,"aside",later)
        for k,phase,doc in (("write","start",sheets[d]),("read","aside",page)):
            if (d,phase) not in for_resume:
                continue
            for arm in task.BRANCH:
                view={"own":doc,"deny":doc,"blank":"","swap":sheets[1-d]}[arm]
                key=str(d)+"_"+k+"_own"
                if arm!="own" and tape[key]["receipt"]["first"]!=3:
                    # Identical policy inputs up to the first decision. A screen
                    # that never opened is invisible. Recheck every applied move.
                    original=tape[key]
                    twin=str(d)+"_"+k+"_"+arm
                    moves=actions[key]
                    _,content=replay_scene(tiles,req,k,original["cursor"],view,moves,
                                           original["receipt"],original["text"])
                    tape[twin]=dict(original,condition=arm,doc=view,stored=content,shared=key)
                    actions[twin]=moves
                else:
                    visit(actors,tiles,req,tape,actions,for_resume[d,phase],view,k,arm)
                    if arm!="own":
                        alt=str(d)+"_"+k+"_"+arm
                        t=tape[alt]["receipt"]
                        assert t["before"]==tape[key]["receipt"]["before"]
                        assert t["visible"]==tape[key]["receipt"]["visible"]
                        if arm=="deny":
                            assert not t["page_calls"] and t["first"]!=3
                        elif t["appeared"]>=0:
                            assert t["appeared"]==tape[key]["receipt"]["appeared"]
                            u=t["appeared"]
                            assert np.array_equal(actions[alt][:u],actions[key][:u])
    batch=dict(config=signature(cfg),j=j,checkpoints=saved,
               segments={k:z["receipt"] for k,z in tape.items()})
    # Canonicalise cursor coordinates before the private round trip.
    for v in tape.values():
        if v["cursor"] is not None:
            v["cursor"]=[float(n) for n in v["cursor"]]
    save(file,batch,actions,tape)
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
    print(a,i,phase,cfg["practice"],cfg["right"],cfg["confident"],cfg["added"],flush=True)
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
