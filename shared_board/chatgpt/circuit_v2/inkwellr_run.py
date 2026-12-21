"""INKWELLR. Same desk and measurements as INKWELL. Change only access context."""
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
from inkwell_cell import train,RIDGE,GAIN,THRESHOLD
from inkwellr_cell import Mindful,adjust
import inkwell_run as base
from inkwell_run import perform,visit,save,replay_existing,digest_array
from notepad_desk import (Reading,scene,travel,replay_scene,trace,write,QUIET,MOTION,
                     picture,checkpoint,restore_state,fingerprint)
from marginalia_run import read,store,digest,signature,private
from ribbon_port import initialize

SEAL="5501e8426758a6a80ed3eab72b79741c0ceea4a011933507cb673cb5cff4855b"
EDITOR=6000
LIMIT=64
CODE=("inkwellr_cell","inkwellr_run","inkwell_cases","inkwell_cell","inkwell_run","marginalia_run","marginalia_cell",
      "bookplate_cell","bookplate_run","bookplate_world","bookplate_cases","notepad_desk",
      "notepad_cases","daybook_cell","doorway_cell","doorway_world","ribbon_cell",
      "ribbon_port","ribbon_screen","keyway_world","keyway_cell","keywayr_cell",
      "selfname_cases","autograph_cases","autograph_course","autograph_play")
PHASE=("pilot","all","restart")


def folder(h,a,i):
    return h/("v2inkwellr"+a+str(i))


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
    samples=[]
    parent=previous.folder(h,a,i)
    for name in previous.MODES:
        samples.extend(previous.collect(parent,h,a,i,name,read(parent/(name+".json"))))
    assert previous.course(parent,samples,i)==read(parent/"fit.json")
    slope=adjust(samples,coeff)
    cfg.update(blank_slope=slope,source_items=signature(samples),trace_size=3,new_coefficients=len(slope))
    actors=[Mindful(h,i,kind,writer,contact,coeff,slope,deny=k) for k in (False,True)]
    normal,disabled=actors
    assert normal.proof==disabled.proof and np.array_equal(normal.w,light)
    assert normal.proof["sight"]==amount["light"]
    cfg.update(practice=len(task.practice()),right=correct,confident=active,words=amount,
               hand=normal.proof,added=contact.numel(),pins=digest_array(contact.numpy()))
    return cfg,actors,tiles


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
