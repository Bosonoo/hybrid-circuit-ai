"""FAINTINK. Reuse only the real saved beginnings of INVITER and keep all other state."""
from pathlib import Path
import argparse
import sys
import time

import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from faintink_cases import deck,case,schedule,STATES,INTERVENTIONS,FIRST,VARIANT,SIZE,RECHECK
from inviter_run import (prepare,actors,settings,question,s,digest,read,sig,save,segment,
                         assigned,split_again)
from inviter_fit import folder as original
from notepad_cell import split,wrap
from hesitate_cell import sense,CHARGES,FIELD
from invite_cell import Lights,LENGTH
from coda_scores import correct,quiet
from lookback_scores import evidence

LOCK="06eb97385d1142fc6594d340ddcb5c267255556dc5bbdd12dd20c3cceddf3de4"


def folder(root,a,i):
    return root/("v2faintink"+a+str(i))


def inputs(root,a,i):
    p=original(root,a,i)
    base=p/"test"
    assert read(base/"settings.json")==settings(p)
    archive=read(base/"result.json")
    assert archive["setting"]==sig(settings(p))
    assert len(archive["records"][VARIANT]["starts"])==SIZE
    assert len(archive["records"][VARIANT]["trials"])==SIZE
    return dict(arm=a,seed=i,variant=VARIANT,tests=LOCK,parent=digest(base/"result.json"),
        checkpoint=digest(p/"result.json"),cutoff=s.THRESHOLD,
        program={k:digest(Path(__file__).with_name(k+".py")) for k in
             ("faintink_run","faintink_cases","consult_run","lookback_run","hesitate_cell",
              "inviter_run","inviter_fit","inviter_cell","relevance_run","notepad_run")})


def bank(x):
    return split(x[0].language[:-1])[1].bank


def alter(before,twin,kind):
    assert kind in STATES
    h=before[0].language
    base,m=split(h[:-1])
    b=m.bank
    assert b.shape==(1,32,192)
    if kind=="original":
        return before
    if kind in ("blend","exchange"):
        if twin is None:
            return None
        c=bank(twin)
        v=c.clone() if kind=="exchange" else (b+c)*.5
    else:
        v=b*dict(sham=1.,half=.5,quarter=.25,erase=0.)[kind]
    assert torch.isfinite(v).all()
    combined=wrap(base,m._replace(bank=v))+h[-1:]
    assert combined[-1] is h[-1]
    return before[0]._replace(language=combined),before[1]


def retrieve(root,actor,atlas,items,config):
    opt=read(root/"settings.json")
    stamp=dict(parent=sig(opt),variant=VARIANT)
    dest=root/VARIANT
    assert read(dest/"settings.json")==stamp
    note=read(root/"result.json")["records"][VARIANT]
    seen=[]
    for j,r in enumerate(items):
        name="open%02d"%j
        p=dest/(name+".json")
        assert digest(p)==note["starts"][j]
        x=read(p)
        evidence(dest,name,x)
        at,text,key=s.start(dest,actor,atlas,r,stamp)
        assert key==note["starts"][j]
        y=dest/("trial%02d.json"%j)
        assert digest(y)==note["trials"][j]
        record=read(y)
        assert record["setting"]==sig([stamp,key,j,assigned(j)])
        ok=quiet(x["entries"]["intro"])*correct(x["entries"],"write",r["origin"])
        assert record["opened"]==ok and (not ok or (at and text==r["origin"]))
        seen.append((at,text,key,ok,record.get("previews",{}).get("reply"+str(FIRST))))
    assert config["parent"]==digest(root/"result.json")
    return seen


def swap_information(net,pair,donor):
    # Recompute both places the nine statistics can enter. No change to
    # the putative answer, original context or strength of the other input.
    raw,signal=pair
    proposed,_,ready=net.compass(signal._replace(statistics=donor.statistics))
    x=signal.context
    tags=torch.cat((x[:,FIELD:FIELD+2*CHARGES],x[:,-2:]),1)
    ids=list(net.port.encode(raw))
    assert ids and len(ids)<=LENGTH
    terms=torch.zeros(1,LENGTH,dtype=torch.long)
    terms[0,:len(ids)]=torch.tensor(ids,dtype=torch.long)
    tied,scope,_=net.invitation(Lights(proposed,tags,terms))
    return split_again(tied,scope,ready)[0]


def before_move(actor,atlas,r,x,text,origin):
    about=question(actor,atlas,r,x,text,origin,True)
    if about["first"]<0:
        return about,None
    sim=s.Reading(atlas,s.scene(r,"check"),r["check"],text,cursor=x[1])
    raw=s.line(actor.w,sim.frame(),68)
    z,_=sense(actor.net,raw,x[0].language,False)
    block=raw,z
    assert swap_information(actor.net,block,z).tolist()==about["route"]
    return about,block


def fork(actor,atlas,main,alt,q,origin):
    r=case(q)
    live,text=main[:2]
    before=s.fingerprint(live[0])
    data,signals={},{}
    for k in STATES:
        at=alter(live,alt[0],k)
        if at is None:
            continue
        obs,info=before_move(actor,atlas,r,at,text,origin)
        norm=float(bank(at).norm())
        if k=="sham":
            assert data["original"]==dict(**obs,norm=norm)
        if q==0 and k=="original":
            assert main[-1]==obs
        data[k]=dict(**obs,norm=norm)
        assert data[k]["image"]==data["original"]["image"]
        if info is not None:
            signals[k]=info
    for k,block in signals.items():
        data[k]["use_original"]=swap_information(actor.net,block,signals["original"][1]).tolist()
        data[k]["send_to_original"]=swap_information(actor.net,signals["original"],block[1]).tolist()
    assert s.fingerprint(live[0])==before
    return data


def actions(actor,atlas,main,other,q,shots,denial=True):
    at,doc=main[:2]
    original=s.fingerprint(at[0])
    steps={}
    for k in INTERVENTIONS:
        x=alter(at,None,k)
        s.timing(steps,k,actor,atlas,case(q),x,doc,other[1])
        a,motion,_=steps[k]
        proposal=shots[k]
        assert a["initial"]==proposal["route"] and a["first"]==proposal["first"]
        assert a["visible"]==proposal["image"] and a["before"]==proposal["state"]
        if a["page_calls"]:
            n=a["appeared"]
            assert n>=0
            for style in ("_twin","_empty"):
                b,tape,_=steps[k+style]
                assert b["initial"]==a["initial"] and b["first"]==a["first"]
                assert b["visible"]==a["visible"] and b["appeared"]==n
                assert np.array_equal(motion[:n],tape[:n])
    if denial:
        segment(steps,actor,atlas,case(q,True),"denial","check",s.replay(alter(at,None,"erase")),doc)
    assert s.fingerprint(at[0])==original
    return steps


def visit(out,actor,atlas,config,seen,items,j,q,verify=False):
    valid,other=seen[j],seen[j^1]
    stem="v%02d_%d"%(j,q)
    target=out/(stem+".json")
    stamp=sig([config,valid[2],other[2],j,q])
    if not target.exists() and not verify:
        now=time.monotonic()
        shots=steps={}
        if valid[0] is not None:
            shots=fork(actor,atlas,valid,other,q,items[j]["origin"])
            if q in schedule(j):
                steps=actions(actor,atlas,valid,other,q,shots)
        logs=s.record(out,stem,steps) if steps else dict(entries={})
        save(target,dict(setup=stamp,j=j,q=q,opened=valid[3],partner=other[3],
             probes=shots,seconds=time.monotonic()-now,**logs))
    packet=read(target)
    assert packet["setup"]==stamp
    if packet["entries"]:
        sent=evidence(out,stem,packet)
        if verify and j in RECHECK:
            trial=actions(actor,atlas,valid,other,q,packet["probes"],False)
            assert set(trial)==set(packet["entries"])-{"denial"}
            with np.load(out/(stem+".npz"),allow_pickle=False) as z:
                for k,(m,tape,reply) in trial.items():
                    assert np.array_equal(tape,z[k]) and m==packet["entries"][k] and sent[k]==reply
    return digest(target)


@torch.inference_mode()
def run(root,arm,seed,verify=False):
    items,stamp=deck()
    assert stamp==LOCK
    opts=inputs(root,arm,seed)
    p,prior,atlas,_,examples,cfg=prepare(root,arm,seed)
    assert examples==items
    writer=actors(p,prior,cfg)[VARIANT]
    dest=folder(root,arm,seed)
    dest.mkdir(exist_ok=True)
    meta=dest/"settings.json"
    if verify:
        assert read(meta)==opts
    else:
        save(meta,opts)
    seen=retrieve(p/"test",writer,atlas,items,opts)
    sealed=[]
    for j in range(SIZE):
        for q in range(3):
            sealed.append(visit(dest,writer,atlas,opts,seen,items,j,q,verify))
        if j%4==3:
            print(arm,seed,j+1,"restart" if verify else "observed",flush=True)
    receipt=dict(settings=sig(opts),records=sealed)
    if verify:
        assert read(dest/"result.json")==receipt
        save(dest/"restart.json",dict(finished=sig(receipt),j=list(RECHECK)))
    else:
        save(dest/"result.json",receipt)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=s.MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    run(**vars(cli.parse_args()))
