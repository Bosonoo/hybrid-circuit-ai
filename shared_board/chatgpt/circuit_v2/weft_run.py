"""Owner-turn memory tests. No expected word enters the reply."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest
from quarters_run import (stamp,replay,replay_questions,retain_private,state_distance,
                          decode_batch,previous,exam)
from weft_train import restore_model,FAMILIES
from weft_cell import TYPES,LIMIT,WORDS
from tidemark_cases import material,prefix,LIMIT as LENGTH


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("weft_run","weft_train","weft_cell","tidemark_cases","quarters_cases","quarters_run",
             "galley_run","freshink_run","spindle_old","rollcall_cases","satchel_run","refrain_run",
             "carry_run","galley_measure","typecase_cell","book_reply")}


def clear(state):
    hot,bank,read,who,age=state[-1]
    return state[:-1]+((hot,torch.zeros_like(bank),read,who,age),)


def answer(reader,port,s):
    x=torch.full((12,1),2,dtype=torch.long)
    head,t=reader.net(x,s)
    return decode_batch(reader,(head[:,0],t),port.mask,None,LENGTH,True)


def gather(reader,port,rows,extra):
    output={"live":[]}
    if extra:
        output["erased"]=[]
    proof=sha256()
    core=sha256()
    activity=[]
    repeated=0
    for j in range(0,len(rows),12):
        block=rows[j:j+12]
        seq=[prefix(reader.codec,r) for r in block]
        _,s=reader.advance(seq)
        before=stamp(s)
        proof.update(before.encode())
        core.update(stamp(s[:-1]).encode())
        hot,bank,read,who,age=s[-1]
        assert not who.any() and not age.any() and not hot.any()
        assert torch.isfinite(bank).all() and bank.abs().max()<=1.00001
        contact,index=read[:,:WORDS].max(1)
        for i in range(12):
            activity.append(dict(fired=int(contact[i]>=LIMIT),prob=float(contact[i]),
                            route=int(index[i]),idle=float(read[i,-1]),
                            magnitude=float(bank[i].abs().mean())))
        a,end=answer(reader,port,s)
        output["live"].extend(a)
        if extra:
            clone=replay(s)
            assert state_distance(s,clone)==0 and stamp(clone)==before
            b,again=answer(reader,port,clone)
            assert a==b and state_distance(end,again)==0 and before==stamp(s)==stamp(clone)
            c,_=answer(reader,port,clear(s))
            output["erased"].extend(c)
            repeated+=12
    return output,dict(before=proof.hexdigest(),underlying=core.hexdigest(),
                       repeated=repeated,contact=activity,n=len(rows))


@torch.inference_mode()
def run(root,family,seed,k,portion):
    reader,port,proof=restore_model(root,family,seed,k)
    folder=root/("v2weft"+k+family+str(seed))
    folder.mkdir(exist_ok=True)
    d,key=material(root)
    pooldoc=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    cfg=dict(arm=k,seed=seed,family=family,origin=proof,code=source(),test=exam(),extra=key,
             pool=pooldoc["items"],limit=LENGTH,cpu=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    jobs=[("main","corrections"),("draft","unfinished")]
    if k in ("settle","paired"):
        jobs.append(("cut","corrections"))
    if portion!="previous":
        for site,name in jobs:
            if (folder/(site+".json")).exists():
                continue
            reader.net.binder.cut=site=="cut"
            t=time.monotonic()
            doc,meta=gather(reader,port,d[name],site=="main")
            dt=time.monotonic()-t
            retain_private(folder,site,cfg,doc,dt,meta)
            print(family,seed,k,site,meta["n"],sum(v["fired"] for v in meta["contact"]),round(dt,2),flush=True)
        reader.net.binder.cut=False
    if portion=="main":
        return
    if not (folder/"questions.json").exists():
        t=time.monotonic()
        q=replay_questions(reader,port,pooldoc["pool"])
        dt=time.monotonic()-t
        retain_private(folder,"questions",cfg,q,dt,dict(pool=pooldoc["items"],n=len(q)))
        print(family,seed,k,"questions",len(q),round(dt,2),flush=True)
    previous(root,folder,reader,family+str(seed),"bare",proof)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    cli.add_argument("k",choices=TYPES)
    cli.add_argument("--portion",choices=("main","previous","all"),default="all")
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.k,a.portion)
