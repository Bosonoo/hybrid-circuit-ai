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
from weftr_train import restore_model,FAMILIES
from weft_cell import TYPES,LIMIT,WORDS
from tidemark_cases import material,prefix,LIMIT as LENGTH


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("weftr_run","weftr_exam","weftr_train","weft_run","weft_train","weft_cell","tidemark_cases","quarters_cases","quarters_run",
             "galley_run","freshink_run","spindle_old","rollcall_cases","satchel_run","refrain_run",
             "carry_run","galley_measure","typecase_cell","book_reply")}


from weft_run import gather
from weft_train import restore_model as unvaried
from weftr_exam import audit,held


@torch.inference_mode()
def additional(root,family,seed,k,group):
    reader,port,proof=(unvaried if group=="original" else restore_model)(root,family,seed,k)
    folder=root/("v2weftrnew"+group+k+family+str(seed))
    folder.mkdir(exist_ok=True)
    cfg=dict(arm=k,seed=seed,family=family,origin=proof,code=source(),test=audit(),group=group,
             limit=LENGTH,cpu=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    if not (folder/"test.json").is_file():
        t=time.monotonic()
        doc,meta=gather(reader,port,list(held()),False)
        dt=time.monotonic()-t
        retain_private(folder,"test",cfg,doc,dt,meta)
        print(group,family,seed,k,meta["n"],sum(v["fired"] for v in meta["contact"]),round(dt,2),flush=True)


@torch.inference_mode()
def run(root,family,seed,k,portion):
    if portion in ("all","original","revised"):
        for group in ("original","revised"):
            if portion in ("all",group):
                additional(root,family,seed,k,group)
        if portion!="all":
            return
    reader,port,proof=restore_model(root,family,seed,k)
    folder=root/("v2weftr"+k+family+str(seed))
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
    cli.add_argument("--portion",choices=("main","previous","all","original","revised"),default="all")
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.k,a.portion)
