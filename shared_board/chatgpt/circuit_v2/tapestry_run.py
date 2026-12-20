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
from tapestry_train import restore_model,FAMILIES
from weft_cell import TYPES,LIMIT,WORDS
from tidemark_cases import material,prefix,LIMIT as LENGTH


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("tapestry_run","tapestry_train","tapestry_cases","weftr_exam","weftr_train","weft_run","weft_train","weft_cell","tidemark_cases","quarters_cases","quarters_run",
             "galley_run","freshink_run","spindle_old","rollcall_cases","satchel_run","refrain_run",
             "carry_run","galley_measure","typecase_cell","book_reply")}


from weft_run import gather
from weftr_exam import audit,held
from tapestry_cases import seal,held as rotations


@torch.inference_mode()
def run(root,family,seed,k,portion):
    reader,port,proof=restore_model(root,family,seed,k)
    folder=root/("v2tapestry"+k+family+str(seed))
    folder.mkdir(exist_ok=True)
    d,key=material(root)
    pooldoc=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    cfg=dict(arm=k,seed=seed,family=family,origin=proof,code=source(),test=exam(),extra=key,novel=audit(),rotated=seal(),
             pool=pooldoc["items"],limit=LENGTH,cpu=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    jobs=[("main","corrections"),("draft","unfinished")]
    if k in ("settle","paired"):
        jobs.append(("cut","corrections"))
    if portion in ("main","all"):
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
    if portion in ("words","all"):
        for panel,examples in (("novel",held),("rotated",rotations)):
            if (folder/(panel+".json")).is_file():
                continue
            reader.net.binder.cut=False
            t=time.monotonic()
            doc,meta=gather(reader,port,list(examples()),True)
            dt=time.monotonic()-t
            retain_private(folder,panel,cfg,doc,dt,meta)
            print(family,seed,k,panel,meta["n"],sum(v["fired"] for v in meta["contact"]),round(dt,2),flush=True)
    if portion in ("words","main"):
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
    cli.add_argument("--portion",choices=("main","previous","all","words"),default="all")
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.k,a.portion)
