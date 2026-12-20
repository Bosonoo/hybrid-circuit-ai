"""Numerical restart and novel requests at the 5M reference scale."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quarterss_train import restore_model,ROUTES
from quarters_run import (retain_private,stamp,replay_questions,replay,state_distance,
                          held,history,turn,decode_batch,LIMIT,digest,store,previous,exam,
                          source as large_files)


def source():
    return {**large_files(),**{k:digest(Path(__file__).with_name(k+".py")) for k in
                      ("quarterss_train","quarterss_run","book_control","book_residual")}}


def gather(reader,port):
    deck=list(held())
    answers={"live":[],"reset":[]}
    proof=sha256()
    contrast=0.
    for j in range(0,len(deck),12):
        block=deck[j:j+12]
        _,s=reader.advance([history(reader.codec,r) for r in block])
        for pair in s:
            for v in pair:
                contrast=max(contrast,float((v[::4]-v[3::4]).abs().max()))
        assert contrast<1.e-5
        before=stamp(s)
        clone=replay(s)
        assert state_distance(s,clone)==0 and stamp(clone)==before
        proof.update(before.encode())
        questions=[turn(reader.codec,d) for d in block]
        def ask(saved):
            start=reader.advance(questions,saved)
            return decode_batch(reader,start,port.mask,None,LIMIT,True)
        a,end=ask(s)
        b,again=ask(clone)
        assert a==b and state_distance(end,again)==0 and before==stamp(s)==stamp(clone)
        c,_=ask(reader.net.initial(len(block)))
        answers["live"].extend(a)
        answers["reset"].extend(c)
    return answers,dict(before=proof.hexdigest(),restart=True,repeated=len(deck),contrast=contrast)


@torch.inference_mode()
def run(root,k,seed,stage):
    adapt=stage=="tuned"
    reader,port,proof=restore_model(root,seed,k,adapt)
    route=stage+k
    folder=root/("v2quarterss"+route+str(seed))
    folder.mkdir(exist_ok=True)
    pooldoc=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    cfg=dict(arm=route,seed=seed,origin=proof,code=source(),test=exam(),pool=pooldoc["items"],
             limit=LIMIT,cpu=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    if not (folder/"main.json").is_file():
        t=time.monotonic()
        doc,meta=gather(reader,port)
        dt=time.monotonic()-t
        retain_private(folder,"main",cfg,doc,dt,meta)
        print(route,seed,"main",meta["repeated"],round(dt,2),flush=True)
    if not (folder/"questions.json").is_file():
        t=time.monotonic()
        res=replay_questions(reader,port,pooldoc["pool"])
        dt=time.monotonic()-t
        retain_private(folder,"questions",cfg,res,dt,dict(pool=pooldoc["items"],n=len(res)))
        print(route,seed,"earlier names and controls",len(res),round(dt,2),flush=True)
    if adapt:
        previous(root,folder,reader,k+str(seed),"bare",proof)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("k",choices=ROUTES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    cli.add_argument("stage",choices=("prior","tuned"))
    a=cli.parse_args()
    run(a.root,a.k,a.seed,a.stage)
