"""Frozen two-role delayed recall with optional causal interventions.

One policy generates all turns. Lab interventions always branch off a sealed
state. They cannot change the scored trajectory. The unknown words and
targets are never supplied by a replay buffer.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from book_stream import digest
from book_moor import Moor
from book_reply import load
from fireside_run import serialize,restore,check_record
from keel_cases import samples,stamp,DURATIONS
from keel_audit import FROZEN
import release


def query(reader,txt,previous):
    current=[([0] if previous is None else [])+[1,*reader.tokens(s),3,2] for s in txt]
    reader.decode=lambda ids:ids
    return reader.generate(current,previous,limit=64)


def intervene(state,mode):
    bank,lag=state[-1]
    if mode=="swap":
        # Pair the two rows that differ in which person was assigned.
        idx=torch.arange(len(bank),device=bank.device)^1
        change=bank.index_select(0,idx)
    elif mode=="dry":
        change=torch.zeros_like(bank)
    else:
        raise ValueError(mode)
    return state[:-1]+((change,lag),)


def assess(reader,restore_net):
    assert isinstance(reader.net,Moor)
    cases=list(samples("long"))
    n=len(cases)
    prompts=list(zip(*(z["prompt"] for z in cases),strict=True))
    questions=list(zip(*(z["questions"] for z in cases),strict=True))
    state=None
    answers=[]
    reports={}
    for i,line in enumerate(prompts):
        reply,state=query(reader,line,state)
        answers.append(reply)
        if i<2:
            continue
        level=DURATIONS[i-2]
        assert all(c["prompt"]==a["prompt"][:i+1] for c,a in zip(samples(level),cases,strict=True))
        encoded=serialize(state)
        restored=restore(encoded,restore_net.net.initial(n))
        report=dict(sha=sha256(encoded).hexdigest(),bytes=len(encoded),initial=check_record(restored,state))
        outputs={}
        for tag,net,bank in (("live",reader,state),("repeat",restore_net,restored),
                          ("swap",reader,intervene(state,"swap")),("dry",reader,intervene(state,"dry"))):
            trace=[]
            for line in questions:
                response,bank=query(net,line,bank)
                trace.append(response)
            if tag=="live":
                final=bank
            if tag=="repeat":
                report["after"]=check_record(final,bank)
                report["mismatch"]=sum(a!=b for side,repeat in zip(outputs["live"],trace,strict=True)
                                      for a,b in zip(side,repeat,strict=True))
            else:
                outputs[tag]=trace
        assert serialize(state)==encoded
        reports[level]=dict(proof=report,answers=outputs)
    return answers,reports


@torch.inference_mode()
def run(name):
    assert re.fullmatch("(?:skiff|hull|moor)(?:base|wide|large)[123]",name)
    assert stamp()==FROZEN
    torch.set_num_threads(1)
    src,=release.HOME.glob("v2workspace*/"+name+".f32")
    dest=src.with_name("keel_"+name+".json")
    if dest.exists():
        raise FileExistsError(name)
    start=time.monotonic()
    reader=load(release.HOME,src)
    rival=load(release.HOME,src)
    replies,panels=assess(reader,rival)
    data=dict(run=name,packet=FROZEN,weights=digest(src),slots=reader.net.slots,
              replies=replies,panels=panels,updates=0,device=False,seconds=time.monotonic()-start)
    temp=dest.with_suffix(".partial")
    with temp.open("x",encoding="utf8") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)
    if dest.exists():
        raise FileExistsError(name)
    temp.rename(dest)
    print(name,round(data["seconds"],3),len(panels),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("names",nargs="+")
    for name in cli.parse_args().names:
        run(name)
