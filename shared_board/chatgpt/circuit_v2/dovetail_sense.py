"""Generate immutable optical input currents from marked renderings, before a fit."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import time
import torch
import numpy as np

from book_train import signature,digest,store
from doorway_train import assembly,source as menu_source,digest_array
from doorway_world import Menu
from doorway_cell import WIDTH
from galley_run import codes
from dovetail_cases import SALT,WORDS,deck,lock,EPISODES,SINGLE
from dovetail_cell import sight,spectral,SITES,FEATURE,C

LOCK="509a7fb075c8ecfa4756a075b8084773a2036fceccff88eaf5cd6aa6896a87e2"
THREADS=1
GROUP=16


def runner(root,f,i):
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    assert WORDS==SITES and lock()==LOCK
    return assembly(root,f,i,"live",torch.zeros(3,WIDTH+1))


def sources():
    keys=("dovetail_cases","dovetail_cell","dovetail_sense","turnabout_cases","quarto_cases")
    return {**menu_source(),**{k:digest(Path(__file__).with_name(k+".py")) for k in keys}}


def geometry(panel,position,index):
    # No task label, name or action target is used for rendering.
    group=("course",*EPISODES,*SINGLE).index(panel)
    if panel=="course":
        if position<1152:
            group_pos=position//6
        elif position<2688:
            group_pos=192+(position-1152)//3
        elif position<2880:
            group_pos=704+(position-2688)//2
        else:
            group_pos=800+position-2880
    else:
        stride=6 if panel in EPISODES else {"menu":3,"opposed":2,"copy":1,"writer":4}[panel]
        group_pos=position//stride
    value=SALT+10000019*(1+group)+101*(group_pos+1)+7*index
    return dict(scene=value,label="open",face=(value//7)%2,delay=16*((value//17)%2),
                drop=True,scatter=True,cancel=False,phrase=".")


def world(bank,panel,rows,n,j):
    return Menu(bank,geometry(panel,n,j),rows[n]["texts"][j])


def pack(actor,bank,panel,rows,ix,check=False):
    seq=[]
    lengths=[]
    cues=[]
    frames=sha256()
    for n in ix:
        x=[0]
        plan=[]
        for j,text in enumerate(rows[n]["texts"]):
            desk=world(bank,panel,rows,n,j)
            px=desk.frame()
            field=sight(actor.w,px,actor.port)
            if field is None:
                raise ValueError("unreadable owner line")
            # This examiner must stop on a mismatch. It cannot repair an observation.
            assert field.ids==actor.port.encode(codes(text)),(panel,n,j)
            if check:
                desk.case.update(phrase="hidden",grade=901)
                desk.wish="unrelated"
                assert np.array_equal(px,desk.frame())
            frames.update(px[60:101,60:710].tobytes())
            x.append(1)
            plan.append((len(x),field))
            x.extend(field.ids)
            x.append(3)
        seq.append(x)
        cues.append(plan)
        lengths.append(len(x))
    width=max(lengths)
    lines=max(len(rows[n]["texts"]) for n in ix)
    tokens=torch.tensor([[0]*(width-len(x))+x for x in seq])
    voice,_=spectral(actor.net,tokens,actor.net.initial(len(ix)))
    data=voice.new_zeros(len(ix),lines,SITES,FEATURE)
    for j,steps in enumerate(cues):
        for t,(start,f) in enumerate(steps):
            at=t+lines-len(steps)
            n=len(f.ends)
            data[j,at,:n,:2*C]=voice[j,width-lengths[j]+start+f.ends]
            data[j,at,:n,2*C:]=torch.from_numpy(f.labels)
    return data,frames.hexdigest(),sum(lengths)


@torch.no_grad()
def stimuli(actor,bank,panel,rows):
    depth=max(len(r["texts"]) for r in rows)
    x=torch.zeros(len(rows),depth,SITES,FEATURE)
    scan=[]
    total=0
    for j in range(0,len(rows),GROUP):
        ix=range(j,min(len(rows),j+GROUP))
        u,proof,length=pack(actor,bank,panel,rows,ix,j==0)
        x[j:j+len(ix),-u.shape[1]:]=u
        scan.append(proof)
        total+=length
    assert torch.isfinite(x).all()
    seen=x[...,2*C:].sum((-2,-1))>0
    assert seen.sum(-1).tolist()==[len(v["texts"]) for v in rows]
    # Compare to exposure one history at a time with no padding.
    peak=0.
    for j in sorted({0,len(rows)//3,len(rows)//2,len(rows)-1}):
        solo,_,_=pack(actor,bank,panel,rows,[j])
        peak=max(peak,float((solo-x[j:j+1,-solo.shape[1]:]).abs().max()))
    assert peak<5.e-4,peak
    return x,dict(panel=panel,n=len(rows),messages=int(seen.sum()),data=digest_array(x),
                  views=signature(scan),contacts=total,maximum=peak)


def targets(rows):
    # Loss and evaluator only. No returned value enters a sensor.
    tasks=torch.tensor([v["task"] for v in rows])
    gold=torch.full((len(rows),7),26,dtype=torch.long)
    for j,r in enumerate(rows):
        word=r["answer"]
        if word:
            assert word.isalpha() and word.islower() and len(word)<=6
            gold[j,:len(word)]=torch.tensor([ord(v)-97 for v in word])
    return tasks,gold
