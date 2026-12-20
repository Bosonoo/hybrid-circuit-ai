"""NOTEPAD. Teacher-only rendering and the frozen lexical practice tape."""
from pathlib import Path
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from wholeword_course import proof,open_body
from wholeword_cases import MODELS
from wholeword_train import read,raw_weights,digest
from notepad_cell import (DeskRegion,Desk,CurrentDesk,trigger,assemble,pack,contacts,STEPS,FEATURE)
from notepad_cases import (layout,sig,LESSONS,ARMS,HISTORY,SEED,freeze)
from galley_run import codes
from bookplate_world import Reading
from bookplate_cell import read_page
from keyway_cell import line
from keyway_world import atlas
from book_train import setup

SEAL="35b95b863d11aacb6f1cdade18764dd8db459032fe8950ee368501c6d802ad84"
PACK=16


def directory(root,arm,i):
    return root/("v2notepad"+arm+str(i))


def verified():
    tests,practice,stamp=freeze()
    assert sig(stamp)==SEAL
    return tests,practice,stamp


def assemble_model(root,arm,i):
    reader,port,body=open_body(root,arm,i)
    setup("cpu",SEED+i)
    net=CurrentDesk(reader.net,DeskRegion(),port)
    motor="gru" if arm=="bareequalres" else "rc"
    actor=Desk(root,i,motor,net,port)
    bank,font=atlas(root)
    assert raw_weights(reader.net)==body["sha256"]
    return actor,bank,dict(parent=body,font=font,hand=actor.proof)


def visible(actor,atlas0,case,message,paper):
    # Demonstrate only during preparation. A fresh scene substitutes
    # the teacher's press for a button chosen by the learner.
    demo=Reading(atlas0,case,"Look at the file." if paper else message,message if paper else "")
    if paper:
        demo.x,demo.y=demo.tiles[demo.labels.index(2)]
        demo.step(np.array([0.,0.,1.]))
        demo.step(np.zeros(3))
        assert demo.viewing and not demo.down and demo.choices==[2]
        array=read_page(actor.w,demo.frame())
    else:
        array=line(actor.w,demo.frame(),68)
    assert array is not None and np.array_equal(array,codes(message))
    return array


def tape(actor,bank,history,i):
    symbols=[0]
    lines=[]
    truth=[]
    last=0
    for j,(msg,action,answer,paper) in enumerate(history):
        raw=visible(actor,bank,layout(SEED,i,j),msg,paper)
        present,features=trigger(actor.port,raw,paper)
        lines.append((len(symbols),features,paper,not len(raw)))
        symbols.extend(present)
        last=len(symbols)
        want=[]
        if answer:
            assert action in (0,1)
            want=[*actor.port.encode(codes(answer)),3]
            assert len(want)<=STEPS and actor.port.mask[want].all()
            # A teacher answer can affect only a later turn. The current
            # lexical and screen activity precedes every one of these ids.
            symbols.extend([2,*want])
        elif action in (0,1):
            assert j==len(history)-1
        truth.append((action,want))
    return symbols[:last],lines,truth


def join(body,alphabet,items):
    size=max(len(z[0]) for z in items)
    data=torch.tensor([[0]*(size-len(z))+z for z,_,_ in items])
    _,_,current=contacts(body,data,body.initial(len(items)))
    features=[]
    for j,(x,parts,_) in enumerate(items):
        offset=size-len(x)
        features.append([assemble(current[j],m,offset+start,alphabet) for start,m,_,_ in parts])
    return features


class Tape:
    def __init__(self,flat,n,sites,kind,tag,answer):
        self.flat=flat
        self.starts=sites.flatten().cumsum(0).reshape(sites.shape)-sites
        self.sites=sites
        self.kind=kind
        self.tag=tag
        self.answer=answer
        self.n=n
        assert len(flat)==int(sites.sum()) and flat.shape[1]==FEATURE
        assert torch.isfinite(flat).all() and (sites>=1).all()
        assert int((kind>=0).sum())==n

    def take(self,ids):
        span=int((self.kind[ids]>=0).sum(-1).max())
        amount=self.sites[ids,:span].reshape(-1,1)
        first=self.starts[ids,:span].reshape(-1,1)
        j=torch.arange(int(amount.max()))
        loc=(first+j)[j<amount]
        a=pack(self.flat[loc],amount)
        act=self.kind[ids,:span]
        return a,self.tag[ids,:span],act>=0,act,self.answer[ids,:span]


@torch.no_grad()
def lessons(actor,atlas0,course,indices=None):
    seen=physical=0
    n=len(course)
    tag=torch.zeros(n,HISTORY,2)
    kind=torch.full((n,HISTORY),-1,dtype=torch.long)
    truth=torch.zeros(n,HISTORY,STEPS,dtype=torch.long)
    sites=torch.ones(n,HISTORY,dtype=torch.long)
    allrows=[]
    empty=torch.zeros(1,FEATURE)
    for j in range(0,n,PACK):
        work=[tape(actor,atlas0,q,j+k if indices is None else indices[j+k]) for k,q in enumerate(course[j:j+PACK])]
        features=join(actor.net.body,actor.net.region.alphabet,work)
        for i,(seq,parts,pairs) in enumerate(work):
            physical+=len(seq)
            for t,((_,_,paper,blank),(mode,want)) in enumerate(zip(parts,pairs,strict=True)):
                kind[j+i,t]=mode
                tag[j+i,t,0]=float(paper)
                tag[j+i,t,1]=float(blank)
                truth[j+i,t,:len(want)]=torch.tensor(want)
                sites[j+i,t]=len(features[i][t])
                allrows.append(features[i][t])
                seen+=1
            allrows.extend([empty]*(HISTORY-len(parts)))
        if (j+len(work))%384==0:
            print("prepared",j+len(work),seen,physical,flush=True)
    data=Tape(torch.cat(allrows),seen,sites,kind,tag,truth)
    return data,dict(histories=n,views=seen,body_contacts=physical,sites=int(sites[kind>=0].sum()),
                 widest=int(sites.max()),longest=int((truth>0).sum(2).max()),actions=proof(kind),
                 labels=proof(truth),lights=proof(data.flat),widths=proof(sites),extra=proof(tag))

def together(main,other,edits,info0,extra):
    changed={idx:j for j,idx in enumerate(edits)}
    parts=[]
    n=0
    kinds=[]
    tags=[]
    targets=[]
    sites=[]
    drift=0.
    compared=0
    for i in range(len(main.kind)):
        j=changed.get(i)
        if j is not None:
            stop=int((main.kind[i]>=0).sum())-2
            assert torch.equal(main.kind[i],other.kind[j])
            assert torch.equal(main.tag[i],other.tag[j]) and torch.equal(main.sites[i],other.sites[j])
            assert torch.equal(main.answer[i,:stop],other.answer[j,:stop])
            assert not torch.equal(main.answer[i,stop],other.answer[j,stop])
            assert torch.equal(main.answer[i,stop+1:],other.answer[j,stop+1:])
            v=int(main.starts[i,0])
            w=int(other.starts[j,0])
            span=int(main.sites[i,:stop].sum())
            drift=max(drift,float((main.flat[v:v+span]-other.flat[w:w+span]).abs().max()))
            compared+=span
        data,k=(other,j) if j is not None else (main,i)
        first=int(data.starts[k,0])
        width=int(data.sites[k].sum())
        n+=int((data.kind[k]>=0).sum())
        parts.append(data.flat[first:first+width])
        sites.append(data.sites[k])
        kinds.append(data.kind[k])
        tags.append(data.tag[k])
        targets.append(data.answer[k])
    assert drift<.002
    result=Tape(torch.cat(parts),n,torch.stack(sites),torch.stack(kinds),torch.stack(tags),torch.stack(targets))
    assert torch.equal(main.kind,result.kind) and torch.equal(main.tag,result.tag)
    assert torch.equal(main.sites,result.sites)
    assert sorted(map(tuple,main.answer.flatten(0,1).tolist()))==sorted(map(tuple,result.answer.flatten(0,1).tolist()))
    info=dict(info0,labels=proof(result.answer),lights=proof(result.flat))
    check=dict(changed=len(edits),max_before=drift,prior=compared,additional=extra["body_contacts"],
               new_inputs=extra["views"],same_views=int(result.n==main.n))
    return result,info,check


def pair(actor,bank,plans):
    a,b=(plans[k] for k in ARMS)
    ids=[j for j,(s,t) in enumerate(zip(a,b,strict=True)) if s!=t]
    assert ids and all((j^1) in ids for j in ids)
    main,info0=lessons(actor,bank,a)
    changed,extra=lessons(actor,bank,[b[j] for j in ids],ids)
    blend,info1,checked=together(main,changed,ids,info0,extra)
    return dict(zip(ARMS,(main,blend))),dict(own=info0,mixed=info1,paired=checked)
