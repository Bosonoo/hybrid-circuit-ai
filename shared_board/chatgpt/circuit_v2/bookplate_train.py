"""Learn page navigation and named-word readback from displayed practice pages."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time
import copy
import torch
import numpy as np
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import digest,signature,store,weights,assign,count
from quarters_train import raw_weights
from spindle_load import prepared
from galley_run import codes
from keyway_cell import line
from keyway_world import atlas
from doorway_train import source as parent,digest_array
from bookplate_world import Reading
from bookplate_cases import FAMILIES,KINDS,lock,practice,scene
from bookplate_cell import (Reader,Bound,Visitor,last_voltage,optical,question,fields,patches,
                            THRESHOLD,read_page,P,C,POWER,SCOPE,LIGHT)

LOCK="abfb099fd3e039a96626cb8598c1b49763e9d95a1c25b470cdb5617c19b41971"
B=16
COUNT=1536
STEPS=768
RATE=.004
DECAY=.01
N=80
SEED=1924631


def source():
    return dict(parent(),**{k:digest(Path(__file__).with_name(k+".py"))
       for k in ("bookplate_train","bookplate_world","bookplate_cell","bookplate_cases","weft_cell")})


def assembly(root,family,seed,kind,clear=False):
    reader,port,proof=prepared(root,family+str(seed),"bare")
    assert raw_weights(reader.net)==proof["sha256"]
    torch.manual_seed(SEED+seed)
    eye=Reader(reader.codec)
    controller=Bound(reader.net,eye,kind,clear)
    actor=Visitor(root,seed,"gru" if family=="equalres" else "rc",controller,port)
    bank,stamp=atlas(root)
    return actor,bank,dict(language=proof,optics=actor.proof,font=stamp)


def config(family,seed,proof,model):
    assert lock()==LOCK
    return dict(family=family,seed=seed,origin=proof,course=signature(practice(seed)),seal=LOCK,
           code=source(),init=raw_weights(model),added=count(model),extra=SCOPE+P*C+1,
           threshold=THRESHOLD,gain=POWER,depth=N,steps=STEPS,batch=B,limit=COUNT,
           adam=RATE,clip=1.,l2=DECAY,device="cpu",engine=str(torch.__version__),kinds=list(KINDS))


def visible(actor,bank,example):
    screen=Reading(bank,scene(example["group"]),example["prompt"],example.get("body",""))
    word=line(actor.w,screen.frame(),68)
    assert word is not None and np.array_equal(word,codes(example["prompt"]))
    request=[0,1,*actor.port.encode(word),3]
    if example["intent"]!=3:
        return request,None
    # Teacher-demonstrated navigation for collecting the practice surface.
    # A failed menu press in a scored trial would never expose the file.
    screen.x,screen.y=screen.tiles[screen.labels.index(2)]
    screen.step(np.array([0.,0.,1.]))
    screen.step(np.zeros(3))
    assert screen.viewing and not screen.down and screen.choices==[2]
    page=read_page(actor.w,screen.frame())
    assert page is not None and np.array_equal(page,codes(example["body"]))
    ids=actor.port.encode(page) if len(page) else []
    return request,[7,*ids,7]


def answer(port,example,ids):
    value=example["value"]
    pos=N
    word=port.encode(codes(value))
    if example["body"]:
        i=example["body"].index(value)
        if i and example["body"][i-1]==" ":
            i-=1
            word=port.encode(codes(" "+value))
        pos=1+len(port.encode(codes(example["body"][:i]))) if i else 1
        assert ids[pos:pos+len(word)]==word
    assert len(word)<P
    return pos,word+[3]+[0]*(P-1-len(word))


@torch.no_grad()
def gather(actor,bank,examples,total=COUNT):
    ordinary,files=examples
    primary=actor.net.net
    eye=actor.net.reader
    series={k:[[],[],[],[]] for k in KINDS}
    depth=0
    seen=0
    marks=[]
    for offset in range(0,total,B):
        rows=ordinary[offset:offset+B]+files[offset:offset+B]
        blocks=[visible(actor,bank,row) for row in rows]
        x=torch.nn.utils.rnn.pad_sequence([torch.tensor(a+(b or [])) for a,b in blocks],
                                           batch_first=True,padding_value=4)
        qlen=torch.tensor([len(a) for a,b in blocks])
        dlen=torch.tensor([len(b) for a,b in blocks[B:]])
        seen+=int(qlen.sum()+dlen.sum())
        depth=max(depth,int(dlen.max()))
        assert depth<=N
        v,_=last_voltage(primary,x,primary.initial(len(rows)))
        mask=torch.arange(x.size(1))[None,:]<qlen[:,None]
        q=x.masked_fill(~mask,4)
        yidx=torch.arange(N)[None,:]+qlen[B:,None]
        take=yidx.clamp_max(x.size(1)-1)
        batch=torch.arange(B)[:,None]+B
        page=x[batch,take].masked_fill(torch.arange(N)[None,:]>=dlen[:,None],4)
        labs=[answer(actor.port,r,block[1]) for r,block in zip(rows[B:],blocks[B:],strict=True)]
        pos=torch.tensor([p for p,_ in labs])
        out=torch.tensor([o for _,o in labs])
        target=torch.tensor([r["intent"] for r in rows])
        marks.append(torch.cat((target,pos,out.flatten())))
        for k in KINDS:
            z=torch.cat(question(primary,q,v,eye.shape,k),1)
            board=optical(primary,eye.shape,page,v[batch,take],k)
            if k==KINDS[0]:
                start,length,words=patches(fields(eye,page,board),eye.code[3])
                active=pos<N
                assert start[active,pos[active]].all()
                assert torch.equal(words[active,pos[active]],eye.code[out[active]].flatten(1))
            for dst,item in zip(series[k],(z[:B],z[B:],board,page),strict=True):
                dst.append(item)
    pack={k:[torch.cat(v,0) for v in series[k]] for k in KINDS}
    labels=torch.stack(marks)
    proof=dict(count=total,signal={k:[digest_array(t) for t in v] for k,v in pack.items()},
               page=depth,contacts=seen,labels=digest_array(labels))
    return pack,labels,proof


def loss(eye,pack,label,i):
    r=i%len(label)
    o,f,board,page=[z[r*B:r*B+B] for z in pack]
    desired,positions,words=torch.split(label[r],(2*B,B,B*P))
    ask=eye.command((torch.cat((o,f)),))
    first=eye.choose(ask,False)
    later=eye.choose(ask[B:],True)
    rise=F.cross_entropy(first,desired)+.5*F.cross_entropy(later,torch.ones(B,dtype=torch.long))
    race,held=eye.attend(ask[B:],fields(eye,page,board))
    align=F.cross_entropy(race,positions)
    target=words.view(B,P)
    known=target!=0
    truth=eye.code[target]
    error=1.-(truth*held).mean(-1)+.25*(truth-held).square().mean(-1)
    emit=(error*known).sum(1).div(known.sum(1)).mean()
    total=rise+align+emit
    return total,[float(x.detach()) for x in (total,rise,align,emit)]+[
       int((first.argmax(-1)==desired).sum()),int((later.argmax(-1)==1).sum()),
       int((race.argmax(-1)==positions).sum())]


def advance(net,opt,pack,labels,i):
    opt.zero_grad(set_to_none=True)
    err,score=loss(net,pack,labels,i)
    err.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return score+[float(grad)]


def fit(model,pack,labels):
    opt=torch.optim.AdamW(model.parameters(),lr=RATE,weight_decay=DECAY,foreach=False)
    rows=[]
    for i in range(STEPS):
        if i==100:
            alternate=copy.deepcopy(model)
            aux=torch.optim.AdamW(alternate.parameters(),lr=RATE,weight_decay=DECAY,foreach=False)
            aux.load_state_dict(copy.deepcopy(opt.state_dict()))
        row=advance(model,opt,pack,labels,i)
        if 100<=i<110:
            other=advance(alternate,aux,pack,labels,i)
            assert row==other and raw_weights(model)==raw_weights(alternate)
        rows.append(row)
    return rows


def train(root,family,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,bank,proof=assembly(root,family,seed,"live")
    eye=actor.net.reader
    cfg=config(family,seed,proof,eye)
    folder=root/("v2bookplatefit"+family+str(seed))
    folder.mkdir(exist_ok=True)
    settings=folder/"settings.json"
    if settings.is_file():
        assert json.loads(settings.read_bytes())==cfg
    else:
        store(settings,cfg)
    t=time.monotonic()
    data,labels,signal=gather(actor,bank,practice(seed))
    before=time.monotonic()-t
    print(family,seed,"page",signal["page"],"seconds",round(before,2),flush=True)
    for kind in KINDS:
        file=folder/(kind+".f32")
        path=folder/(kind+".json")
        if path.is_file():
            doc=json.loads(path.read_bytes())
            assert doc["signal"]==signal and doc["hash"]==digest(file) and doc["settings"]==signature(cfg)
            continue
        model=copy.deepcopy(eye)
        start=time.monotonic()
        assert raw_weights(model)==cfg["init"]
        scores=fit(model,data[kind],labels)
        result=raw_weights(model)
        assert result!=cfg["init"] and raw_weights(actor.net.net)==proof["language"]["sha256"]
        if not file.is_file():
            weights(file,model)
        assert digest(file)==result
        record=dict(kind=kind,settings=signature(cfg),signal=signal,hash=result,locked=True,
                    exact=[101,110],seconds=time.monotonic()-start,sense=before,updates=scores)
        store(path,record)
        print(family,seed,kind,round(record["seconds"],2),result,flush=True)


def restore(root,family,seed,kind,clear=False):
    actor,bank,proof=assembly(root,family,seed,kind,clear)
    folder=root/("v2bookplatefit"+family+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    model=actor.net.reader
    assert config(family,seed,proof,model)==cfg
    doc=json.loads((folder/(kind+".json")).read_bytes())
    assert doc["settings"]==signature(cfg) and doc["kind"]==kind and doc["locked"]
    file=folder/(kind+".f32")
    assign(file,model)
    assert doc["hash"]==digest(file)==raw_weights(model)
    actor.net.eval().requires_grad_(False)
    return actor,bank,dict(language=proof,kind=kind,hash=doc["hash"],origin=signature(cfg))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    args=cli.parse_args()
    train(args.root,args.family,args.seed)
