"""Fit just the projections of a frozen pair, sharing the prefix calculation."""
from pathlib import Path
import argparse
import json
import sys
import time
from hashlib import sha256
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import setup,signature,store,digest,atomic,arc,weights,assign
from book_cell import count
from book_stream import CODE,ANSWER
from jotr_tune import STEPS,compare,readpack
from jotr_run import actor_for
from typecase_cases import verify,subjects,fresh
from typecase_cell import Typecase,letters,last_voltage,WIDTH,SLOTS,MASK

ARMS=("rivetbase","equalres")
VIEWS=("raw","aligned")
SAVE=(100,400,800,1200,1600)
SCRIPTS="typecase_cell typecase_cases typecase_train jotr_tune jotr_run book_residual book_rivet book_cell book_scan book_control book_affix book_pledge book_train"


def origins(names=SCRIPTS):
    return {s:digest(Path(__file__).with_name(s+".py")) for s in names.split()}


def directory(root,arm,seed):
    assert arm in ARMS and seed in (1,2,3)
    return root/("v2typecasefit"+arm+str(seed))


def learner(root,arm,seed):
    setup("cpu",seed)
    a,r=actor_for(root,arm,seed,True)
    tests=verify()
    heaps={view:Typecase(a.net,letters(r.codec,view=="aligned")) for view in VIEWS}
    data,labels=readpack(root,seed)
    history=(data.numpy()[:,:8]&CODE).astype("<u2").tobytes()
    questions=set(row["q"] for row in fresh())
    overlap=sum(np.asarray(r.tokens(q),dtype="<u2").tobytes() in history for q in questions)
    # Single-word answers have complete return/end contacts in this course.
    words=sum(np.asarray([5,*r.tokens(w),3],dtype="<u2").tobytes() in history for _,w,_ in subjects())
    assert not overlap and not words
    cfg=dict(arm=arm,seed=seed,origin=a.proof["speech"],bank=a.proof["net"],inputs=labels["sha256"],
             alphabet=labels["alphabet"],cases=tests,source=origins(),engine=str(torch.__version__),
             paths={v:signature(net.lookup) for v,net in heaps.items()},examples=8,steps=STEPS,ticks=128,
             width=WIDTH,rows=SLOTS,mask=MASK,extra=count(heaps["raw"].head),held=words,
             original=sum(p.numel() for p in a.net.parameters()),newquestions=overlap,
             rate=.002,optimizer="AdamW",betas=[.9,.95],decay=.02,warm=80,clip=1)
    return heaps,data[:,:8],cfg


def optimizer(module):
    return torch.optim.AdamW(module.parameters(),lr=.002,betas=(.9,.95),weight_decay=.02,foreach=False)


def exercise(views,opts,batch,k):
    seq=(batch[:,:-1]&CODE).long()
    mask=batch[:,1:].bitwise_and(ANSWER)!=0
    gold=(batch[:,1:]&CODE).long().flatten()
    base=views["raw"].body
    with torch.no_grad():
        v,_=last_voltage(base,seq,base.initial(len(seq)))
    outputs={}
    for name,net in views.items():
        opt=opts[name]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=arc(k,STEPS,.002,80)
        idx,board,age,_=net.trace(seq,net.initial(len(seq))[-1],mask)
        feat=v.flatten(0,1)[idx]
        scores=F.linear(feat,base.embedding.weight)
        extra=net.head(feat,board,age,net.grid)
        if k==1:
            assert torch.count_nonzero(extra)==0
        answer=scores+extra
        target=gold[idx]
        loss=F.cross_entropy(answer,target,reduction="sum")/max(len(idx),1)
        loss.backward()
        scale=torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        pred=answer.detach().argmax(1)
        outputs[name]=dict(loss=round(float(loss.detach()),8),grad=round(float(scale),8),n=len(idx),
            ok=int(pred.eq(target).sum()),bare=int(scores.argmax(1).eq(target).sum()),
            signs=sha256(pred.numpy().astype("<u2").tobytes()).hexdigest(),state=compare(net.head))
    return outputs


def parity(views,data):
    seq=(data[:3,:64]&CODE).long()
    test=torch.tensor([[0,1,24,3,2,4,7,310,43,529,7,5,208,44,3,1,82,3,2,4,7,7,5],
                       [0,1,27,3,2,4,7,452,64,677,7,5,308,14,3,1,83,3,2,4,7,7,5]])
    proofs={}
    with torch.no_grad():
        for mode,net in views.items():
            v,_=net.body(seq)
            q,_=net(seq)
            assert torch.equal(q,v)
            original=net.head.current.weight.clone()
            net.head.current.weight.normal_(0.,.04)
            net.mode="silent"
            assert torch.equal(net(seq)[0],v)
            net.mode="normal"
            allout,state=net(test)
            assert not torch.equal(allout,net.body(test)[0])
            pieces=[]
            prev=None
            for piece in test.split(1,1):
                x,prev=net(piece,prev)
                pieces.append(x)
            change=test.clone()
            change[:,8]=541
            # A future observation cannot change the distribution now.
            same=torch.equal(net(change)[0][:,:8],allout[:,:8])
            before=torch.equal(allout[:,:7],net.body(test)[0][:,:7])
            err=(allout-torch.cat(pieces,1)).abs().max().item()
            assert before and same and err<.00025
            assert all(torch.equal(x,y) for x,y in zip(prev[-1],state[-1],strict=True))
            net.head.current.weight.copy_(original)
            proofs[mode]=dict(exact=True,prefix=same,first=before,tick=err)
    return proofs


def fit(root,arm,seed,resume=False,stop=STEPS):
    folder=directory(root,arm,seed)
    nets,data,cfg=learner(root,arm,seed)
    head={k:n.head for k,n in nets.items()}
    opts={k:optimizer(v) for k,v in head.items()}
    pre=parity(nets,data[0])
    mark=signature(cfg)
    ready=folder/"result.json"
    settings=folder/"settings.json"
    through=0
    elapsed=0.
    start=time.monotonic()
    proof={}
    records=[]
    def wall():
        return elapsed+time.monotonic()-start
    def restore(step):
        item=torch.load(folder/f"u{step:04d}.pt",map_location="cpu",weights_only=True)
        assert item["hash"]==mark and item["through"]==step
        for key,model in head.items():
            model.load_state_dict(item["heads"][key])
            assert compare(model)==item["rows"][-1]["both"][key]["state"]
            opts[key].load_state_dict(item["opt"][key])
        torch.set_rng_state(item["rng"])
        return item
    if resume:
        assert json.loads(settings.read_bytes())==cfg and not ready.exists()
        through=max(k for k in SAVE if (folder/f"u{k:04d}.pt").exists())
        recovered=restore(through)
        records=recovered["rows"]
        elapsed=recovered["wall"]
        proof=recovered["proof"]
        start=time.monotonic()
    else:
        folder.mkdir()
        store(settings,cfg)
    assert 0<=through<=stop<=STEPS and stop in SAVE
    for k in range(through+1,stop+1):
        both=exercise(nets,opts,data[k-1],k)
        records.append(dict(k=k,both=both))
        if k==110:
            _=restore(100)
            repeat=[exercise(nets,opts,data[j-1],j) for j in range(101,111)]
            assert repeat==[item["both"] for item in records[-10:]]
            proof=dict(from_step=100,through=110,exact=True,verified=signature(repeat))
        if k in SAVE:
            snap=dict(hash=mark,through=k,rows=records,proof=proof,wall=wall(),rng=torch.get_rng_state(),
                      heads={name:n.state_dict() for name,n in head.items()},
                      opt={name:o.state_dict() for name,o in opts.items()})
            atomic(folder/f"u{k:04d}.pt",lambda file:torch.save(snap,file))
        if k in (1,110) or k%200==0:
            print(arm,seed,k,round(wall(),2),[(v["n"],v["ok"],v["loss"]) for v in both.values()],flush=True)
    if stop!=STEPS:
        return
    assert proof["exact"] and compare(nets["raw"].body)==cfg["origin"]
    output={}
    for name,model in head.items():
        path=folder/(name+".f32")
        output[name]=digest(path) if path.exists() else weights(path,model)
        assert output[name]==compare(model)
    store(ready,dict(config=mark,preflight=pre,proof=proof,curves=records,sha256=output,seconds=wall()))
    print(arm,seed,"finished",round(wall(),2),output,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--stop",type=int,choices=SAVE,default=STEPS)
    a=cli.parse_args()
    fit(a.root,a.arm,a.seed,a.resume,a.stop)
