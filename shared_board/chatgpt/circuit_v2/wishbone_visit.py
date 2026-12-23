"""Run continuous WISHBONE histories and branch the learned voltages before answering.

No held labels enter the policy. Allocate identity, serial-vs-fused, exchanged
and zeroed trials here. Examiner outputs are discrete predictions, checksums,
and numerical comparisons. Ground truth is scored after the rollouts.
"""
from pathlib import Path
from time import monotonic
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wishbone_fit as fit
from wishbone_fit import cell,c,d,w,r,room,root

BRANCH=("live","sham","erase","exchange")
B=96


def code():
    return dict(wishbone_visit=w.digest(Path(__file__)),**fit.files())


def choose(answer):
    p=answer.softmax(1)
    return torch.where(p[:,0]>.5,0,torch.where(p[:,2]>.5,2,1))


def discrete(v):
    return torch.cat((v.rule.argmax(1,True),choose(v.answer)[:,None],v.state.level.gt(.5).long(),
                      v.prediction.argmax(2)),1)


def compare(notes,arm,a,b):
    z=notes.setdefault(arm,dict(logits=0.,probability=0.,flips=0,states=0.,n=0))
    for x,y in ((a.answer,b.answer),(a.prediction,b.prediction),(a.rule,b.rule)):
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        z["logits"]=max(z["logits"],float((x-y).abs().max()))
        z["probability"]=max(z["probability"],float((x.softmax(-1)-y.softmax(-1)).abs().max()))
    for x,y in zip(a.state,b.state):
        z["states"]=max(z["states"],float((x-y).abs().max()))
    z["flips"]+=int(discrete(a).ne(discrete(b)).any(1).sum())
    z["n"]+=a.answer.size(0)


def encode(x):
    assert 0<=int(x.min())and int(x.max())<=255
    return x.to(torch.uint8).contiguous().numpy().tobytes().hex()


def store_state(path,live,rev):
    if not rev and not path.is_file():
        with path.open("xb")as out:np.savez(out,**{k:v.numpy()for k,v in live._asdict().items()})
    with np.load(path,allow_pickle=False)as source:
        back=cell.Live(*(torch.from_numpy(source[k])for k in cell.Live._fields))
    assert all(torch.equal(a,b)for a,b in zip(live,back))
    return back if rev else live


def pair(net,data,keys):
    return [(fit.hidden(net,data["activity"],keys,t),data["choice"][keys])for t in (True,False)]


def mirror(net,inputs,state,j,checks,group):
    slow,fast=[net.receive(x[:,j],v[:,j],s)for (x,v),s in zip(inputs,state)]
    compare(checks,group,slow,fast)
    return discrete(slow),(slow.state,fast.state)


def solo(net,data,key,checks):
    scores=[]
    for ids in data[key][:,0].long().split(B):
        inputs=pair(net,data,ids[:,None])
        pred,_=mirror(net,inputs,[net.begin(len(ids))]*2,0,checks,key)
        scores.append(pred)
    return torch.cat(scores)


def timeline(net,data,checks,folder,arm,rev):
    initial=[]
    first=[]
    for ids in data["visits"][:,:3,0].long().split(B):
        inputs=pair(net,data,ids)
        state=[net.begin(len(ids))]*2
        record=[]
        for j in range(3):
            pred,state=mirror(net,inputs,state,j,checks,"lead")
            record.append(pred)
        initial.append(state)
        first.append(torch.stack(record,1))
    states=[cell.Live(*(torch.cat(parts)for parts in zip(*s)))for s in zip(*initial)]
    assert len(states)==2 and states[0].bank.shape==(2304,393)
    path=folder/(arm+"_question.npz")
    states[0]=store_state(path,states[0],rev)
    # This is the moment of branching. Other recipient values stay identical.
    data_out={k:[]for k in BRANCH}
    speeds=[]
    for b,ids in enumerate(data["visits"][:,3:,0].long().split(B)):
        assert len(ids)==B and B%16==0
        inputs=pair(net,data,ids)
        span=slice(B*b,B*(b+1))
        actual=[cell.Live(*(x[span] for x in s))for s in states]
        mate=torch.arange(B)^4
        for how in BRANCH:
            chosen=[]
            for live in actual:
                t=live.proposed
                z=dict(live=t,sham=t.clone(),erase=torch.zeros_like(t),exchange=t[mate])[how]
                chosen.append(live._replace(proposed=z))
            group=[]
            for j in range(4):
                # All four questions start at the very same time.
                pred,after=mirror(net,inputs,chosen,j,checks,how)
                group.append(pred)
                if how=="live":speeds.append(float((after[0].proposed-chosen[0].proposed).abs().mean()))
            data_out[how].append(torch.stack(group,1))
    records={k:torch.cat(rows)for k,rows in data_out.items()}
    assert torch.equal(records["sham"],records["live"])
    if arm=="renew":assert all(torch.equal(q,records["live"])for q in records.values())
    return dict(snapshot=w.digest(path),lead=encode(torch.cat(first)),answers={k:encode(q)for k,q in records.items()},
                effort=speeds)


def previous(h,i,arm,data):
    kind="rc"if arm in ("carry","renew")else arm
    base=h/("v2penrestr"+str(i))
    seal=w.read(base/"replay.json")["proof"]
    assert seal==w.read(base/"exam.json")["proof"]and seal["cases"]==w.digest(base/"cases.json")
    source=base/(kind+".json")
    digest=w.digest(source)
    assert seal["runs"][kind]==digest
    old=w.read(source)
    gold=torch.tensor([q["gold"]for q in w.read(base/"cases.json")])
    assert torch.equal(data["reference"][:,1].long(),gold)
    prior=old["base"]["outputs"]+old["extra"]["outputs"]
    assert len(prior)==6768
    return dict(ancestor=digest,previous=encode(torch.tensor([0 if p[0]>.5 else 2 if p[2]>.5 else 1 for p in prior])))


@torch.inference_mode()
def run(h,i,mode):
    assert i in (1,2,3) and mode in ("probe","exam","again")
    d.setup(h)
    folder=root(h,i)
    data,deck=d.verify(h,i)
    rev=mode=="again"
    proof=dict(seed=i,files=code(),sources=w.digest(folder/"deck.json"),trials={},arm=list(cell.ARMS),
               groups=w.stamp(list(c.tests())),controls=w.stamp(list(c.supplementary())))
    assert proof["groups"]==deck["test"] and proof["controls"]==deck["desk"]
    times={}
    for arm in (reversed(cell.ARMS)if rev else cell.ARMS):
        room.wait_disk(h)
        start=monotonic()
        if mode=="probe":net=cell.make(i,arm).eval()
        else:
            net,info=fit.open_net(h,i,arm)
            assert w.read(folder/"fit.json")["proof"]["arms"][arm]==w.digest(folder/(arm+".json"))
        notes={}
        anchor=previous(h,i,arm,data)
        desk=solo(net,data,"control",notes)
        earlier=solo(net,data,"reference",notes)
        if mode=="probe":
            print(mode,i,arm,desk.shape,earlier.shape,notes,flush=True)
            continue
        visits=timeline(net,data,notes,folder,arm,rev)
        measured=dict(seed=i,arm=arm,model=info["fit"]["final"],desk=encode(desk),
                      past=encode(earlier[:,1]),gaps=notes,**visits,**anchor)
        proof["trials"][arm]=r.keep(folder/(arm+"_measure.json"),measured,rev)
        times[arm]=monotonic()-start
        print(mode,i,arm,round(times[arm],3),max(x["logits"]for x in notes.values()),
              sum(x["flips"] for x in notes.values()),flush=True)
    if mode=="probe":return
    if rev:assert w.read(folder/"exam.json")["proof"]==proof
    path=folder/(mode+".json")
    if path.exists():assert w.read(path)["proof"]==proof
    else:w.write(path,dict(proof=proof,seconds=times))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
