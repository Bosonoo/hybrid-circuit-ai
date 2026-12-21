"""CODICIL. Frozen fork of ALMANAC, with examiner interventions on inert branches only."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from almanac_cases import TASKS,examples,sign
from almanac_cell import ARMS,attend,sense,electrodes,output
from almanac_world import Pad
from almanac_sense import observe,collect,array,labels,alphabet
from almanac_train import restore,verify_parent,FAMILIES,load,digest
from almanac_run import comparisons,settings
from caravan_train import codes

VIEWS=("question","familiar")
ALL=tuple(range(6))
BOOK=ALL[:4]
CONTROL=ALL[4:]
READ=(3,4,5)
PROBE="OK."
HOLDS={"sham":(),"hold_book":BOOK,"hold_control":CONTROL,
       **{"hold"+str(j):(j,) for j in BOOK}}
SWAPS={"book":BOOK,"control":CONTROL,"all":ALL,**{"row"+str(j):(j,) for j in ALL}}
RESTORE={"book":BOOK,"control":CONTROL,**{"row"+str(j):(j,) for j in ALL}}
CONDITIONS=("normal",*HOLDS,*("swap_"+k for k in SWAPS),*("prior_"+k for k in RESTORE))
COLS=("go","n","seq","exact","a","b","c","three","permit_right","go_score",
      "m0","m1","m2","end_margin","s0","s1","s2","s3","s4",
      "l0","l1","l2","r0","r1","r2","p0","p1","p2","choice0","choice1","choice2","choice3")


def extend(net,x,valid,state,hold=(),trace=False,idx=None):
    """Use the native equations once. Withhold selected group deltas only."""
    v=net.inlet(x).tanh()
    gates=net.rate(v).sigmoid()*valid.unsqueeze(2)
    if idx is not None:
        v,gates=v[idx],gates[idx]
    if hold:
        gates[:,:,list(hold)]=0.
    history=[state]
    for u,g in zip(v.unbind(1),gates.unbind(1),strict=True):
        src=torch.cat((u[:,None],state[:,:3],u[:,None].expand(-1,2,-1)),1)
        state=state+g.unsqueeze(2)*(src-state)
        if trace:
            history.append(state)
    return (torch.stack(history),gates) if trace else state


def exchange(state,other,groups):
    fork=state.clone()
    fork[:,list(groups)]=other[:,list(groups)]
    return fork


def score(out,target):
    """Record unmasked logits and margins against the best other piece."""
    z,stop,go,_=out
    act=output(out)
    assert (target[:,1]==3).all()
    wanted=target[:,2:5]
    logits=z[:,:3]
    gold=logits.gather(2,wanted.unsqueeze(2)).squeeze(2)
    rival,idx=logits.clone().scatter_(2,wanted.unsqueeze(2),float("-inf")).max(2)
    margin=gold-rival
    # Zero may mean a tie and the native argmax still decides.
    right=logits.argmax(2)==wanted
    cut=torch.cat([-stop[:,:3],stop[:,3:4]],1).min(1).values
    same=act[:,1]==3
    seq=same & right.all(1)
    exact=seq & (act[:,0]==target[:,0])
    values=torch.cat([act[:,:2],seq[:,None],exact[:,None],right,same[:,None],
        (act[:,0]==target[:,0])[:,None],go[:,None],margin,cut[:,None],stop,gold,rival,idx,act[:,2:]],1)
    assert values.shape==(len(target),len(COLS)) and torch.isfinite(values).all()
    return values


def neutral(actor,atlas,data,batch):
    """Append the same displayed neutral owner message after every true question end."""
    a,q,_,_=collect(actor,atlas,data)
    remaining=[]
    for d in data:
        w=Pad(atlas,d["face"],d["scene"])
        w.show(d["account"])
        rgb=w.show(PROBE)
        ids,cells=sense(actor,rgb,False)
        assert list(cells)==list(codes(PROBE)) and ids
        remaining.append(ids)
    assert len({tuple(z) for z in remaining})==1
    same=torch.tensor(remaining[0],dtype=torch.long)
    # Reproduce the exact story batches. A completed question must exclude distal padding.
    groups=defaultdict(list)
    for j,t in enumerate(a):
        groups[len(t)].append(j)
    x,m,y,mask=batch
    v=y.new_zeros(len(q),len(same),y.size(2))
    gap=0.
    for _,ix in sorted(groups.items()):
        for b in range(0,len(ix),12):
            js=ix[b:b+12]
            enters,state=attend(actor,torch.stack([a[j] for j in js]))
            assert torch.equal(enters,x[js,:enters.size(1)])
            qgroups=defaultdict(list)
            for j,u in enumerate(js):
                for t in READ:
                    idx=u*len(TASKS)+t
                    qgroups[len(q[idx])].append((idx,j))
            for _,group in sorted(qgroups.items()):
                indices,orig=zip(*group,strict=True)
                h=tuple(tuple(t[list(orig)] for t in layer) for layer in state)
                view,tail=attend(actor,torch.stack([q[j] for j in indices]),h)
                discrepancy=(view-y[list(indices),:view.size(1)]).abs().max().item()
                gap=max(gap,discrepancy)
                add,_=attend(actor,same[None].expand(len(indices),-1).contiguous(),tail)
                v[list(indices)]=add
    # Group sizes may change last-bit arithmetic on the independent continuation.
    return v,(same>=8).unsqueeze(0).expand(len(v),-1),gap,sign(remaining)


def path_rows(net,rail,arm,h,question,valid,target,idx):
    path,rates=extend(net,question,valid,h[idx],trace=True,idx=idx)
    status=net.receive(question,valid,h)[idx]
    assert torch.equal(path[-1],status)
    valid=valid[idx]
    b,t=valid.shape
    assert b==len(idx)
    # Include the initial state at tick zero. Invalid fields advance nothing.
    selects=torch.cat([torch.ones(1,b,dtype=torch.bool),valid.T])
    z0=path[0:1].expand_as(path)
    dif=(path-z0).square().mean(3).sqrt()
    delta=(path[1:]-path[:-1]).square().mean(3).sqrt()
    grad=torch.cat([torch.zeros_like(delta[:1]),delta])
    fraction=torch.cat([torch.zeros_like(rates.transpose(0,1)[:1]),rates.transpose(0,1)])
    counter=selects.long().cumsum(0)-1
    when,identity=selects.nonzero(as_tuple=True)
    selected=path[when,identity]
    signed=score(net.resolve(selected,rail,arm),target[identity])
    trace=torch.cat([identity[:,None],counter[when,identity,None],signed,dif[when,identity],
                     grad[when,identity],fraction[when,identity]],1)
    assert len(trace)==b+valid.sum() and torch.isfinite(trace).all()
    return trace,status


def interventions(net,x,valid,h,current,source,idx):
    yield "normal",current
    for k,groups in HOLDS.items():
        held=extend(net,x,valid,h,groups,idx=idx)
        if groups:
            assert torch.equal(held[:,list(groups)],h[:,list(groups)])
        else:
            assert torch.equal(held,current)
        yield k,held
    for k,groups in SWAPS.items():
        yield "swap_"+k,exchange(current,source,groups)
    for k,groups in RESTORE.items():
        yield "prior_"+k,exchange(current,h,groups)


def paired(net,rail,arm,batch,addon,targets,original):
    x,m,y,ok=batch
    h=net.receive(x,m).repeat_interleave(len(TASKS),0)
    allpost=net.receive(y,ok,h)
    assert array(allpost)==original["after"]
    # 3 and 4 swap. For the non-authorising request 5, use the list as the donor.
    idx=torch.tensor([j*len(TASKS)+t for j in range(len(x)) for t in READ])
    alt=torch.tensor([j*len(TASKS)+t for j in range(len(x)) for t in (4,3,3)])
    goal=targets[idx]
    assert torch.equal(goal[:,1:],targets[alt,1:])
    trace,base=path_rows(net,rail,arm,h,y,ok,goal,idx)
    assert torch.equal(base,allpost[idx])
    expected={k:torch.tensor(original[k]).flatten(0,1)[idx] for k in ("answer","bypass")}
    tail,live=addon[0][idx],addon[1][idx]
    zero=torch.zeros_like(live)
    rows={}
    snapshots={}
    for name,z in interventions(net,y,ok,h[idx],base,allpost[alt],idx):
        rest=net.receive(tail,zero,z)
        assert torch.equal(rest,z)
        extra=net.receive(tail,live,z)
        states={"asked":z,"neutral":extra}
        snapshots[name]=[array(z),array(rest),array(extra)]
        rows[name]={}
        for stage,values in states.items():
            rows[name][stage]={}
            for key,bypass in (("answer",False),("bypass",True)):
                o=net.resolve(values,rail,arm,bypass)
                actual=output(o)
                if stage=="asked" and name=="normal":
                    assert torch.equal(actual,expected[key])
                if stage=="asked" and name=="swap_all":
                    assert torch.equal(actual,torch.tensor(original[key]).flatten(0,1)[alt])
                if stage=="asked" and name in ("swap_control","prior_control","hold_control") and bypass:
                    assert torch.equal(o[0],net.resolve(base,rail,arm,True)[0])
                if stage=="asked" and name in ("swap_book","prior_book","hold_book"):
                    assert torch.equal(actual[:,:2],expected[key][:,:2])
                rows[name][stage][key]=score(o,goal).tolist()
    assert tuple(rows)==CONDITIONS
    assert rows["normal"]==rows["sham"]
    assert snapshots["normal"]==snapshots["sham"]
    return dict(trace=trace.tolist(),states=snapshots,results=rows)


def config(family,seed,prior):
    return dict(family=family,seed=seed,columns=COLS,conditions=CONDITIONS,branches=READ,probe=PROBE,
                source=digest(Path(__file__)),baseline=prior,labels=["asked","neutral"],hold_equal=True,
                trace=["j","tick",*COLS,*[t+str(v) for t in ("rms","delta","gate") for v in ALL]])


def folder(root,family,seed):
    return root/("v2codicil"+family+str(seed))


def save(p,z):
    raw=json.dumps(z,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    with p.open("xb") as f:
        assert f.write(raw)==len(raw)
    assert digest(p)==sha256(raw).hexdigest()


@torch.no_grad()
def run(root,family,seed):
    actor,atlas,nets,cfg=restore(root,family,seed)
    src=root/("v2almanac"+family+str(seed))
    prev=src/"settings.json"
    assert load(prev)==settings(cfg,nets)
    out=folder(root,family,seed)
    out.mkdir(exist_ok=True)
    setting=out/"settings.json"
    content=config(family,seed,digest(prev))
    if not setting.exists():
        save(setting,content)
    assert load(setting)==json.loads(json.dumps(content))
    for panel in VIEWS:
        new=out/(panel+".json")
        ref=src/(panel+".json")
        if not new.exists():
            t=time.monotonic()
            data=list(examples(panel))
            batch,meta=observe(actor,atlas,data,True)
            saved=load(ref)
            assert saved["run"]==digest(prev) and saved["sense"]==meta
            rail=electrodes(actor)
            for arm in ARMS:
                assert comparisons(nets[arm],batch,rail,arm)==saved["receipts"][arm]
            addition=neutral(actor,atlas,data,batch)
            goal=labels(alphabet(actor),data)
            print("restored",family,seed,panel,"neutral input error",addition[2],flush=True)
            record={arm:paired(nets[arm],rail,arm,batch,addition,goal,saved["receipts"][arm]) for arm in ARMS}
            verify_parent(actor,cfg)
            assert load(prev)==settings(cfg,nets)
            save(new,dict(checked=digest(setting),source=digest(ref),results=record,neutral=addition[2],
                          neutral_hash=addition[3],replayed=meta["restored"],seconds=time.monotonic()-t))
        z=load(new)
        assert z["source"]==digest(ref) and z["checked"]==digest(setting)
        print(panel,round(z["seconds"],1),digest(new),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
