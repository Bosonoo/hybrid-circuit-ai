"""SECONDPOST. CPU gate training and deterministic transition checks."""
from pathlib import Path
from time import perf_counter
import os
import sys
import copy
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytime_fit as original
from relaytime_fit import index,save,digest,read,stamp,groups,room
import knotwork_run as word
import secondpost_cases as c
import secondpost_cell as m

SEAL="555ff4e1e162a48ec79ab3d19f4a7a8be583f679a1747f618b40dd082dd5ad61"


def place(h,i):return h/("v2secondpost"+str(i))


def setup(h,i):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert sys.flags.isolated and not sys.flags.optimize
    _,before,reader,words,_,_=original.config(h,i)
    train,held=c.audit(i)
    assert c.SIGN(held)==SEAL
    assert len(words)==131 and reader.size==17292
    _,table,letters=word.c.contacts(h,i)
    assert words==table
    spec=word.cell.Letters(torch.from_numpy(letters))
    method=dict(before["method"])
    for k in ("interlude_cases","secondpost_cases","secondpost_cell","secondpost_fit","secondpost_run"):
        method[k]=digest(Path(__file__).with_name(k+".py"))
    sig=dict(seed=i,source=before["source"],bank=before["bank"],lex=before["vocab"],
             method=method,training=c.SIGN(train),data=SEAL,letters=index(spec.words),
             count=len(held),size=c.N,lr=c.LR,clip=1.,steps=c.STEPS,batch=c.BATCH,epochs=c.EPOCHS,
             schedule=c.SIGN(list(c.orders(i))),version=str(torch.__version__))
    return reader,words,spec,train,held,sig


def init(i,arm):
    torch.manual_seed(c.SEED+500+i)
    return m.Valve(arm=="gru")


def advance(net,reader,signals,cases,arm,override=None):
    side=arm=="bag"
    state=m.initial(reader,len(cases),net.gru)
    moves=[]
    # No outcome data in the ordinary path. Each message is processed
    # before accessing the next. No question is available during deposit.
    for j,posts in enumerate(zip(*(r["messages"]for r in cases),strict=True)):
        x,_,f=signals.pull(posts,side)
        forced=None if override is None else override[:,j]
        state,g=m.activity(reader,net,x,f,state,forced)
        moves.append(g)
    return state,torch.stack(moves,1)


def ask(net,reader,signals,cases,arm,state):
    questions=signals.pull([x for r in cases for x in r["questions"]],arm=="bag")
    return m.query(reader,net,state,questions)


def teacher(cases):
    return torch.tensor([[1.,float(r["role"]==0)]+[0.]*(len(r["messages"])-2)for r in cases])


def update(net,reader,opt,signals,batch,arm):
    opt.zero_grad(set_to_none=True)
    state,g=advance(net,reader,signals,batch,arm)
    scores,readgate=ask(net,reader,signals,batch,arm,state)
    target=torch.tensor([signals.table[w]for r in batch for w in r["target"]])
    loss=F.cross_entropy(scores,target)
    help_loss=loss.new_zeros(())
    if arm=="label":
        hint=torch.cat((teacher(batch),torch.zeros_like(readgate)),1)
        help_loss=F.binary_cross_entropy(torch.cat((g,readgate),1),hint)
    (loss+help_loss).backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(word=float(loss.detach()),teacher=float(help_loss.detach()),norm=float(norm))


def optimizer(net):return torch.optim.Adam(net.parameters(),lr=c.LR)


def sanity(reader,signals,train,i):
    sample=train[:c.BATCH]
    messages=[r["messages"][0]for r in sample]
    with torch.no_grad():
        x,r,f=signals.pull(messages)
        assert all(torch.equal(u,v)for u,v in zip((x,r,f),m.encode(messages,signals.table),strict=True))
        assert torch.equal(reader.hear(x),reader.hear(x.flip(1)))
        assert not torch.equal(signals.unordered,signals.ordered)
    reference=stamp(reader)
    for a in c.ARMS:
        valve=init(i,a)
        with torch.no_grad():
            empty=m.initial(reader,len(sample),valve.gru)
            state,z,g=m.touch(reader,valve,empty,(x,r,f))
            assert torch.equal(z,reader.select(reader.hear(x),r))
            bad=[dict(y,target=(),initial=None,role=-5,revised=None)for y in sample]
            u,s=advance(valve,reader,signals,sample,a)
            v,t=advance(valve,reader,signals,bad,a)
            assert torch.equal(s,t)and all(torch.equal(p,q)for p,q in zip(u,v,strict=True))
            assert torch.equal(ask(valve,reader,signals,sample,a,u)[0],ask(valve,reader,signals,bad,a,v)[0])
            earlier=[dict(y,questions=())for y in sample]
            stale,_=advance(valve,reader,signals,earlier,a)
            assert all(torch.equal(p,q)for p,q in zip(stale,v,strict=True))
            # A real state is complete with just its numerical arrays.
            swapped=tuple(y.flip(0)for y in v)
            q0=ask(valve,reader,signals,sample,a,v)[0]
            q1=ask(valve,reader,signals,sample[::-1],a,swapped)[0]
            torch.testing.assert_close(q0.view(-1,3,131),q1.view(-1,3,131).flip(0),atol=2.e-5,rtol=0.)
        opt=optimizer(valve)
        one=update(valve,reader,opt,signals,sample,a)
        middle=copy.deepcopy((valve.state_dict(),opt.state_dict()))
        ref=update(valve,reader,opt,signals,sample,a)
        other=init(i,a)
        again=optimizer(other)
        other.load_state_dict(middle[0],strict=True)
        again.load_state_dict(middle[1])
        assert update(other,reader,again,signals,sample,a)==ref and stamp(valve)==stamp(other)
        assert one["norm"]>0 and reference==stamp(reader)
        print("verified",i,a,word.cell.count(valve),one["norm"],flush=True)


def fit(p,i,a,reader,signals,train,seal):
    if (p/(a+".json")).exists():
        record=read(p/(a+".json"))
        assert record["settings"]==seal and record["weights"]==digest(p/(a+".npz"))
        return
    clock=perf_counter()
    net=init(i,a)
    start=stamp(net)
    bank=stamp(reader)
    opt=optimizer(net)
    steps=[]
    for k,ids in enumerate(c.orders(i),1):
        row=update(net,reader,opt,signals,[train[q]for q in ids],a)
        steps.append(dict(k=k,batch=c.SIGN(ids)[:20],**row))
        if k%180==0:
            room(p)
            print(i,a,k,round(row["word"],5),round(perf_counter()-clock,2),flush=True)
    assert stamp(reader)==bank and len(steps)==c.STEPS and stamp(net)!=start
    dest=p/(a+".npz")
    word.archive(dest,net)
    check=init(i,a)
    word.restore(dest,check)
    assert stamp(check)==stamp(net)
    save(p/(a+".json"),dict(seed=i,arm=a,settings=seal,start=start,final=stamp(net),
         bank=bank,size=word.cell.count(net),seconds=perf_counter()-clock,weights=digest(dest),steps=steps))


def run(h,i,mode):
    reader,words,spec,train,held,setting=setup(h,i)
    signals=m.Signals(train,words)
    p=place(h,i)
    assert mode in ("check","fit")
    if mode=="check":
        sanity(reader,signals,train,i)
        print("passed",i,c.SIGN(setting),flush=True)
        return
    p.mkdir(exist_ok=True)
    seal=save(p/"settings.json",setting)
    for a in c.ARMS:
        room(p)
        fit(p,i,a,reader,signals,train,seal)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
