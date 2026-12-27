"""FARCLAUSE. A frozen mixer diagnostic. Every address used for grading is privileged."""
from pathlib import Path
import time
import sys
import os
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farclause_counts as t
import damask_fit as f
from damask_fit import m,torch,wire
from tokenizers import Tokenizer

DECK=("7d34c704cd42d5d513dbb1db362a6ab26a2d52cd77cb67d65eb521d26a34ac60",
      "55c0335f7e153c160b440dc20e5d7b40923a2373ab9af517cf20aac385362ab6",
      "68e2972b98112be1b769e906eceb05c5463fb3ab48366b2f817f105121b15aa7")


def record(scores,labels):
    vals,ids=scores.topk(2,dim=-1)
    ok=vals[:,:,0]-vals[:,:,1]>1.e-6
    return (((ids[:,:,0]==labels)&ok)|(labels<0)).all(-1)


def targets(net,s,mem,examples,real):
    def infer(j,gold):
        q=torch.stack([s.word(r["words"][j])[m.BODY:m.BODY+m.ADDR]for r in examples])/(m.ADDR**.5)
        assert q.square().sum(1).eq(1).all()
        _,paths=net.return_signal(mem,q,mem.new_zeros(len(mem),4))
        return record(net.spell(paths[:,1]),s.desired(gold))
    goal=[r["words"][4 if not real else (5 if r["transfer"]else 6)] for r in examples]
    untouched=[r["words"][5]for r in examples]
    return infer(2,goal),infer(3,untouched)


def assigned(s,examples):
    def v(j):
        return torch.stack([s.word(r["words"][j])[m.BODY:] for r in examples])
    def key(q):
        return q[:,:,:m.ADDR]/(m.ADDR**.5)
    a,b,x,y,p,q=[v(j)for j in range(6)]
    source=key(torch.stack((x,y,a,b),1))
    return (source.transpose(1,2)@torch.stack((a,b,p,q),1)).clamp(-1,1)


def rows(i,run,position,view,net,s,examples):
    n=len(examples)
    assert n==t.N
    words=lambda name:torch.stack([s.word(r[name])[m.BODY:]for r in examples])
    addr=words("source")[:,:m.ADDR,None].transpose(1,2)/(m.ADDR**.5)
    desired=words("value")[:,None,:]
    prefix=s.lines([r["account"] for r in examples])
    raw=net.initial(n)
    memory=net(raw,prefix)[0] if view=="learned"else assigned(s,examples)
    exact=(memory+addr.transpose(1,2)@(desired-addr@memory)).clamp(-1.,1.)
    held0,keep0=targets(net,s,memory,examples,False)
    held1,keep1=targets(net,s,memory,examples,True)
    ideal,spare=targets(net,s,exact,examples,True)
    fixed=held0&held1&keep0&keep1
    control=held0&keep0&ideal&spare
    assert not fixed.any()
    inputs=[]
    for real in (False,True):
        lines=[r[position][int(real)]for r in examples]
        words_in=[re.findall("[a-zA-Z]+",text)for text in lines]
        at=[u.index(r["source"]) for r,u in zip(examples,words_in)]
        to=[u.index(r["value"]) for r,u in zip(examples,words_in)]
        incoming=s.lines(lines)
        index=(torch.arange(n),torch.tensor(at))
        rowidx=torch.arange(n)
        data=net.activity(incoming)
        signal=data[1][index]
        assert torch.equal(data[0][index],addr[:,0])
        assert torch.equal(incoming[1][rowidx,torch.tensor(to)],desired[:,0])
        after=net(memory,incoming)[0]
        result,untouched=targets(net,s,after,examples,real)
        inputs.append((incoming,index,signal,signal[rowidx,torch.tensor(to)],after,result,untouched))
    x,y=inputs
    assert torch.equal(x[1][1],y[1][1])and torch.equal(x[0][2],y[0][2])
    if position=="far":
        # The row's normalization sees every allowed neighbour's five-word features.
        loc=torch.arange(x[0][0].size(1))[None]
        mask=(loc-x[1][1][:,None]).abs()<=m.WINDOW+2
        assert torch.equal(x[0][0][mask],y[0][0][mask])
        assert torch.equal(x[0][1][mask],y[0][1][mask])
    again=net(memory,x[0])[0]
    assert torch.equal(x[4],again) and torch.equal(x[2],net.activity(x[0])[1][x[1]])
    effects=dict(direct=y[3]-x[3],
                 row=(y[2]-x[2]).abs().amax(1),mass=y[2].sum(1)-x[2].sum(1),
                 bank=(y[4]-x[4]).abs().flatten(1).amax(1),
                 net=(addr@(y[4]-x[4])).abs().flatten(1).amax(1))
    exacts=dict(frozen=fixed,ideal=control,entry=x[5],changed=y[5],
                both=x[5]&y[5],other=x[6]&y[6],paired=x[5]&y[5]&x[6]&y[6])
    for j,r in enumerate(examples):
        counts={k:int(abs(v[j].item())>t.TOL)for k,v in effects.items()}
        yield dict(seed=i,run=run,view=view,position=position,j=j,cue=r["cue"],
                transfer=r["transfer"],**{k:int(v[j])for k,v in exacts.items()},**counts,
                **{k+"_ppb":round(v[j].item()*1e9) for k,v in effects.items()})


@torch.no_grad()
def main():
    assert sys.flags.isolated and not sys.flags.optimize
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    run=sys.argv[2]
    assert run in t.CELLS
    if run=="fresh":
        assert len(sys.argv)==3
    else:
        trial=Path(sys.argv[3])
        assert trial.resolve()==trial and trial.is_dir()
    code={k:t.key(Path(__file__).with_name(k+".py").read_bytes().replace(b"\r\n",b"\n"))
          for k in ("farclause","farclause_counts","loom_cell","broadloom_cell","damask_fit")}
    cases=[]
    receipts=[]
    for i in (1,2,3):
        assert t.pin(i)==DECK[i-1]
        examples=t.make(i)
        parent,s=f.base.setup(home,i)
        if run=="fresh":
            torch.manual_seed(4170409+607*i)
            model=f.Links(s.book,"residual").eval().requires_grad_(False)
            initial=f.digest(model.state_dict())
        else:
            model,saved=f.load(s,trial,i,run)
            initial=saved["state"]
        records=[]
        for v in t.MODES:
            for p in ("near","far"):
                assert time.monotonic()-start<3600
                records.extend(rows(i,run,p,v,model,s,examples))
        assert initial==f.digest(model.state_dict())
        assert wire.flat(parent)==wire.PARENTS[i-1]
        receipts.append(dict(seed=i,run=run,deck=t.pin(i),state=initial,parent=wire.PARENTS[i-1],
                        receipt=t.key(t.dump(records)),**code))
        cases.extend(records)
        del parent,model,s
        print(run,i,"verified",len(records),round(time.monotonic()-start,1),flush=True)
    t.report(run,cases,receipts)
    t.test(run)


if __name__=="__main__":
    main()
