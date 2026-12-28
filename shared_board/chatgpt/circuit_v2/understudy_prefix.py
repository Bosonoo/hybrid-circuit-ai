"""UNDERSTUDY. Guided scoring always takes a fresh numerical branch after free generation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_say import recent,torch,freeze
from matinee_cases import work,pin


def answers(batch,i,lex):
    q=[]
    for b in batch:
        v=work(i,b["origin"])[1][b["r"]][1]
        assert pin(v)==b["teacher"]
        ids=lex.pieces(v)[0]
        assert 2<len(ids)<=128 and ids[-1]==3 and all(u>=8 for u in ids[:-1])
        q.append(ids)
    return q


def choices(ids):
    rival=[ids[j^1]for j in range(len(ids))]
    at=[next(k for k,(x,y)in enumerate(zip(v,w))if x!=y)for v,w in zip(ids,rival,strict=True)]
    assert all(k>0 and min(v[k],w[k])>=8 for k,v,w in zip(at,ids,rival,strict=True))
    return rival,at


def prefix(v,ref):
    return next((k for k,(x,y)in enumerate(zip(v,ref))if x!=y),min(len(v),len(ref)))


def one(row,goal,other,k):
    # Columns are deployed top, raw top, unfiltered proposal, given and opposed
    # log probabilities, rank via greater scores only, and top gap.
    best,attempt,author,p,w,rank,gap=map(list,zip(*row[:len(goal)],strict=True))
    assert len(best)==len(goal)
    early=prefix(best,goal)
    diff=p[k]-w[k]
    return dict(n=len(goal),at=k,leading=early,correct=sum(x==y for x,y in zip(best,goal,strict=True)),
          raw=sum(x==y for x,y in zip(attempt,goal,strict=True)),
          original=sum(x==y for x,y in zip(author,goal,strict=True)),
          complete=int(best==goal),first=best[k],choice=goal[k],alternative=other[k],
          lead=int(diff>1.e-6),tied=int(abs(diff)<=1.e-6),rank=rank[k],
          top=int(best[k]==goal[k]and gap[k]>1.e-6),stop=int(best[k]==3),
          direct=int(author[k]==goal[k]),unmasked=int(attempt[k]==goal[k]),
          margin=diff,entropy=-sum(p),end=-p[-1],likelihood=sum(p[k:]),
          open_ok=int(early>=k),later=sum(x==y for x,y in zip(best[k+1:],goal[k+1:],strict=True)),
          valid=len(goal)-k-1,trace=pin(row[:len(goal)]))


@torch.no_grad()
def score(t,lines,previous,targets,other,free):
    """Same serial pipeline as switchplate_say.Talk, forcing only previous reply tokens."""
    body,bank,past=previous
    ck=t.clock
    net=t.net
    n=len(lines)
    assert len(targets)==len(other)==n==12
    ck.current.zero_()
    _,state=ck.advance([[1,*t.lex.ids(s),3]for s in lines],body)
    assert freeze(state)==free["tape"]["start"]
    dev=state.device
    features=tuple(x.to(dev)for x in t.surface.lines(lines))
    after,(signals,mode),_,kept,prime,_,_,telemetry=t.signals(net,net.threader,bank,features,past)
    drive=t.drive(signals,features,telemetry)
    assert (freeze(after),freeze(signals),freeze(drive))==(free["bank"],free["signals"],free["drive"])
    ck.current.copy_(drive[:,None])
    ck.x.fill_(2)
    result=ck.one()
    raw=result[:,:4096]
    state=result[:,4096:].clone()
    assert freeze(state)==free["marker"]
    ck.buf.copy_(state)
    ck.ticks+=1
    live=torch.ones(n,dtype=torch.bool,device=dev)
    last=torch.full_like(live,2,dtype=torch.long)
    trace=raw.new_zeros(n,15)
    assert net.treadle.arm=="carry"
    out=[]
    cells=torch.arange(n,device=dev)
    steps=max(map(len,targets))
    def labels(g):
        return torch.tensor([v[:steps]+[3]*max(0,steps-len(v))for v in g],device=dev)
    truth,alternative=labels(targets),labels(other)
    for k in range(steps):
        z,branches,current=recent.advance(net,ck.v,raw,last,signals,mode,trace)
        if k==0 and prime is not None:
            branches=branches+prime
            z=recent.project(net.relay,branches,raw,signals)
            current=branches.softmax(1)[:,2:]
        trace=torch.where(live[:,None],current,trace)
        attempt=z.argmax(1)
        value=z.masked_fill(~t.allowed,-torch.inf)
        best=value.argmax(1)
        gap=value.topk(2,1).values
        tok=truth[:,k]
        dist=value.log_softmax(1)
        rank=(value>value[cells,tok,None]).sum(1)+1
        out.append(torch.stack((best,attempt,raw.argmax(1),dist[cells,tok],dist[cells,alternative[:,k]],
                                rank,gap[:,0]-gap[:,1]),1))
        ck.x[:,0].copy_(tok)
        ck.current.copy_((drive*(live&tok.ge(8))[:,None]).unsqueeze(1))
        result=ck.one()
        state=torch.where(live[:,None],result[:,4096:],state)
        ck.buf.copy_(state)
        raw=result[:,:4096]
        ck.ticks+=1
        live&=tok!=3
        trace=trace*live[:,None]
        last=tok
    records=torch.stack(out,1)
    assert not live.any()and records.isfinite().all()
    return [[[int(a),int(b),int(c),d,e,int(f),g]for a,b,c,d,e,f,g in v]for v in records.cpu().tolist()]


def compare(t,lines,anchor,goals,free,reverse):
    other,junction=choices(goals)
    attempts={}
    for ix in ((1,0)if reverse else (0,1)):
        a,b=(other,goals)if ix else (goals,other)
        attempts[ix]=score(t,lines,anchor,a,b,free)
    checks=[]
    for j,(v,u,k)in enumerate(zip(goals,other,junction,strict=True)):
        d=attempts[0][j];f=attempts[1][j]
        # Entries conditioned on a common prefix must have identical top predictions.
        for x,y in zip(d[:k+1],f[:k+1],strict=True):
            assert x[:3]==y[:3]and x[-1]==y[-1]and x[3:5]==y[4:2:-1]
        a=one(d,v,u,k)
        b=one(f,u,v,k)
        chosen=[q for q in free["tape"]["ids"][j]if q>=0]
        upto=min(len(v),1+a["leading"])
        assert prefix(chosen,v)==a["leading"]
        assert all([u[tag]for u in d[:upto]]==field[j][:upto]for tag,field in enumerate(
                 (free["tape"]["ids"],free["attempt"],free["solo"])))
        checks.append(dict(**a,other_n=b["n"],other_like=b["likelihood"],other_mark=b["trace"],
                      family=a["likelihood"]-b["likelihood"],norm=a["likelihood"]/(a["n"]-k)-
                      b["likelihood"]/(b["n"]-k)))
    return checks
