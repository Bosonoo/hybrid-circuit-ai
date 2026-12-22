"""PARENTHESIS. Numerical diagnostics only. Compare actual writes and saved-state interventions."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesis_cases as task
import turnphrase_run as parent
from turnphrase_run import (study,lesson,cell,body,observe,unfold,identity,state,language)
from sourcebook_cell import State

ROLES=("origin","active","proposal","display","defer")
TOL=3e-6


def target(rows):
    # Examiner only. Include all six stop contacts. Changes to any letter
    # after the first stop leave the decoded response invariant.
    signs=[]
    counts=[]
    for r in rows:
        signs.append([body.voltage(k) for k in r.target])
        counts.append([6*(len(k)+1) for k in r.target])
    count=torch.tensor(counts).unsqueeze(-1)
    assert count.max()<=6*body.CODE
    return torch.from_numpy(np.stack(signs)),torch.arange(body.CODE*6)<count


def signed(v,scope):
    z,mask=scope
    return (z*v).masked_fill(~mask,torch.inf).amin(2)


def passage(net,root,lines):
    x,v=observe(lines)
    new,_,_=net.tick(x,v,body.OWNER,root)
    _,a=net.sense(x)
    gain=net.hold(new.volts).sigmoid().unsqueeze(2)
    shift=torch.bmm(a[:,:body.ROWS],v)
    bias=gain*shift
    retain=1.-gain
    assert torch.allclose(new.values,root.values*retain+bias,rtol=0.,atol=TOL)
    # In this reader, spelling contents cannot change voltages.
    test,_,_=net.tick(x,v,body.OWNER,State(root.volts,-root.values))
    assert torch.equal(test.volts,new.volts)
    return new,retain,bias


def relax(net,base,topic):
    s=base
    origin=base.values.double()
    pieces=[]
    remaining=torch.ones_like(origin[:,:,:1])
    for n in range(1,max(task.TIME)+1):
        lines=[task.interlude(j,n,topic) for j in range(len(s.volts))]
        s,hold,bias=passage(net,s,lines)
        remaining=remaining*hold.double()
        pieces=[x*hold.double() for x in pieces]+[bias.double()]
        residual=origin*remaining
        net_change=torch.stack(pieces).sum(0)
        err=(s.values.double()-residual-net_change).abs().max().item()
        assert err<TOL
        yield n,s,remaining,residual.float(),pieces,err


def interventions(start,end,reduced):
    yield "live",end
    yield "old_letters",State(end.volts,start.values)
    yield "old_control",State(start.volts,end.values)
    yield "both",start
    yield "residual",State(end.volts,reduced)
    for j in range(4):
        value=end.values.clone()
        value[:,j]=start.values[:,j]
        yield "row%d"%j,State(end.volts,value)


def decode(net,z,s):
    p=net.decide(z,unfold(s,5))
    v=torch.bmm(p[:,None,2:],unfold(s,5).values).squeeze(1)
    return p,v


def sense(net,rows):
    x=torch.from_numpy(np.stack([body.features(q) for r in rows for q in r.questions]))
    return net.sense(x)[0]


def score(net,w,rows,scope,page,p,v):
    m=len(rows)
    route=net.route(p).reshape(m,5)
    voluntary=cell.request(p,v,w,"joint").reshape(m,5)
    margin=signed(v.view(m,5,-1),scope)
    letters=margin>=1e-6
    direct=letters & (route==2)
    # The two special outcomes require seeing the page or deferring.
    direct[:,3]=False
    direct[:,4]=route[:,4]==0
    look=voluntary|(route==1)
    visible=torch.tensor([[r.target[j]==g for j in range(5)] for r,g in zip(rows,page,strict=True)])
    good=torch.where(look,visible,direct)
    assert torch.equal(direct[:,:3],letters[:,:3] & (route[:,:3]==2))
    return dict(letters=letters,direct=direct,margin=margin,look=look,raw=route,
                voluntary=voluntary,hit=good,visible=visible,p=p.reshape(m,5,-1))


def counts(t):
    x=t["hit"]
    n=len(x)
    full=x.all(1)
    return dict(n=n,pairs=int((full[::2]&full[1::2]).sum()),complete=int(full.sum()),
        answers=int(x.sum()),**{k:int(x[:,i].sum()) for i,k in enumerate(ROLES)},
        **{k+"_direct":int(t["direct"][:,i].sum()) for i,k in enumerate(ROLES[:3])},
        **{k+"_sign":int(t["letters"][:,i].sum()) for i,k in enumerate(ROLES[:3])},
        looks=int(t["look"].sum()),more=int(t["voluntary"].sum()),
        stale=int(t["look"][1::2,1].sum()),read_offer=int(t["look"][:,2].sum()),
        change=int(x[1::2,1].sum()),keep=int(x[::2,1].sum()))


def bundle(net,head,rows):
    page=lesson.eyes(net,head,rows,"shown")[::5]
    return dict(rows=rows,scope=target(rows),page=page)


def record(net,pack,w,z,s):
    p,v=decode(net,z,s)
    return score(net,w,**pack,p=p,v=v)


def decision(data):
    t={(r["panel"],r["topic"],r["step"],r["arm"]):r for r in data}
    def count(k,x):
        return t["same","person",1,k][x]
    n=count("live","loss")
    g=count("old_letters","recover")
    v=count("old_control","recover")
    d=count("residual","recover")
    a=max(count("row%d"%j,"recover") for j in range(4))
    return dict(loss=n,letters=g,volts=v,residual=d,single=a,
         passed=int(n>=64 and 4*g>=3*n and 4*v<=n and d*2>=n))


def marker(t):
    import hashlib
    out=hashlib.sha256()
    for k in sorted(t):
        out.update(k.encode()+t[k].contiguous().numpy().tobytes())
    return out.hexdigest()


def edges(t):
    # Compact indicators for the pivotal comparison. Trial order is fixed.
    return [[int(v) for v in t[k][:,2]] for k in ("direct","hit","voluntary","letters")]


def diagnose(data,net,head,w,deck,ref,reverse):
    rows=task.new_cases(deck)
    base=state(net,rows)
    stamp=identity(base)
    z=sense(net,rows)
    pack=bundle(net,head,rows)
    start=record(net,pack,w,z,base)
    if deck=="warm":
        p,v=language(net,rows,base)
        check=parent.readings(net,head,w,rows,p,v)
        assert ref==dict(state=stamp,mask=check)
        assert np.array_equal(parent.flags(check)[1],start["hit"].numpy())
        assert np.array_equal(start["letters"][:,:3].numpy(),np.array(
              lesson.spell(v)).reshape(-1,5)[:,:3]==np.array([r.target[:3] for r in rows]))
    before=start["direct"][:,2]
    data["zero"].append(dict(panel=deck,state=stamp,score=marker(start),**counts(start)))
    seq=lambda a:list(reversed(a)) if reverse else a
    for topic in seq(task.TOPICS):
        first=torch.full_like(before,-1,dtype=torch.int)
        for step,live,retention,residual,pieces,err in relax(net,base,topic):
            actual=record(net,pack,w,z,live)
            lost=before & ~actual["direct"][:,2]
            first=torch.where(lost & (first<0),step,first)
            back=(first>=1)&actual["direct"][:,2]
            y=actual["p"][:,2,2:].unsqueeze(1)
            direct=torch.bmm(y,live.values).squeeze(1)
            prior=torch.bmm(y,residual).squeeze(1)
            drift=torch.stack([torch.bmm(y,b.float()).squeeze(1) for b in pieces])
            delta=(prior+drift.sum(0)-direct).abs().max().item()
            assert delta<TOL
            target_bits=pack["scope"][0][:,2]
            need=pack["scope"][1][:,2]
            worst=(target_bits*direct).masked_fill(~need,torch.inf).argmin(1,keepdim=True)
            def worst_score(t):
                return (target_bits*t).gather(1,worst).squeeze(1)
            harm=worst_score(drift[-1])
            tags=dict(panel=deck,topic=topic,step=step)
            data["trace"].append(dict(**tags,err=err,raw_error=delta,loss=int(lost.sum()),
                 first=int((first==step).sum()),back=int(back.sum()),negative=int((harm<0).sum()),
                 prior=float(worst_score(prior).mean()),incoming=float(worst_score(drift.sum(0)).mean()),
                 total=float(worst_score(direct).mean()),**counts(actual)))
            for m,b in enumerate(pieces):
                score_t=worst_score(drift[m])
                data["arrival"].append(dict(**tags,line=m+1,mean=float(score_t.mean()),
                   negative=int((score_t<0).sum()),positive=int((score_t>0).sum())))
            for r in range(4):
                data["rows"].append(dict(**tags,row=r,hold=float(retention[:,r].mean()),
                    address=float(y[:,0,r].mean()),original=float(actual["p"][:,0,r+2].mean()),
                    current=float(actual["p"][:,1,r+2].mean()),
                    margin=float(worst_score(y[:,:,r]*live.values[:,r]).mean()),
                    survival=float(worst_score(y[:,:,r]*residual[:,r]).mean())))
            if step not in task.TIME:
                continue
            pivotal=(deck,topic,step)==("same","person",1)
            cuts=dict(interventions(base,live,residual))
            assert tuple(cuts)==task.TESTS
            for name in seq(task.TESTS):
                t=record(net,pack,w,z,cuts[name])
                if name=="both":
                    assert marker(t)==marker(start)
                recovered=t["direct"][:,2]&lost
                data["conditions"].append(dict(**tags,arm=name,score=marker(t),**counts(t),
                   loss=int(lost.sum()),recover=int(recovered.sum()),
                   spoil=int((actual["direct"][:,2]&~t["direct"][:,2]).sum())))
                if pivotal:
                    for j,x in enumerate(zip(*edges(t),strict=True)):
                        data["cases"].append(dict(arm=name,j=j,was=int(before[j]),lost=int(lost[j]),
                           direct=x[0],hit=x[1],checked=x[2],letters=x[3],
                           old=float(start["margin"][j,2]),minimum=float(t["margin"][j,2])))
        if deck!="warm":
            late_test(data,net,head,w,rows,base,live,z,deck,topic,seq)
    assert identity(base)==stamp


def late_test(data,net,head,w,rows,base,live,z,deck,topic,seq):
    for k in seq((0,1)):
        seqs=task.late(deck,rows,k)
        lines=[r.history[-1] for r in seqs]
        # Same observed late line for all policies. Holding letter rows
        # throughout also blocks the real update, even with control live.
        fresh=passage(net,live,lines)[0]
        before=State(live.volts,base.values)
        selective=passage(net,before,lines)[0]
        blocked=State(fresh.volts,base.values)
        assert torch.equal(selective.volts,fresh.volts)
        pack=bundle(net,head,seqs)
        for arm,x in (("live",fresh),("block_all",blocked),("block_aside",selective)):
            t=record(net,pack,w,z,x)
            original=t["hit"][:,0]
            now=t["hit"][:,1]
            total=counts(t)
            for key in ("keep","change","stale"):
                del total[key]
            data["late"].append(dict(panel=deck,topic=topic,commit=k,arm=arm,
                score=marker(t),**total,both=int((now&original).sum()),
                stale_when_changed=int((t["look"][:,1] & torch.tensor(
                    [r.target[0]!=r.target[1] for r in seqs])).sum())))
