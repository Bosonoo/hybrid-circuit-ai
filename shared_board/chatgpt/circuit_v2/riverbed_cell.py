"""RIVERBED. Factorial changes to the existing QUILT electrical contact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quilt_cell import torch,F,ADDR,ADDED,POWER,PIECES,CHOICES,m,route,observe
from riverbed_cases import MODES


def contact(floor,layer,memory,seen,prior,method="native",check=False):
    """Read the current words once. Changes made on this turn are only available next turn."""
    assert method in MODES
    addr,prob,q,route0=floor.activity(seen)
    logits,sites=layer(observe(seen,addr,memory),seen[2],False)
    p=logits.softmax(1)
    intent=p.argmax(1)
    old,word=prior.split((ADDR,ADDED),1)
    search=torch.cat((old[:,None],addr),1)
    goal=route.address(search,sites)
    y=sites.softmax(1)
    values=torch.cat((word[:,None],seen[1][:,:,ADDR:ADDR+ADDED]),1)
    live=(y[:,None]@values).squeeze(1)
    # Confidence controls how much of the previous subject survives a change.
    active=(p[:,2:7].amax(1,True)-p[:,(0,1,7)].amax(1,True)).clamp_min(0.)
    mixed=q+active*(goal-q)
    verify=(goal if method in ("check","both")else
            F.normalize(mixed,dim=1,eps=1.e-5)if method=="unit"else mixed)
    routekey=goal if method in ("return","both")else mixed
    # Check the very same learned score on a different address. The bank
    # read for the lexical path is independent of the eligibility test.
    trace=route.chain(memory,routekey)
    probe=route.chain(memory,verify)
    quality=layer.quality(route.features(probe))
    high=quality>0.
    depth=high.long().cumprod(1).sum(1)
    walk=intent.eq(5)
    cost=(depth+1).clamp_max(route.N)
    # Absent or prematurely ending paths cannot license a spoken fact.
    needs=intent.ge(3)&intent.le(5)
    expect=torch.where(intent.eq(4),2,1)
    count=torch.where(walk,depth,needs*expect)
    present=torch.where(walk,depth>0,high[:,0]&(~intent.eq(4)|high[:,1]))
    no=(needs&~present)
    spent=torch.where(walk,cost,needs*expect)
    decided=torch.where(no,1,intent)
    chosen=active*(~no[:,None])
    nxt=prior+chosen*(torch.cat((goal,live),1)-prior)
    mode=route0+floor.evidence(memory,routekey,route0)
    _,two=floor.return_signal(memory,routekey,mode)
    far=route.select(trace,count)[:,ADDR:].reshape(-1,m.COUNT,m.BITS)
    two=torch.stack((two[:,0],torch.where(walk[:,None,None],far,two[:,1])),1)
    focus=((addr@mixed.unsqueeze(-1)).squeeze(-1)*12.).masked_fill(~seen[2],-1.e4)
    item=(focus.softmax(1).unsqueeze(1)@seen[1][:,:,ADDR:ADDR+ADDED]).squeeze(1)
    item=(item+active*(live-item)).view(-1,PIECES,m.BITS)
    traces=torch.cat((item[:,None],two[:,:,:PIECES]),1).reshape(len(memory),CHOICES,m.BITS)
    signals=F.normalize(traces,dim=-1,eps=.05)
    # Use the inherited end, subject, immediate and second spelling contacts.
    ready=torch.stack((decided.eq(1)|decided.eq(7),decided.eq(2),decided.eq(3),
                       decided.eq(4)|decided.eq(5)),dim=1)
    prime=POWER*(p.amax(1,True).square()-p[:,:1].square()).clamp_min(0.)*(ready.float()@layer.line)
    after=route.write(memory,addr,prob,seen[1])
    after=torch.where(intent.eq(7)[:,None,None],after,memory)
    if check:
        assert torch.isfinite(signals).all()and prime.isfinite().all()
        assert after.abs().max()<=1. and nxt[:,ADDR:].abs().max()<=1.00001
        assert nxt[:,:ADDR].norm(dim=1).max()<=1.0001
        assert not prime[decided.eq(0)|decided.eq(6)].any()
        assert torch.equal(prior[chosen[:,0]==0.],nxt[chosen[:,0]==0.])
    info=dict(intent=intent,action=decided,site=sites.argmax(1),hops=count*present,work=spent,
              quality=quality,logits=logits)
    return after,(signals,mode),(prob,focus,routekey),nxt,prime,(p,y,chosen),info
