"""SWITCHMAN. Read actual current sentences once per test. Reuse invariant contacts across arms."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_fit import (torch,base,read,save,fingerprint,sha,pin,setup,load,place,limit,DECK,w,task,code,ARMS,ALL)
import causeway_run as previous
from causeway_run import instruments,mem,cell,legacy
from archway_measure import certain,lab


def version():return dict(inputs=pin(code()),run=sha(Path(__file__)),parent=pin(previous.code()))


def receive(floor,bank,encoder,head,seen):
    addresses=floor.activity(seen)[0]
    sites=cell.sense(encoder,cell.m.observe(seen,addresses,bank),seen[2])
    action,spot,q,tape,quality=cell.outcome(head,bank,addresses,sites)
    return sites,action,spot,tape,quality


def depth(s,lines,b,k,action,site,tape,quality,word,bits):
    # Enter only after the policies have all produced unconditioned preference signals.
    use,reads=cell.limits(action,tape,quality,"learn")
    selected=action.argmax(1)
    role=(selected==k%2+2)&certain(action)
    j=site.argmax(1)
    target=torch.tensor([w.position(x,item[2][0])for x,item in zip(lines,b,strict=True)])
    match=(target==j)&certain(site)
    if word is None:focus=torch.full_like(target,-1)
    else:focus=word.argmax(1)
    expected=[task.label(x,k%2+2)for x in lines]
    return [dict(j=n,test=k,op=int(selected[n]),choice=int(role[n]),at=int(j[n]),target=int(target[n]),
              person=int(match[n]),possible=bits[n],use_learn=int(use[n]),reads_learn=int(reads[n]),
              cue=int(focus[n]),term=int(expected[n]))for n in range(96)]


def sample(s,b,bank,floor,old,encoder,head,layers,k,oldbank,order):
    lines=[row[1][k]if k<4 else row[k-1]for row in b]
    obs,action,site,tape,quality=receive(floor,bank,encoder,head,s.lines(lines))
    offers={a:((action,None)if a=="register"else layers[a](obs))for a in order}
    if k>=4:
        prior=legacy(s,old,encoder,oldbank,lines)[0]
        def silence(v):
            decision=v.argmax(1)
            used,_=cell.limits(v,tape,quality,"learn")
            quiet=decision.eq(1)|(decision.eq(0)&prior.eq(1))|(decision.ge(2)&used.eq(0))
            return quiet,decision,prior,used
        return {a:silence(u)for a,(u,_)in offers.items()}
    answer=s.desired([row[2][-1 if k%2 else 1]for row in b])
    spelling=lab.decode(old,tape)
    success=lab.success(spelling,answer[:,None])
    bits=[sum(int(x)<<n for n,x in enumerate(row))for row in success]
    return {a:depth(s,lines,b,k,r,site,tape,quality,word,bits)for a,(r,word)in offers.items()}


def panel(s,b,floor,old,encoder,head,layers,rev):
    cards=[row[0]for row in b]
    assert len(cards)==96
    oldbank=old.initial(96)
    working=mem.allocate(floor,96,"register")
    order=ALL[::-1]if rev else ALL
    opening={a:torch.ones(96,dtype=torch.bool)for a in order}
    for lines in zip(*cards,strict=True):
        x=s.lines(lines)
        obs,action,*_=receive(floor,working[0],encoder,head,x)
        for a in order:
            choice=action if a=="register"else layers[a](obs)[0]
            opening[a]&=choice.argmax(1)==1
        oldbank=old(oldbank,x)[0]
        working=mem.write(floor,working,x,"register")
    bank=working[0]
    frozen=fingerprint((working,oldbank))
    assert torch.equal(bank[::2],bank[1::2])
    snapshots=[fingerprint(r)for r in bank]
    results={k:sample(s,b,bank,floor,old,encoder,head,layers,k,oldbank,order)
             for k in sorted(range(7),reverse=rev)}
    assert frozen==fingerprint((working,oldbank))
    data={}
    for a in order:
        p,q,r=(results[k][a]for k in range(4,7))
        safe=[dict(j=j,kept=int(r[1][j]==0),cancel=int(p[0][j]),mute=int(p[1][j]==1),
            opening=int(opening[a][j]),absent=int(q[0][j]),earlier=int(r[2][j]),
            old_cancel=int(p[2][j]==1),old_absent=int(q[2][j]==1),reset=int(q[3][j]==0),
            snapshot=snapshots[j])for j in range(96)]
        data[a]=dict(records=[v for k in range(4)for v in results[k][a]],safety=safe)
    return dict(state=frozen,data=data)


@torch.no_grad()
def run(home,i,phase):
    t=time.monotonic()
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    folder=place(home,i)
    limit(home,t)
    old,s=base.load_base(home,i)
    floor,encoder,head,meta=instruments(home,i,"rc",old,s)
    layers={}
    for a in ARMS:
        layers[a],end=load(home,i,a)
        assert end["cfg"]["parent"]==fingerprint(head.state_dict())
    ids={a:fingerprint(x.state_dict())for a,x in layers.items()}
    model=fingerprint((head.state_dict(),floor.state_dict(),encoder.state_dict()))
    cfg=dict(deck=DECK,code=version(),parent=model,reader=fingerprint(head.state_dict()),models=ids,seed=i)
    dst=folder/(phase+".json")
    if dst.exists():
        doc=read(dst)
        assert doc["proof"]["cfg"]==cfg and doc["stamp"]==pin(doc["proof"])
        return
    cases=[]
    for section,depths in task.DEPTHS.items():
        for d in depths:cases.append((section,d))
    blocks={}
    for k in sorted(range(len(cases)),reverse=rev):
        name,d=cases[k]
        part=panel(s,task.block(name,d),floor,old,encoder,head,layers,rev)
        blocks[k]=dict(deck=name,depth=d,**part)
        limit(home,t)
    proof=dict(cfg=cfg,blocks=[blocks[k]for k in range(len(cases))])
    assert model==fingerprint((head.state_dict(),floor.state_dict(),encoder.state_dict()))
    assert all(ids[a]==fingerprint(layers[a].state_dict())for a in ARMS)
    if rev:assert proof==read(folder/"exam.json")["proof"]
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    print("SWITCHMAN",phase,i,pin(proof)[:14],round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    setup()
    for v in sys.argv[3:]:run(Path(sys.argv[1]),int(v),sys.argv[2])
