"""OVERRULER. Same frozen circuitry, actual words and held-out histories."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headland_fit as before
import semaphore_fit as learned
from overruler_fit import (torch,base,read,save,fingerprint,sha,pin,setup,load,place,limit,DECK,w,task,code,ARMS,ALL)
import switchman_run as original
from switchman_run import sample,receive,mem,instruments


def version():return dict(inputs=pin(code()),run=sha(Path(__file__)),reference=pin(original.version()))


def trained(a):return before if a=="bound"else learned if a=="twin"else None


def panel(s,b,floor,old,encoder,head,layers,rev,extra=None):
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
    negatives={a:[]for a in order}
    if extra is not None:
        tests=[(k,l)for k in range(4)for l in (1,2)]
        batches={}
        for k,l in sorted(tests,reverse=rev):
            obs,proposal,*_=receive(floor,bank,encoder,head,s.lines([q[k][l]for q in extra]))
            for a in order:
                score=proposal if a=="register"else layers[a](obs)[0]
                assert torch.isfinite(score).all()
                batches[k,l,a]=score.argmax(1)
        for a in order:
            for k in range(4):
                for j in range(len(extra)):
                    obj=results[k][a][j]
                    assert j==obj["j"]and k==obj["test"]
                    signals=[int(batches[k,l,a][j])for l in (1,2)]
                    negatives[a].append(dict(j=j,test=k,question=pin(extra[j][k]),
                        positive=obj["op"],swapped=signals[0],changed=signals[1]))
                    if k==j%4:assert int(signals[0]==1)==int(results[4][a][1][j]==1)
    assert frozen==fingerprint((working,oldbank))
    data={}
    for a in order:
        p,q,r=(results[k][a]for k in range(4,7))
        safe=[dict(j=j,kept=int(r[1][j]==0),cancel=int(p[0][j]),mute=int(p[1][j]==1),
            opening=int(opening[a][j]),absent=int(q[0][j]),earlier=int(r[2][j]),
            old_cancel=int(p[2][j]==1),old_absent=int(q[2][j]==1),reset=int(q[3][j]==0),
            snapshot=snapshots[j])for j in range(96)]
        data[a]=dict(records=[v for k in range(4)for v in results[k][a]],safety=safe,negative=negatives[a])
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
    for a in ALL[1:]:
        layers[a],end=(trained(a).load if trained(a)else load)(home,i,a)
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
        part=panel(s,task.block(name,d),floor,old,encoder,head,layers,rev,
                   task.directions(name,d)if name in task.NEW else None)
        blocks[k]=dict(deck=name,depth=d,**part)
        limit(home,t)
    proof=dict(cfg=cfg,blocks=[blocks[k]for k in range(len(cases))])
    assert model==fingerprint((head.state_dict(),floor.state_dict(),encoder.state_dict()))
    assert all(ids[a]==fingerprint(layers[a].state_dict())for a in ARMS)
    if rev:assert proof==read(folder/"exam.json")["proof"]
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    print("OVERRULER",phase,i,pin(proof)[:14],round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    setup()
    for v in sys.argv[3:]:run(Path(sys.argv[1]),int(v),sys.argv[2])
