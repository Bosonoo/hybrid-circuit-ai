"""RELAYTIME. Evaluate each reply once per fixed depth with real writer feedback.

For the variable-depth comparisons we use the matching observed trajectory.
Replay the early exit itself and verify that it agrees with that read. Never
feed a test choice, gold spelling or old completion into the author's input.
"""
from pathlib import Path
from time import perf_counter
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytime_fit as t
from relaytime_fit import m,c,prior,stamp,save,read,digest,index,groups

PACK=16


def resolve(h,a,i):
    t.room(h)
    assert c.signature(c.deck())==t.SEAL
    home=t.folder(h,i)
    before=prior.folder(h,a,i)
    cfg,net,_,test,tok=prior.load(h,a,i)
    held=read(before/"settings.json")
    assert held==cfg
    original=read(before/"exam.json")
    repeat=read(before/"replay.json")
    assert original["fit"]==digest(before/"fit.json")
    assert repeat["exam"]==digest(before/"exam.json") and repeat["order"]=="back"
    assert read(before/"fit.json")["settings"]==digest(before/"settings.json")
    g=read(before/"fit.json")["models"]["learned"]
    assert digest(before/"learned.npz")==g["model"]
    prior.prior.restore(before/"learned.npz",net.pref)
    assert stamp(net.pref)==g["numerical"]
    net.eval().requires_grad_(False)
    cfg2=read(home/"settings.json")
    assert cfg2["method"]=={name:digest(t.ROOT/(name+".py"))for name in cfg2["method"]}
    assert read(home/"restore.json")["fit"]==digest(home/"fit.json")
    assert test==c.deck()[:960]
    assert net.control or cfg2["bank"]==cfg["fixed"]
    info=dict(seed=i,author=a,profiles=list(c.lengths(net)),size=cfg["size"],batch=PACK,
          signature=t.SEAL,source=digest(before/"settings.json"),author_proof=cfg["parent"]["sha256"],
          reference=digest(before/"exam.json"),original=digest(before/"replay.json"),
          parent=cfg["fixed"],gate=g["numerical"],settings=digest(home/"settings.json"),
          loaded=digest(home/"restore.json"),fit=digest(home/"fit.json"))
    return home/a,info,net,tok,original["results"],t.restore(home)


def front(net,strings,tok):
    coded=[c.b.prompt(tok,s)for s in strings]
    width=max(map(len,coded))
    x=torch.tensor([[0]*(width-len(row))+row for row in coded])
    out,tail=net.writer(x,None)
    logits=out[:,-1].clone()
    s,r=net.optic.fast(net.bank,strings)
    permission=net.pref(torch.cat([r.gt(0).float(),r],1))
    return logits,tail,permission,s,r


def local(net,s,r,gates):
    # Counterfactuals are only read after the incoming state has been frozen.
    quick=perf_counter()
    first=net.bank.select(s,r,True).softmax(1)
    trained=net.bank.select(s,r).softmax(1)
    short=perf_counter()-quick
    start=perf_counter()
    drive,z=m.trajectory(net.bank,s,r)
    mass=drive.softmax(2)
    fixed=perf_counter()-start
    torch.testing.assert_close(mass[:,0],first,atol=1.e-6,rtol=1.e-5)
    torch.testing.assert_close(mass[:,1],trained,atol=1.e-6,rtol=1.e-5)
    stats={}
    for name,gate in gates.items():
        now=perf_counter()
        val,n=m.until(net.bank,s,r,gate)
        elapsed=perf_counter()-now
        p=gate(z)
        step=m.position(p)
        assert torch.equal(n,step)
        err=(val-drive[torch.arange(len(n)),n-1]).abs().max()
        assert float(err)<1e-4
        stats[name]=(p,step,float(err),elapsed)
    return mass,z,stats,short,fixed


def think(net,strings,tok,length,gates,verify=False):
    now=perf_counter()
    out,tail,permission,s,r=front(net,strings,tok)
    initial=perf_counter()-now
    if verify:
        alt,r2=net.optic.streamed(net.bank,strings)
        torch.testing.assert_close(s,alt,rtol=5e-6,atol=1e-6)
        assert torch.equal(r,r2)
    saved=s.clone()
    n=len(strings)
    if net.control:
        start=perf_counter()
        mass=net.bank.read(s).softmax(1)[:,None]
        direct=perf_counter()-start
        stats={}
        z=None
        fixed=0.
    else:
        mass,z,stats,direct,fixed=local(net,s,r,gates)
    count=mass.size(1)
    assert torch.equal(saved,s)
    start=perf_counter()
    init=prior.b.repeat_state(tail,count)
    answers,lp=m.output(net,out.repeat(count,1),init,mass.transpose(0,1).reshape(-1,net.count),
                          permission.repeat(count,1),length)
    decode=perf_counter()-start
    answers=answers.reshape(count,n,-1).transpose(0,1)
    lp=lp.reshape(count,n,-1).transpose(0,1)
    rows=[]
    limits={name:(probs.tolist(),depth.tolist())for name,(probs,depth,_,_)in stats.items()}
    winners=mass.argmax(2)
    for j in range(n):
        info=dict(permission=float(permission[j]),activity=index(s[j]),depth={},
                  calls={name:dep[j]for name,(_,dep)in limits.items()},
                  probabilities={name:u[j]for name,(u,_)in limits.items()})
        for k in range(count):
            details=dict(ids=answers[j,k].tolist(),emission=index(lp[j,k]),contact=int(winners[j,k]),
                         peak=float(mass[j,k].max()),current=index(mass[j,k]))
            if z is not None:
                details.update(gap=float(z[j,k,17]),entropy=float(z[j,k,18]),
                           movement=float(z[j,k,19]),mean=float(z[j,k,20]),infinity=float(z[j,k,21]))
            info["depth"][str(k+1)]=details
        rows.append(info)
    timing=dict(front=initial,baseline=direct,fixed=fixed,decode=decode,
          **{name:sec for name,(_,_,_,sec) in stats.items()},
          discrepancy=max([u[2]for u in stats.values()]+[0.]))
    return rows,timing


def prove(net,key,items,ref):
    exact=0
    for j,z in zip(key,items,strict=True):
        if j>=960:continue
        for depth,arm in ((1,"learned"),)if net.control else ((1,"one"),(2,"learned")):
            expected=ref[arm][j]
            assert expected["ids"]==z["depth"][str(depth)]["ids"],(j,arm)
            assert abs(expected["permission"]-z["permission"])<1.e-5
            exact+=1
    return exact


@torch.no_grad()
def run(h,a,i,phase):
    now=perf_counter()
    assert phase in ("check","exam","replay")
    p,info,net,tok,ref,gates=resolve(h,a,i)
    print(i,a,"loaded",phase,round(perf_counter()-now,2),flush=True)
    deck=c.deck()
    out=[None]*len(deck)
    packs=[]
    for opening in (True,False):
        selected=[j for j,r in enumerate(deck)if (r[-1]is None)==opening]
        packs.extend((key,c.b.OPEN if opening else c.b.PERTURN)for key in groups(selected,PACK))
    assert sum(len(z[0])for z in packs)==1632
    if phase=="check":
        packs=[packs[j]for j in (0,12,60,len(packs)-1)]
    else:
        p.mkdir(exist_ok=True)
        lock=save(p/"settings.json",info)
        if phase=="exam" and (p/"exam.json").exists():
            assert read(p/"exam.json")["settings"]==lock
            return
        if phase=="replay":packs.reverse()
    exact=0
    clock=[]
    start=perf_counter()
    for idx,(key,maximum) in enumerate(packs):
        t.room(h)
        rows,timing=think(net,[deck[j][4]for j in key],tok,maximum,gates,phase=="check")
        exact+=prove(net,key,rows,ref)
        clock.append(dict(first=key[0],size=len(key),limit=maximum,**timing))
        for j,r in zip(key,rows,strict=True):
            assert out[j] is None
            out[j]=r
        if idx%12==0 or idx+1==len(packs):
            print(a,i,phase,idx+1,exact,round(perf_counter()-start,2),flush=True)
    assert stamp(net.bank)==info["parent"] and stamp(net.pref)==info["gate"]
    assert prior.source.checksum(net.writer)==info["author_proof"]
    if phase=="check":return
    assert exact==(960 if net.control else 1920)
    assert None not in out
    proof=dict(settings=lock,answers=out,exact=exact)
    value=dict(proof=proof,timing=clock,seconds=perf_counter()-start)
    if phase=="replay":
        orig=read(p/"exam.json")
        assert orig["proof"]==proof
        value=dict(settings=lock,exam=digest(p/"exam.json"),reversed=True,
                  result=c.signature(proof),timing=clock,seconds=value["seconds"])
    save(p/(phase+".json"),value)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    run(h,sys.argv[2],int(sys.argv[3]),sys.argv[4])
