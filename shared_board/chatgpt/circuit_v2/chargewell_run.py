"""CHARGEWELL. Frozen read scaling and last-turn protection controls, no fit."""
from pathlib import Path
from time import perf_counter
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondpostr_run as parent
from secondpostr_run import read,save,index,stamp,digest,groups,c,orig,m,word,init,room

BANKS=("delayed","mixed","gru")
ARMS=("native","unit","cap","boost","hold","both")


def files():
    return {k:digest(Path(__file__).resolve().with_name(k+".py"))for k in (
        "chargewell_run","secondpostr_run","secondpostr_cases","secondpost_fit","secondpost_run",
        "secondpost_cell","knotwork_cell","knotwork_cases")}


def load(h,i,bank,reader,tag):
    src=parent.place(h,i)
    p=orig.place(h,i)if bank=="delayed"else src
    one=p/(bank+".json")
    rec=read(one)
    assert rec["settings"]==digest(p/"settings.json")and rec["bank"]==stamp(reader)
    assert rec["weights"]==digest(p/(bank+".npz"))
    before=src/(bank+"_exam.json")
    after=src/(bank+"_replay.json")
    start=read(before)["proof"]
    prior=read(after)
    assert start["seed"]==i and start["arm"]==bank and start["model"]==digest(one)and start["settings"]==tag
    assert prior["exam"]==digest(before)and prior["signature"]==c.SIGN(start)
    net=init(i,bank)
    word.restore(p/(bank+".npz"),net)
    assert stamp(net)==rec["final"]
    return net.eval().requires_grad_(False),start,dict(source=digest(one),prior=digest(before),
         check=digest(after),reader=rec["bank"],bank=rec["final"])


def update(reader,net,s,signal):
    field,gate_state,mass=s
    x,_,features=signal
    g,z=net(features,gate_state)
    w=g[:,None,None]
    keep=(1.-w)*field+w*reader.hear(x)
    return (keep,z,(1.-g)*mass+g),g


def branches(reader,net,s,inputs):
    x,r,f=inputs
    retained,z,u=s
    assert (u>=0).all()and (u<=1).all()
    g,_=net(f,z.repeat_interleave(3,0)if z is not None else None)
    fresh=reader.hear(x)
    unit=u.clamp_min(1.e-6).reciprocal()
    same=torch.ones_like(u)
    for arm,scale in zip(ARMS,(same,unit,unit.clamp_max(4.),4.*same,same,unit),strict=True):
        # This only changes the current delivered from the retained state,
        # never the saved matrix, the question contacts or the gate itself.
        level=torch.zeros_like(g)if arm in ("hold","both")else g
        carried=(retained*scale[:,None,None]).repeat_interleave(3,0)
        _,view=m.combine(carried,fresh,level)
        yield arm,reader.select(view,r),g


def execute(reader,net,features,rows,bank,spec,prior,offset):
    n=len(rows)
    old,original,last,gate=parent.controls(net,reader,features,rows,bank)
    assert prior["review"][str(offset)]==[index(v)for v in last]
    s=(*m.initial(reader,n,net.gru),torch.zeros(n))
    for j,texts in enumerate(zip(*(r["messages"]for r in rows),strict=True)):
        s,g=update(reader,net,s,features.pull(texts))
        assert torch.equal(gate[:,j],g)
    assert torch.equal(last[0],s[0])
    if net.gru:assert torch.equal(last[1],s[1])
    fork=features.pull([q for r in rows for q in r["questions"]])
    check=index(s[0])
    result=[dict(u=float(u),reads={})for u in s[-1]]
    for a,score,prob in branches(reader,net,s,fork):
        assert torch.isfinite(score).all()and torch.equal(original,prob.view(n,3))
        pieces,ties,_,_=spec.decode(score)
        high=score.topk(2,1).values
        active=score.argmax(1).masked_fill(high[:,0]==high[:,1],-2)
        if a=="native":assert torch.equal(old,score)
        for k,r in enumerate(result):
            ix=slice(3*k,3*k+3)
            r["reads"][a]=dict(words=pieces[ix].tolist(),ties=ties[ix].tolist(),peak=active[ix].tolist())
            if a=="native":
                first=r["reads"][a]
                match=dict(words=first["words"],ties=first["ties"],g=gate[k].tolist(),q=original[k].tolist())
                assert match==prior["outputs"][offset+k]
    assert check==index(s[0])
    return result


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","replay")
    p=h/f"v2chargewell{i}"
    p.mkdir(exist_ok=True)
    reader,lex,spec,_,held,desc=parent.setup(h,i)
    cfg=parent.place(h,i)/"settings.json"
    assert desc==read(cfg)
    signals=m.Signals(held,lex)
    portions=list(groups(list(range(len(held))),24))
    reverse=phase=="replay"
    for bank in BANKS[::-1]if reverse else BANKS:
        room(h)
        start=perf_counter()
        net,base,origin=load(h,i,bank,reader,digest(cfg))
        out=[None]*len(held)
        for batch in portions[::-1]if reverse else portions:
            rows=[held[j]for j in batch]
            result=execute(reader,net,signals,rows,bank,spec,base,batch[0])
            for j,row in zip(batch,result,strict=True):out[j]=row
        assert all(out)and origin["bank"]==stamp(net)and origin["reader"]==stamp(reader)
        proof=dict(**origin,condition=bank,seed=i,settings=digest(cfg),files=files(),deck=c.SIGN(held),items=out)
        file=p/(bank+"_exam.json")
        target=p/(bank+"_"+phase+".json")
        elapsed=perf_counter()-start
        if reverse:
            assert read(file)["proof"]==proof
            check=dict(exam=digest(file),signature=c.SIGN(proof))
        else:check=dict(proof=proof)
        if target.exists():
            previous=read(target)
            assert all(v==previous[k]for k,v in check.items())
        else:save(target,dict(**check,seconds=elapsed))
        print("CHARGEWELL",phase,i,bank,len(out),c.SIGN(proof),round(elapsed,1),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
