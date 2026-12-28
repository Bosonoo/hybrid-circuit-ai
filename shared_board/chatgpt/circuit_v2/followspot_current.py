"""FOLLOWSPOT. Causal transfer from the learning surface to the writer's actual contacts."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotlightr_run as run
import spotlight_cases as cases
from spotlightr_fit import torch,F,load,norm,pin,read,sha,digest,PARAMS
from loom_counts import rows

SOURCE="cross_share"
MODES=("native","uniform","select","equal","donor","label","other")
SIZES={"cue":72,"fresh":72,"change":24}


def reader(home,i):
    # This fit has already been audited and replayed with CPU torch.
    # Verify the original surface and training receipts without refitting.
    r,=[q for q in rows("runs","spotlightr")if q["seed"]==i and q["arm"]==SOURCE]
    c,=[q for q in rows("fits","spotlightr")if q["seed"]==i and q["arm"]==SOURCE]
    a,b=(run.packet(home,i,SOURCE,k)for k in ("exam","repeat"))
    x,y=read(a),read(b)
    p=x["proof"]
    assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]==r["exam"]
    assert p["seed"]==i and p["arm"]==SOURCE and p["scripts"]==run.code()
    assert p["course"]==c["proof"]and r["final"]==p["read"]==c["final"]
    assert sha(b)==r["replay"]and pin(p["data"])==r["items"]
    profile=read(run.fit.folder(home,i,SOURCE)/"fit.json")["cfg"]["input"]
    assert all(c[k]==v for k,v in profile.items())
    model,_,receipt=load(home,i,SOURCE,profile)
    state=digest(model.state_dict())
    assert sum(q.numel()for q in model.parameters())==PARAMS==8578
    assert receipt["mark"]["hash"]==r["final"]and pin(receipt["cfg"])==p["course"]
    assert state==c["last"]
    return model,dict(model=state,last=r["final"],exam=r["exam"],input=profile)


def adjusted(x,ref):
    # Preserve exact zero. Equalisation is an observer intervention only.
    n=x.norm(dim=-1,keepdim=True)
    return x*(ref.norm(dim=-1,keepdim=True)/n.clamp_min(1.e-12))


def values(model,x,heard):
    # No role or answer enters here. Causal throughout.
    lane,_,_=run.m.inspect(model,x,heard,"both")
    base,_,_=run.m.inspect(model,x,heard,"uniform")
    return base,lane


def encoded(lex,records,device):
    ids=[tuple(lex.ids(q))for q in records]
    assert all(q and min(q)>=8 for q in ids)
    width=max(map(len,ids))
    return torch.tensor([(*v,*([0]*(width-len(v))))for v in ids],device=device)


def labels(lex,records,ids):
    # Privileged examiner. Identical repeated requests must have identical spans.
    forms={}
    for panel,_,q,u,v in cases.deck():
        if panel not in SIZES:continue
        assert forms.setdefault(q,(u,v))==(u,v)
    check=[cases.pack(lex,q,*forms[q])for q in records]
    width=ids.size(1)
    def matrix(k):
        return torch.tensor([(*v[k],*([0]*(width-len(v[k]))))for v in check],device=ids.device)
    assert torch.equal(ids,matrix(0))
    tag=matrix(1).eq(1)
    assert tag.any(1).all()and ids[tag].min()>=8
    return tag


def trace(author,model,records,ref):
    w=author.net.writer
    ids=encoded(author.lex,records,ref.device)
    x=w.goal.contacts(norm(w.embedding(ids)*math.sqrt(640.))).float().tanh()
    u,s=values(model,x,ids.ge(8))
    err=(u-ref).abs().amax(1)
    assert err.max()<=2.e-6,err.max()
    equal=adjusted(s,ref)
    # Labels are generated only after the two ordinary paths.
    j=labels(author.lex,records,ids)
    label=run.m.inspect(model,x,j,"uniform")[0]
    assert torch.isfinite(torch.stack([s,equal,label])).all()
    return dict(native=ref,uniform=u,select=s,equal=equal,label=label)


def currents(left,right):
    assert set(left)==set(right)==set(MODES)-{"other","donor"}
    return {**left,"donor":right["select"],"other":right["label"]}
