"""CHORUS. Synthetic chronology, crossed decisions, evaluation independence and gradients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_counts as c
from chorus_counts import deck,pin,STYLES
from fourfold_counts import cross,masks


def panel():
    data=[]
    for p,keys in (("old",STYLES),("transfer",deck.other.KEYS),("fresh",deck.course.KEYS),("confirm",deck.prior.KEYS),("new",deck.KEYS)):
        for j,k in enumerate(keys):
            if p=="old":msgs=[[t for group in row for t in group]for row in cross(k,"held")]
            elif p=="fresh":msgs=deck.course.held(*k)
            elif p=="confirm":msgs=deck.prior.held(*k)
            elif p=="new":msgs=deck.held(*k)
            else:msgs=deck.other.task(*k)
            for a in c.ARMS:
                y=[]
                for n in range(4):
                    active=n%2
                    if p=="new":
                        if a=="together":active=0
                        if a=="permuted"and j<16:active=2
                        if a in ("voice","verb","apart")and j<8:active=1-n%2
                    y.append([[active,7,7-14*active]for _ in range(24)])
                row=dict(seed=1,panel=p,arm=a,index=j,readout=pin(y),text=pin(msgs),signals=pin(j),**masks(y))
                row.update({f"p{n}_{r}_{l}":t for n,col in enumerate(y)for r,pos in enumerate(col)
                            for l,t in enumerate(pos)})
                data.append(row)
    return data


def verify():
    data=panel()
    result=c.assess(1,data)
    group={t["arm"]:t for t in result["gates"]if t["stage"]=="additional"}
    assert group["linked"]["passed"]==1 and group["linked"]["new"]==40
    assert group["together"]["confirm"]==0 and group["together"]["confirm_unsafe"]==1920
    assert group["permuted"]["confirm"]==72 and group["voice"]["confirm"]==96
    assert group["permuted"]["confirm_unsafe"]==768
    assert result["effects"]==[dict(seed=1,linked=1,aligned=1)]
    assert all(t["introduced"]==0 and t["original_gain"]==0 for t in result["contrasts"])
    a=next(k for k in data if k["arm"]=="linked"and k["panel"]=="confirm")
    a["p1_0_0"]=3
    try:c.assess(1,data)
    except AssertionError:pass
    else:raise AssertionError("modified panel accepted")
    print("CHORUS synthetic decisions passed")


def model():
    import chorus_fit as train
    from loom_cell import Surface,BODY,META
    from chorus_fit import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert train.LOCK==deck.audit()
    assert train.ARMS==c.ARMS[1:]
    for seed,k,w,m in ((1,1,0,1),(2,2,0,0),(3,127,1,1)):
        actor=train.cell.create(seed,"middlecov")
        initial=train.fingerprint(actor.state_dict())
        lesson=deck.prior.material(seed,k,w,m,"together")
        labels=train.spans(seed,k,w,m)
        size=torch.tensor(labels[0])
        x=torch.randn(32,int(size.max()+2),136)
        mask=torch.arange(x.size(1))[None,:]<size[:,None]
        for j,(s,_)in enumerate(lesson):
            tokens=Surface.parse(s)
            assert len(tokens)==size[j]
            x[j,:len(tokens),BODY:BODY+META]=torch.tensor([h[1]for h in tokens])
        obs=x,None,mask
        original=actor(obs)[0]
        for arm in train.ARMS:
            helper,a,b=train.teach(actor,obs,arm,labels)
            assert helper.isfinite()and 0<helper<9
            train.verify_gradient(actor,a,b,arm)
            flip=labels[:4]+tuple(1-y for y in labels[4:])
            other=train.teach(actor,obs,arm,flip)
            assert abs(float((other[0]-helper).detach()))>1.e-6
            assert torch.equal(original,actor(obs)[0])
            actor.zero_grad()
            helper.backward()
            g=actor.local.weight.grad
            assert not g[4:24].count_nonzero() and not g[32:].count_nonzero()
            assert bool(g[:4].count_nonzero())==(arm!="verb")
            assert bool(g[24:28].count_nonzero())==(arm not in ("voice","apart"))
            assert bool(g[28:32].count_nonzero())==(arm=="apart")
            assert all(p.grad is None for name,p in actor.named_parameters()if not name.startswith("local."))
        assert initial==train.fingerprint(actor.state_dict())
    print("CHORUS role, command, gradients, tampered labels and unchanged ordinary inference passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
    if sys.argv[1:]!=["tables"]:model()
