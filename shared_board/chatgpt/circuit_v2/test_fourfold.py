"""FOURFOLD. Synthetic authority, rival, missed-start and retention checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourfold_counts as c
from fourfold_counts import deck,pin,STYLES,cross,masks


def panel():
    data=[]
    for p,keys in (("old",STYLES),("transfer",deck.other.KEYS),("fresh",deck.course.KEYS),("confirm",deck.KEYS)):
        for j,k in enumerate(keys):
            if p=="old":msgs=[[t for group in row for t in group]for row in cross(k,"held")]
            elif p=="fresh":msgs=deck.course.held(*k)
            elif p=="confirm":msgs=deck.held(*k)
            else:msgs=deck.other.task(*k)
            for a in c.ARMS:
                y=[]
                for n in range(4):
                    active=n%2
                    if p=="confirm":
                        if a=="crossed":active=0
                        if a=="rotate"and j<16:active=2
                        if a in ("together","shift")and j<8:active=1-n%2
                    y.append([[active,7,7-14*active]for _ in range(24)])
                row=dict(seed=1,panel=p,arm=a,index=j,readout=pin(y),text=pin(msgs),signals=pin(j),**masks(y))
                row.update({f"p{n}_{r}_{l}":t for n,col in enumerate(y)for r,pos in enumerate(col)
                            for l,t in enumerate(pos)})
                data.append(row)
    return data


def verify():
    data=panel()
    result=c.assess(1,data)
    group={t["arm"]:t for t in result["gates"]}
    target=group["equal"]
    assert target["confirm"]==120 and target["new"]==40
    assert target["passed"]==1 and target["period"]==target["comma"]==960
    assert group["crossed"]["confirm"]==0 and group["crossed"]["confirm_unsafe"]==1920
    assert group["rotate"]["confirm"]==72 and group["together"]["confirm"]==96
    assert group["rotate"]["confirm_unsafe"]==768
    effects={q["factor"]:q["supports"]for q in result["effects"]}
    assert effects==dict(rotate=1,together=1,equal=1)
    x=next(t for t in data if t["arm"]=="equal"and t["panel"]=="confirm")
    x["p1_0_0"]=3
    try:c.assess(1,data)
    except AssertionError:pass
    else:raise AssertionError("undetected result change")
    print("FOURFOLD synthetic outcomes, missed commands, signed decisions and wrong routes passed")


def model():
    import fourfold_fit as train
    from fourfold_material import merged,select,torch,LOCK,view
    assert list(view("change"))==list(range(16))
    assert LOCK==deck.audit()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for i in (1,2,3):
        order=train.stream(i)*4
        train.check_exposure(i,dict(rows=[dict(batch=k,mirror=(j//128)%2)for j,k in enumerate(order)]))
    init=train.cell.create(1,"middlecov")
    for w in range(2):
        views=[deck.course.batch(1,0,w,"crossed"),deck.alternate(1,0,w)]
        def fake(j,group):
            n=torch.tensor([len(deck.words(t))for t,y in group])
            mask=torch.arange(n.max())[None,:]<n[:,None]
            zs=torch.randn(32,n.max(),136)
            zs[:,:,0]=torch.arange(32)[:,None]+32*j
            return zs,mask
        source=merged(fake(0,views[0]),fake(1,views[1]),1,0,w)
        for a in deck.ARMS:
            for m in (0,1):
                x,v=select(source,a,m)
                ix=x[:,0,0].long().tolist()
                labels=[views[j//32][j%32][1]for j in ix]
                assert labels==[0,1]*16 and len(set(ix))==32
                if a!="rotate":
                    assert all(ix[j+16]==ix[j]+32 for j in deck.QUOTED[:8])
                out=init((x,None,v))[0]
                cost=train.signed(out,a)
                if a in ("equal","shift"):
                    assert cost>0 and cost.requires_grad
                    init.zero_grad()
                    cost.backward()
                    assert torch.isfinite(init.local.weight.grad).all()
                else:assert cost==0
    levels=torch.zeros(32,4)
    for j in deck.QUOTED:levels[j,0]=j%16
    assert train.signed(levels,"equal")==0 and train.signed(levels,"shift")>0
    levels[18,0]+=2
    assert train.signed(levels,"equal")==.0625
    print("FOURFOLD balanced schedules, padded packets, change loss and gradients passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
    print(deck.audit())
    if sys.argv[1:]!=["tables"]:model()
