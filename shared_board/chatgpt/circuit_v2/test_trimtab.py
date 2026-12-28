"""TRIMTAB. Endpoint parity, hidden-label isolation and control replay."""
from pathlib import Path
import sys,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import trimtab_run as r
from trimtab_run import study,cell,old,torch,fingerprint
from bulkhead_cell import pulse


@torch.no_grad()
def test(h,out,i):
    stack,head,control,stats=old.source(h,out,i)
    current,layer,s,reader,keep=stack
    new,_,record=study.load(h,i,"keep",current)
    controls={"words":r.train.load(h,i,"words")[0]}
    systems=r.systems(stack,controls,new)
    read=r.read(r.earlier.place(h,i)/"exam.json")
    orig=read["proof"]
    assert r.pin(orig)==read["stamp"]and orig["cfg"]["code"]==r.earlier.code()
    assert all(orig["cfg"][k]==v for k,v in stats.items())
    assert study.lock(current)==study.lock(new)!=study.lock(keep)
    terms=cell.original(current)
    assert fingerprint(new.state_dict())==record["log"][-1]["model"]
    samples=[old.plan(t,"later_once")[0]for t in r.deck()[48:60]]
    n=len(samples)
    bank=new.initial(n)
    topic=old.src.cell.inherited.empty(bank)
    reg=bank.new_zeros(n,64,64)
    for col in zip(*samples,strict=True):
        seen=s.lines(list(col))
        saved=fingerprint((bank,topic,reg))
        for alpha,base in ((1.,current),(0.,new),(.375,None)):
            level=bank.new_full((n,1),alpha)
            test=cell.Modulated(new,terms,level)
            if base is None:
                base=copy.deepcopy(new)
                for name,u in base.named_parameters():
                    u.lerp_(current.get_parameter(name),alpha)
                for u,v in zip(test.activity(seen),base.activity(seen),strict=True):
                    assert torch.allclose(u,v,rtol=2.e-5,atol=2.e-6)
            else:
                assert all(torch.equal(x,y)for x,y in zip(test.activity(seen),base.activity(seen),strict=True))
                control_mode="current"if alpha else "only"
                z,cov,_=old.cell.step(base,layer,reader,bank,seen,topic,reg,control_mode)
                v,a,_=cell.pulse(test,layer,reader,bank,seen,topic,reg,level,True)
                assert torch.equal(z[0],v[0])and torch.equal(cov,a)
        g=controls["words"](cell.currents(reader,seen)).sigmoid()
        x,c,log=pulse(new,layer,reader,bank,seen,topic,reg,g)
        y,f,note=cell.pulse(new,layer,reader,bank,seen,topic,reg,g,False)
        assert torch.equal(c,f)and torch.equal(x[0],y[0])
        assert all(torch.equal(log[k],note[k])for k in log)
        z,c,_=systems[1][-2].step(new,layer,reader,bank,seen,topic,reg,"both")
        assert fingerprint((bank,topic,reg))==saved
        assert z[0].isfinite().all()and z[0].abs().amax()<=1.
        bank,topic,reg=z[0],z[3],c
    tasks=[(p,j)for p in r.SCENES for j in range(48,96,12)]
    for key in (r.TRIALS[0],("later_once",48),("four",48),("revision",60)):
        a,b=[r.compare(systems,head,control,key,orig,tasks,rev)for rev in (False,True)]
        assert a==b
    t=("four",48)
    with r.selected(systems[1][1],("both",)):
        trials=r.deck()[48:60]
        a=old.visit(systems[1][0],trials,"four",control[t],False)
        # Examiner controls are deliberately nonsensical, but a free arm
        # receives only the same incoming message and continuous state.
        b=old.visit(systems[1][0],trials,"four",{},False)
        assert a==b
    print("TRIMTAB",i,"one, four, .375, previous and new contacts, stored controls and reverse checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    old.pa.fit.setup()
    test(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
