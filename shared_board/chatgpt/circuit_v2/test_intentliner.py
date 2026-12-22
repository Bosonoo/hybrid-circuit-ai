"""INTENTLINER. State routing, aggregate thresholds and receipt controls."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from intentliner_run import cases,exchange,old,setup,LOCK,N,previous


def test():
    assert cases.lock()==LOCK
    torch.set_num_threads(1)
    torch.manual_seed(250)
    def block(*widths):
        return tuple(torch.randn(N,w) for w in widths)
    def dummy(a):
        return (block(20,20),block(20,20))+((block(6144,1),block(6144,32))
                if a=="onceballadlarge" else ())+(block(128,128,1)+(torch.ones(N,1),),block(128,128,1,1))
    for a in old.PARENTS:
        source=dummy(a)
        f=old.fingerprint(source)
        for k in cases.levels(a):
            t=exchange(source,k,a)
            assert all(t1.data_ptr()!=t2.data_ptr() for row,root in zip(t,source,strict=True)
                       for t1,t2 in zip(row,root,strict=True))
            assert old.fingerprint(source)==f
            if k=="ordinary":
                assert f==old.fingerprint(t)
            if k=="request":
                assert old.fingerprint(t)==old.fingerprint(previous.control(source,"other"))
            if k=="full":
                assert all(torch.equal(v.roll(-4,0),w) for row,z in zip(source,t,strict=True)
                                  for v,w in zip(row,z,strict=True))
            if k=="core":
                assert torch.equal(t[0][0],source[0][0].roll(-4,0)) and torch.equal(t[2][0],source[2][0])
            if k in ("rivet","rolling","banks"):
                assert old.fingerprint(exchange(t,"except_"+k,a))==old.fingerprint(exchange(source,"full",a))
        def make(row):
            return dict(ids=[12],reason="end",text="Lola the {job} saw the {item}.".format(**row),blocked=0)
        target="reversed"
        for j in range(N):
            inp=make(cases.assignment(target,j))
            assert cases.grade(target,j,inp)["success"] and cases.grade(target,(j-4)%N,inp)["donor"]
        def block_data(n):
            def shots(l,d):
                flip=l in ("full","rolling")
                return dict(draw=d,individual=list(range(N)),marks=[dict(success=int(not flip),
                     donor=int(flip and j+N*d<n)) for j in range(N)])
            return {p:{k:[shots(k,d) for d in (0,1)] for k in cases.levels(a)} for p in cases.PANELS}
        good=cases.summarize(block_data(8),a)["decision"]
        assert good["positive"] and not cases.summarize(block_data(7),a)["decision"]["positive"]
        if a=="onceballadlarge":
            assert good["dominant_rolling"] and not good["dominant_rivet"]
        if len(sys.argv)>1:
            cfg=setup(Path(sys.argv[1]),a,1)
            print(a,cfg["size"],len(cfg["levels"]))
    print("Exchange, donor, holder and decision checks passed",LOCK)


if __name__=="__main__":
    test()
