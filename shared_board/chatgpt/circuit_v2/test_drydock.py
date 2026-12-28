"""DRYDOCK. Known-control, cold-start, swap, no-op and tamper checks."""
from pathlib import Path
import sys,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import drydock_run as d


@d.torch.no_grad()
def test(h,o):
    i=1
    original=d.reference(h,i)
    stack,head,control,stats=d.old.source(h,o,i)
    assert all(original["cfg"][k]==v for k,v in stats.items())
    controls={a:d.train.load(h,i,a)[0]for a in d.train.ARMS}
    assert d.fingerprint({k:v.state_dict()for k,v in controls.items()})==original["cfg"]["gates"]
    f,layer,s,reader,keep=stack
    bank=f.initial(12)
    topic=d.old.src.cell.inherited.empty(bank)
    reg=bank.new_zeros(12,64,64)
    phrase=s.lines(["Where is the clock?"]*12)
    state=d.fingerprint((bank,topic,reg))
    with d.selected(controls):
        old=d.old.cell.step(keep,layer,reader,bank,phrase,topic,reg,"words")
        for m in ("bank","register","shifted","support"):
            v=d.old.cell.step(keep,layer,reader,bank,phrase,topic,reg,m)
            assert d.torch.equal(old[0][1][0],v[0][1][0])
            assert d.torch.equal(old[0][1][1],v[0][1][1])
            assert d.torch.equal(old[0][0],v[0][0])and d.torch.equal(old[1],v[1])
        assert state==d.fingerprint((bank,topic,reg))
        group=d.old.state(stack,head,*d.TRIALS[0],False)
        assert all(group[a]==original["relations"][0][a]for a in d.PRIOR)
        assert all(group[a]==group["words"]for a in d.READS)
        for p in ("later_once","four","revision"):
            a=d.old.visit(stack,d.deck()[48:60],p,control[p,48],False)
            b=d.old.visit(stack,d.deck()[48:60],p,control[p,48],True)
            assert a==b
            d.check(a)
            ref=original["data"][4*d.SCENES.index(p)]
            assert all(a[k][m]==ref[k][m]for k in ("cases","activity")for m in d.PRIOR)
            for k in ("state","final","tool","bad"):
                spoof=copy.deepcopy(a)
                who=spoof["cases"]["register"]
                if k in who:who[k]="0"*64
                else:who["examples"][0][k]=2
                try:d.check(spoof)
                except AssertionError:continue
                raise AssertionError(k)
    print("DRYDOCK cold start, one path, three panels, reverse and tamper checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    d.pa.fit.setup()
    test(*map(Path,sys.argv[1:3]))
