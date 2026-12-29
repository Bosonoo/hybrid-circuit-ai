"""FORESTAGE. Verify matched material independently of training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_train as f
import forestage_loss as report
from playroom_train import teach
from playroom_world import ITEMS


def test(h,i):
    assert f.trial.seal()==f.FRESH
    ref=f.anchor(h,i)
    compact,updates=report.course(h,i,"compact")
    assert compact==next(q for q in report.previous("fits","longkeel")if q["seed"]==i and q["arm"]=="twelve")
    assert updates==[q for q in report.previous("steps","longkeel")if q["seed"]==i and q["arm"]=="twelve"]
    assert f.proof(i,"compact")[1:]==f.proof(i,"broad")[1:]
    assert compact["course"]==ref["cfg"]["course"]==f.proof(i,"compact")[0]
    lex=f.sites.Lexicon(h,i)
    for group in f.trial.PANELS:
        for x in f.trial.tests(group):
            for k in ("start","ask","later"):assert lex.decode(lex.ids(x[k]))==x[k]
    used=f.sites.plan(i)
    assert len(used)==168 and len(ITEMS)==12

    class Capture:
        def lines(self,lines):
            self.visible=lines
            return (f.torch.ones(len(lines)),)

    capture=Capture()
    for j in (1,min(used),max(used)):
        u=teach.packet(i,j,lex,capture,"cpu","aligned")
        before=capture.visible
        v=f.packet(i,j,lex,capture,"cpu","compact")
        assert f.fingerprint(u)==f.fingerprint(v)and capture.visible==before
        check=f.packet(i,j,lex,capture,"cpu","broad")
        a,b,t,y,g=check[1]
        assert check[0].shape==u[0].shape and f.torch.equal(check[0][a,b+1],y)
        assert not (y==-100).any()and f.torch.equal(g[g>0],u[1][-1][u[1][-1]>0])
        assert check[3][0]==f.pin(f.sites.batch(i,j,"broad"))
        if j==1:assert f.fingerprint(u)==f.fingerprint(check)
        else:
            assert sum(x!=z for x,z in zip(before,capture.visible,strict=True))==2
            for k in (0,1,4,5,6,7):assert f.torch.equal(u[0][k],check[0][k])
    print("FORESTAGE",i,"exposure, control, account and target alignment checked",flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    f.torch.set_num_threads(1)
    for i in sys.argv[2:]:test(Path(sys.argv[1]),int(i))
