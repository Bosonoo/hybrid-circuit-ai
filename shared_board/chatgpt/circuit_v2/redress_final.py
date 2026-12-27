"""Run the unchanged frozen REDRESS comparisons on the archived end of BLUELIFT."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import redress_frozen as trial
from redress_frozen import sw,w

SOURCE=trial.checked_source
METHOD=trial.methods


def methods():
    return dict(METHOD(),redress_final=w.digest(Path(__file__)))


def checked_source(src,out,i,which,fetch=False):
    if which!="bluelift":return SOURCE(src,out,i,which,fetch)
    assert i==1
    n=28671
    d=sw.place(src,i,which,n)
    a=w.read(d/"exam.json")["proof"]
    assert a==w.read(d/"repeat.json")["proof"] and a["code"]=={
            k:w.digest(Path(sw.__file__).with_name(k+".py"))for k in sw.CODE}
    original=w.read(d/"answers.json")
    assert w.digest(d/"answers.json")==a["tape"] and a["step"]==n and a["arm"]==which
    if fetch:
        net,ref=sw.obtain(src,i,which,n)
        assert ref==a["original"]
        assert sum(v.numel()for v in net.parameters())==w.AMOUNT and w.flat(net)==a["writer"]
    return (net.eval().requires_grad_(False)if fetch else None),original,a["writer"],w.digest(d/"exam.json")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==4
    # Private input loader and provenance only. Identical experiment and code path.
    trial.checked_source=checked_source
    trial.methods=methods
    trial.run(Path(sys.argv[1]),Path(sys.argv[2]),1,"bluelift",sys.argv[3])
