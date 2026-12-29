"""BACKLOT. Confirm the actual restarts and the matched exposure before resuming."""
from pathlib import Path
import sys,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backlot_train as b


def test(h,i):
    prior=b.snapshot(h,i,1)
    compact=b.compact.snapshot(h,i,"full",1)
    b.exposure(i,compact,prior)
    assert compact["cfg"]["first"]==prior["cfg"]["first"]
    assert b.pin(compact["cfg"])==prior["cfg"]["compact_config"]
    assert b.first.trial.check(i)==b.first.FRESH
    for key in ("samples","ticks","marked"):
        bad=copy.deepcopy(prior)
        bad["tape"][-1][key]=bad["tape"][-1][key]+1 if key!="samples"else "bad"
        try:b.exposure(i,compact,bad)
        except AssertionError:pass
        else:raise AssertionError("bad material was accepted")
    assert prior["total"]*1.25+180<=3600
    print("BACKLOT",i,"parents, material, start parity and attempts at substitution checked",
          prior["mark"]["file"][:12],compact["mark"]["file"][:12],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for s in sys.argv[2:]:test(Path(sys.argv[1]),int(s))
