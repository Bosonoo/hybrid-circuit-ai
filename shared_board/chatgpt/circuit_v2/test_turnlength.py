"""Regression and decision isolation tests on TURNLENGTH."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnlength as run
import secondglance as source


def test():
    for q in range(1,13):
        assert run.decide(1,q)==int(q>=8)
        assert run.decide(0,q)==run.decide(-.5,q)==0
    for x in [0,-1,13,10.4]:
        try:
            run.decide(1,x)
        except AssertionError:
            continue
        raise AssertionError("bad count")
    assert run.tail([0]*12)==4096 and run.tail([1]*12)==1
    assert run.tail([1,-1]+[0]*10)==3072


def verify():
    data=run.public()
    for new in (False,True):
        for who,m in run.material(run.ROOT,new).items():
            t,z,a=run.results(m)
            assert len(m)==192 and len(a)==192
            raw="raw" if new else "choose"
            for k in run.TRIALS:
                r=m[k]
                assert a[k]["earlier"]==int(r["levels"][raw]>0)
                assert a[k]["duration"]<=a[k]["earlier"]
                assert a[k]["duration"]<=a[k]["duration_alone"]
                assert a[k]["all"] and not a[k]["never"]
                # Alter examiner's strictness and length status. Cannot change decisions.
                r["long"]=1-r["long"]
            assert a==run.schedule(m)
            assert t["all","all"]["go"]==192
            assert t["plain","never"]["go"]==0
            assert t["all","duration"]["go"]==sum(t[g,"duration"]["go"] for g in run.Q)
            assert z["extreme"]<=4096 and z["extreme"]>0
            if not new:
                base=[r for r in source.rows(run.ROOT,"storyglass_paired") if source.subject(r)==who]
                assert len(base)==1
                assert run.flip(m,a,"earlier")==tuple(int(base[0][k]) for k in ("gap","extreme"))
    print(len(data["verdict"]),"matched sets audited")


if __name__=="__main__":
    test()
    if "--public" in sys.argv:
        verify()
    print("TURNLENGTH passed")
