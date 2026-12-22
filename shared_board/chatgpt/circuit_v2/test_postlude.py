"""Mechanical gates must agree with the archived ordinary decision."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from postlude_scores import switches,reason


def test():
    b=dict(own=0,start=1,aside=1,same=1,reached=1,deny=0,called=0,forced=1)
    for x in (0,1):
        for y in (0,1):
            for z in (0,1):
                v=[.98,.01,.01,x,0,1,0,1,1-y,4,x*y*z,x*y,1-z,0,1]
                action,rec=switches(v,3 if x*y*z else 0)
                assert action==dict(original=x*y*z,echo_off=x*y,hold_off=x*z,positive=y*z,mandatory=1)
                if not x*y*z:
                    assert reason(b,rec,1)==("drive" if not x else "correction" if not y else "echo")
                assert reason(b,rec,0)=="unavailable"
                assert reason(dict(b,forced=0),rec,1)=="failed_even_with_access"
                assert reason(dict(b,deny=1,called=1),rec,1)=="spoiled"
                changed=v[:]
                changed[:3]=[.01,.01,.98]
                assert not any(switches(changed,2)[0].values())
    print("POSTLUDE eight combinations, refused route, unavailable page, missed continuation OK")


if __name__=="__main__":
    test()
