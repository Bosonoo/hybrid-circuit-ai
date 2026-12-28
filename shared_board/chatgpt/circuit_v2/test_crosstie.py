"""CROSSTIE. Quiet ties, wrong non-quiet choices and open intervals."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosstie_counts import contrast,simultaneous


def check():
    def score(s):return [-6.,0.,s,-5.]
    def case(first,later,k=0):return contrast([score(first),score(later),score(later-.1)],k)
    ok=case(2.,-2.)
    slow=case(-1.,-3.)
    jump=case(4.,3.)
    assert ok["actual"]and ok["possible"]
    assert not slow["actual"]and slow["possible"]and jump["possible"]
    assert not case(2.,-2.,1)["possible"]
    assert not case(.01,.01)["possible"]and not case(.01,.009998)["possible"]
    assert simultaneous([ok,slow,jump])==2
    assert simultaneous([case(1.,0.),case(2.,.999998)])==1
    assert simultaneous([case(1.,0.),case(2.,.999997)])==2
    print("CROSSTIE open intervals and ties verified")


if __name__=="__main__":check()
