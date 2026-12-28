"""BRIDLE. Applicability labels are used at practice only."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicket_cases import FIRST,course,pin,exam
from hasp_cases import batches,SPECIAL
MODES=("true","shuffle")
RATES={"quick":.80,"long":.96}
ARMS=tuple(speed+"_"+a for speed in RATES for a in MODES)
OLD="bind_paired"


def target(i,shuffle):
    y=[int(t>=FIRST and bool(e[1]))for t,e in enumerate(course(i,"weave"))]
    assert len(y)==5760 and sum(y)==SPECIAL==1536
    if shuffle:random.Random(2819421+i).shuffle(y)
    return y


def audit():
    for i in (1,2,3):
        a,b=[target(i,f)for f in (False,True)]
        assert a!=b and sorted(a)==sorted(b)
        assert sum(a[k]and b[k]for k in range(len(a)))<500
        assert not {q[0]for q in course(i,"weave")}&{p[2]for p in exam()}
        print("BRIDLE",i,pin(a),pin(b))
