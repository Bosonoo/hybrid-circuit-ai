"""PAPERKEY and PAPERKEYR. Adapt the examiner of prior GLANCEBACK hits only.

Both sealed programs call mark on an old, already graded comparison record.
GLANCEBACK has exactly 22 initial decision readings rather than 35. Only the
hit is used from this call. Numerical padding of missing log fields happens
after validation, in the examiner only. No on-disk record or input is edited.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paperkey_run as first
from paperkey_run import read

prior=first.previous


def verified(home,j,d,part,row,load=read):
    result=prior(home,j,d,part,row,load)
    if result is None or part not in ("plain_own","last_own"):
        return result
    obj,text,path=result
    r=obj["record"]
    short=r["initial"]
    if len(short)==first.cell.EXTRA:
        extra=[0.]*(first.cell.LANES-len(short))
        r=dict(r,initial=[*short,*extra])
        return dict(obj,record=r),text,path
    assert not short and r["first"]<0
    return result


def activate():
    assert first.previous in (prior,verified)
    first.previous=verified


if __name__=="__main__":
    activate()
    assert sys.argv[1] in ("base","revision")
    study=first
    if sys.argv[1]=="revision":
        import paperkeyr_run as study
    study.run(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],sys.argv[6])
