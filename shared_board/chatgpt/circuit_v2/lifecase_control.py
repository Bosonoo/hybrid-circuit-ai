"""Select the eight-matrix GRU pack in its own process. Identical graders."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lifecase_gru as gru
import lifecase_run as original

first=original.stages


def stages():
    return dict(first(),**{k:original.digest(Path(__file__).with_name(k+".py"))
                             for k in ("lifecase_gru","lifecase_control")})


def main(h,study,i,args):
    import gatehouse_run as lesson
    import gatehouse_visit as visit
    a="bareequalres"
    assert study in ("pack","lesson","visit") and i in (1,2,3)
    original.l=gru
    original.stages=stages
    lesson.l=gru
    visit.l=gru
    if study=="pack":
        original.run(h,a,i,*args)
    elif study=="lesson":
        lesson.run(h,a,i,*args)
    else:
        visit.run(h,a,i,*args)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4:])
