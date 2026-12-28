"""Check paired teacher prefixes and tied decisions without opening a model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from understudy_prefix import choices,prefix,one
from understudy_run import seal,TEST,ARMS
from understudy_report import report


def run():
    assert seal()==TEST
    a=[10,12,13,3];b=[10,12,14,11,3]
    assert choices([a,b])==([b,a],[2,2])
    assert prefix(a,b)==2 and prefix(a,a)==4 and prefix([],b)==0
    p=[[v,v,v,-1.,-1.,1,.2]for v in a]
    x=one(p,a,b,2)
    assert x["tied"]and not x["lead"]and x["leading"]==4 and x["complete"]
    p[2]=[12,12,13,-4.,-5.,2,2.]
    y=one(p,a,b,2)
    assert y["lead"]and not y["top"]and y["direct"]and y["open_ok"]and y["later"]==1
    p[0][0]=3
    y=one(p,a,b,2)
    assert not y["open_ok"]and not y["leading"]and y["correct"]==2
    assert len(ARMS)==3
    print("UNDERSTUDY fixed deck, paired prefixes, tied preference and early stop")


if __name__=="__main__":run()
