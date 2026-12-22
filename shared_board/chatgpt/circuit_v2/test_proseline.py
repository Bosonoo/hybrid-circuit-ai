"""PROSELINE. Check tied failures, single failures and inability of perfect answers to fix story text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import proseline_scores as p


def test():
    a={k:1 for k in (*p.SKILL,*p.CONTENT,*p.ANSWERS,"long","long_done","stopped","screen","ready","complete")}
    a.update(words=1200,name_count=60,over=0,twin=0)
    b=dict(a,over=1,name_count=61,screen=0,ready=0,complete=0)
    c=dict(b,late=0,varied=0)
    d=dict(a,role=0,complete=0)
    e=dict(d,any_job=0)
    g=dict(b,words=1199,long=0,long_done=0)
    data=list(map(p.grade,(a,b,c,d,e,g)))
    z=p.count(data)
    m,y=p.divide(data)
    assert z["n"]==6 and z["long_done"]==5 and z["screen"]==3
    assert z["would"]==2 and z["complete"]==1
    assert sum(m.values())==2 and y["share"]["only"]==1 and y["share"]["shared60"]==80
    assert y["varied"]["shared60"]==y["late"]["shared60"]==20
    assert sum(u["shared60"] for u in y.values())==120
    print("PROSELINE exact counts and failure shares verified")


if __name__=="__main__":
    test()
