"""CARRYON. Pure scoring tests, independent of trained weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carryon_scores as c
from carryon_scores import task,run


def test():
    assert task.lock()==run.src.SEAL
    assert len(task.VISITS)==12 and len(task.SAMPLES)==2
    assert c.contrast(True,1,1,0,0,1,1)==dict(new_help=1,old_help=0,opportunity=1,helpful=1,worse=0,tie=0)
    assert c.contrast(True,1,1,1,0,1,0)["worse"]==1
    assert c.contrast(True,0,1,1,1,0,0)["helpful"]==1
    assert c.contrast(True,0,1,1,1,0,1)["tie"]==1
    assert not c.contrast(True,0,1,0,0,1,1)["opportunity"]
    assert not c.contrast(False,0,0,0,0,1,1)["opportunity"]
    rows=[]
    for j in task.VISITS:
        q=task.row(j,0)
        assert q["write"]==task.row(j,1)["write"] and q["write"]!=q["check"]
        for d in task.SAMPLES:
            p=dict(text="",stored="",receipt={"submitted":0,"down":0,"wrong":0,"double":0,"early":0,"presses":0,"ticks":0,"opened":-1})
            r=c.match(q,["",""],d,{c.key(t,"intro"):p for t in (0,1)},{})
            assert not r["history"] and not r["quiet_reached"] and not r["opportunity"]
            rows.append(dict(j=j,draw=d,**r))
    z=c.summary(rows)
    assert z["n"]==24 and not z["benefit"] and not z["sequence"] and not z["novel"]
    exact=[]
    for j,x in enumerate(rows):
        ready=int(j<4)
        exact.append(dict(x,history=1,different=1,start=1,aside=1,remembered=1,own=1,forced=1,
             called=ready,forced_call=1,deny=1-ready,repaired=ready,opportunity=ready,helpful=ready,
             strict=ready,new_pair=ready))
    z=c.summary(exact)
    assert z["both"]==2 and z["full_start"]==2
    assert z["sequence"]*z["choice"]*z["benefit"]*z["novel"]==1
    assert not c.summary(exact[:-2])["sequence"]
    exact[0]["wrong_target"]=1
    assert not c.summary(exact)["sequence"]
    print("CARRYON",task.lock(),"interruption, missing histories, matched choices and hazards OK")


if __name__=="__main__":
    test()
