"""STORYGLASS. Blind split, timing null, controls and labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyglass_run as run
from storyglass_run import task as c,cell,np

def test():
    assert run.LOCK==c.lock() and len(run.ORDERS)==32
    assert all(not c.f.transfer(a) for a,b,t in run.ORDERS[:16])
    assert all(c.f.transfer(a) for a,b,t in run.ORDERS[16:])
    rows=[dict(panel=p,j=j,draw=d,held=1,kind="next") for p in c.SPLIT[1]
                        for j in range(12) for d in range(2)]
    z=[dict(go=q["draw"],potential=q["draw"]) for q in rows]
    r=c.timing(rows,z)
    assert r["extreme"]==1 and r["flips"]==4096 and r["gap"]==24
    for u in z:
        u["go"]=1
    assert c.timing(rows,z)["extreme"]==4096
    item=dict(job="runner",item="charm")
    def grade(text,end="end"):
        out=dict(text=text,reason=end,ids=[8,3],blocked=0)
        return c.grade(item,"next",out,"Mel","Kai"," mel had a charm "," kai went home ")
    assert grade("Tomorrow Mel will return.")["hit"]==1
    assert grade("Mel had a charm.")["hit"]==0
    assert grade("Tomorrow Mel sees Kai.")["hit"]==0
    assert grade("Tomorrow Kai will return.")["other"]==1
    assert grade("The Melvin family travelled today.")["hit"]==0
    assert grade("Tomorrow Mel will return.","limit")["hit"]==0
    assert grade("She could finally return.")["pronoun"]==1
    x=np.random.default_rng(1).normal(size=(64,7))
    y=np.tile([-1.,1.],32)
    fit=cell.adjust(x,y,y,35)
    out=cell.choice(x,y,-y,fit,y)
    assert all(v["choose"]*m>0>v["exchange"]*m for v,m in zip(out,y,strict=True))
    assert all(set(v)==set(c.RULES) for v in out)
    print("STORYGLASS",run.LOCK)

if __name__=="__main__":
    test()
