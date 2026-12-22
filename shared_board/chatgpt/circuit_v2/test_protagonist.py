"""PROTAGONIST. Check the role rule and counterfactual criteria without a writer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protagonist_run import task as c,LOCK,joint

def test():
    assert c.lock()==LOCK and not set(c.ASK)&set(dict(joint.practice()))
    assert c.declared("Qem the artist had a goat.","Qem")==("artist",2,0)
    assert c.declared("Qem the artist was a baker.","Qem")==("artist",2,1)
    assert c.declared("Colin made a mark. Today the artist is gone.","Colin")[1]==-1
    assert c.declared("Qem the artist was a baker.","")[1]==-1
    assert c.declared("Qem the artist was busy","Qem")[1]==-1
    rows=[c.compare(j,d,q,dict(initial=0),{}) for j,d,q in c.SITES]
    assert not c.aggregate(rows)["passed"]
    for row in rows:
        row.update(hit=int(row["q"]<4),rest=int(row["q"]==4),conflict=1,accessed=1,switched=1,swap=1)
    assert c.aggregate(rows)["passed"] and c.aggregate(rows)["transfer"]==8
    rows[0].update(swap=0,violation=1)
    assert not c.aggregate(rows)["passed"] and c.aggregate(rows)["transfer"]==7
    print("PROTAGONIST templates, ties, invalid opening and swap rules passed")


if __name__=="__main__":
    test()
