"""CROSSLEAF. Check controls on independent files before any trial."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossleaf_cases as c


def test():
    roots={(0,0):{"document":"Ace of gold"+" "*300+"end here now"},
           (0,1):{"document":"New pen size"+" "*300+"top three last"}}
    assert c.evidence(roots,0,0,"blank")==""
    assert c.evidence(roots,0,0,"base")==c.evidence(roots,0,0,"own")
    assert c.evidence(roots,0,0,"peer")==roots[0,1]["document"]
    assert [c.expected(roots[0,1]["document"],q) for q in range(6)]==[
           "new","pen","size","top","three","last"]
    data={e:dict(own=int(e[-1]=="own"),delivered=int(e[-1] in ("own","peer")),
                 look=1,submitted=1,file=1,inspection=1,different=1,
                 quiet_ok=int(e[2]==3),violation=0) for e in c.EDGES}
    ok=c.totals(data)
    assert ok["passed"] and ok["quiet"]==8
    assert all(x["strict"]==24 for x in ok["rows"])
    for k,v in data.items():
        if k[2]==1 and k[4]=="blank":
            v["own"]=1
    assert c.totals(data)["passed"]==0
    for k,v in data.items():
        if k[2]==1 and k[4]=="blank":
            v["own"]=0
        if k[2]==2 and k[4]=="peer":
            v["delivered"]=0
    assert c.totals(data)["passed"]==0
    for k,v in data.items():
        if k[2]==2 and k[4]=="peer":
            v["delivered"]=1
    assert c.totals(data)==ok
    data[c.EDGES[-1]]["violation"]=1
    assert not c.totals(data)["passed"]
    data[c.EDGES[-1]]["violation"]=0
    data[c.EDGES[-1]]["quiet_ok"]=0
    assert not c.totals(data)["passed"]
    print("CROSSLEAF own, alternate, blank, silence and harm controls passed")


if __name__=="__main__":
    test()
