"""Boundary, prefix and public receipt checks."""
from pathlib import Path
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lastclause_scores as s

LOCK="c83fd322cd77aa67e09f930aeebb5aca5114d3c7ff8e1caa50d46bf8fb22f470"


def test_marks():
    assert s.c.lock()==LOCK
    model,stamp=s.model()
    for ids in ([9,10,110],[10,35,300,9,36],[22,8,9,8,12,312,220]):
        drives,marks=s.trace(model,ids,{10,8})
        for j,v in enumerate(drives):
            assert v==model.drive(ids[:j+1])
        z=s.sample(drives,marks)
        assert z["pieces"]>=max(z.values()) and z["whole"]<=min(z.values())
    raw=s.sample([.1,.8,-.3,-.4,.3,.5], [2,6])
    assert raw==dict(whole=.5,punctuation=.8,even=.5,pieces=.8)
    assert s.sample([.1],[1])["even"]==.1
    print("Contact",stamp)
    matches=[q for p in s.ROOT.glob("flyleafr_practice_*.csv") for q in csv.DictReader(
        p.read_text(encoding="utf8").splitlines()) if q["mode"]=="ordered"]
    assert matches and all(x["contact"]==stamp for x in matches)
    print("Ordered weights agree",len(matches))


if __name__=="__main__":
    test_marks()
    if "--public" in sys.argv:
        s.publish(False)
