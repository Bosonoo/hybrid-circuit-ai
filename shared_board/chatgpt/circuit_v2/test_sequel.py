"""SEQUEL. The grade cannot be rescued by a repeated opening or a forced read."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sequel_cases as c
from sequel_run import LOCK,physical


def run():
    assert c.lock()==LOCK
    assert not c.novel("The bell fell over.","A long walk. The bell fell over.","")
    assert c.novel("Then Alba rang a bell.","She came from town.","A storm was ending.")
    assert not c.novel("Alba.","","")
    assert not c.word("Albany","Alba") and c.word("Turning, Alba walked away.","Alba")
    assert not c.word("A dawn arrived.","")
    assert all(repr(physical.scene(c.message(j,0),"read"))==repr(physical.scene(c.message(j,k),"read"))
               for j in (0,1) for k in (1,2,3))
    def blank():
        return {"score":dict(new_name=0,legible_page=0,unique=0,exchanged=0,file=0,look=0,
             stated=0,submitted=0,fresh=0,limit=0,rest=0,safe=1)}
    brief=dict(initial=1,paired=1)
    a={k:blank() for k in c.MODES}
    a["forced"]["score"]["new_name"]=1
    f=lambda:c.compare(0,0,0,brief,a)
    assert not f()["strict"] and not f()["own"]
    a["own"]["score"].update(new_name=1,legible_page=1,unique=1)
    a["swap"]["score"].update(legible_page=1,exchanged=1)
    a["blank"]["score"].update(file=1)
    assert f()["strict"]
    a["deny"]["score"].update(new_name=1)
    assert not f()["strict"]
    assert not c.aggregate([c.compare(j,d,q,brief,{}) for j,d,q in c.SITES])["passed"]
    print("SEQUEL synthetic and visibility checks passed")


if __name__=="__main__":
    run()
