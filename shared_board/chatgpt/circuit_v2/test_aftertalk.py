"""AFTERTALK. Fabricated positive and negative histories for the examiner only."""
from pathlib import Path
import itertools
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import aftertalk_cases as task


def test():
    assert task.lock()=="84ccd59d5f268eba0b4aea041c4a48822427c62f6514033dc843ef8b7154a266"
    rows=[]
    for site,(topic,n,stage),form,role in itertools.product(task.SITES,task.CELLS,task.FORMS,task.ROLES):
        want=role=="original" and topic=="people" and n==8 and not site[0] and stage=="live"
        rows.append(dict(j=site[0],draw=site[1],variant=site[2],change=site[3],valid=1,pair=1,
            topic=topic,turns=n,test=stage,form=form,role=role,deny=int(not want),own=1,donor=int(want),
            voluntary=int(want),explicit=0,blank=int(not want),recent=0))
    z=task.measure(rows)
    assert z==task.measure(list(reversed(rows)))
    s=z["decision"]
    assert s["passed"]==1 and s["actual"]==8 and s["lost"]==s["transferred"]==8
    for k,v in (("lost",3),("added_at_loss",3),("recovered",2),("transferred",0),
                ("unnecessary_delta",2),("actual",6),("stale",1)):
        assert not task.gate(dict(s,**{k:v}))
    for x in rows:
        if x["role"]=="original":
            x.update(valid=0)
    assert not task.measure(rows)["decision"]["recovered"]
    print("One original contribution per fork, controls, transfer, and all gate boundaries verified.")


if __name__=="__main__":
    test()
