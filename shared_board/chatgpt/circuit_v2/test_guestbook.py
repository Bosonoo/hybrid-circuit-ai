"""GUESTBOOK. Arithmetic checks with dummy new answers only, confined to memory."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestbook_counts import total,rows,pin,FIELDS,SETS,PANELS,ARMS,setup,digest


def test():
    i=1
    old,=[r for r in rows("writers","playhouse")if r["arm"]=="linked"and r["seed"]==i]
    practice,=[q for q in rows("runs","nameplate")if q["arm"]=="vary"and q["seed"]==i]
    previous=[q for q in rows("answers","playhouse")if q["arm"]=="linked"and q["seed"]==i]
    visits=[]
    items=[]
    writers=[]
    for a in ARMS:
        same=[dict(q,arm=a)for q in previous]
        data=[]
        for d in SETS:
            for panel in PANELS:
                for j in range(48):
                    case=setup(d,panel,j)
                    assert len(case["lines"])==case["first"]+4
                    known=panel!="unknown"
                    active=int(known and (a=="settle"or panel=="ordinary"))
                    q={k:0 for k in FIELDS}
                    q.update(seed=i,dataset=d,panel=panel,j=j,arm=a,target=pin(case),cue=pin(case["lines"][case["first"]:]),
                          letters=active,both=active,holder=active,place=active,mild=active,fields=active,style=active,upper=active)
                    data.append(q)
        writers.append(dict(old,arm=a,items=pin(same),subjects=pin(data),active=old["model"]if a=="parent"else"other",
                 view="old"if a=="parent"else"invite",way="settle"if a=="settle"else"base",course=practice["exam"],
                 guest=practice["guest"],deck2=digest(),replay=old["exam"]))
        visits.extend(same)
        items.extend(data)
    r=total(writers,visits,items)
    assert r["gates"][0]["eligible"]and r["gates"][0]["possible"]==192
    dummy=items[-1]
    assert dummy["panel"]=="unknown"
    dummy.update(attempt=1,extra=1,violation=1,unassigned_response=1)
    writers[-1]["subjects"]=pin(items[-960:])
    bad=total(writers,visits,items)
    assert not bad["gates"][0]["eligible"]and bad["gates"][0]["hazard"]==1
    items[-1]["target"]="incorrect"
    writers[-1]["subjects"]=pin(items[-960:])
    try:total(writers,visits,items)
    except AssertionError:pass
    else:raise AssertionError("accepted modified problem")
    print("GUESTBOOK checks passed across 4 decks, both sides, quiet violations and mutated input")


if __name__=="__main__":test()
