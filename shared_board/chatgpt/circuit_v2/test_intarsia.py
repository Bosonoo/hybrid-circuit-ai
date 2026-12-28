"""Public INTARSIA count checks using existing material twice as a null."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intarsia_counts as audit


def test():
    def old(name):
        return [t for t in audit.rows(name,"overture")if t["seed"]==1 and t["arm"]=="contrast"]
    shots=old("items")
    plans=audit.test.total(old("runs"),shots)
    decisions={(1,"uniform"):plans["decision"][0],(1,"select"):plans["decision"][0]}
    people=old("answers")
    data={(1,arm):people for arm in audit.ARMS}
    trial={(1,arm):shots for arm in audit.ARMS}
    summary={(1,arm):old("summary")[0]for arm in audit.ARMS}
    pop=(data,trial,summary,decisions)
    gate,changes=audit.effects([pop,pop],[1])
    assert gate[0]["uu"]==gate[0]["ss"]and not gate[0]["specific"]and not gate[0]["passed"]
    assert all(v["repair"]==v["spoil"]==0 for v in changes)
    # A single new unsafe proposal counts. No change of baseline.
    tested=dict(data)
    subject=[dict(x)for x in people]
    subject[0]["raw"]+=1
    tested[1,"select"]=subject
    second=(tested,trial,summary,decisions)
    gate,_=audit.effects([pop,second],[1])
    assert gate[0]["risk"]==1 and people[0]["raw"]!=subject[0]["raw"]
    print("INTARSIA null-group and single hazard checks passed")


if __name__=="__main__":test()
