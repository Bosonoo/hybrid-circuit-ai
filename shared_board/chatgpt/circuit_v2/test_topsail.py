"""TOPSAIL. Deliberate counterexamples and independence checks for the held scorer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from topsail_cases import deck,task,BRANCH,pin,a
from topsail_counts import observe,accept


def fixture():
    data=[]
    for j,(pair,k,intro,questions,roles)in enumerate(deck()):
        for branch,line in zip(BRANCH,questions,strict=True):
            y=task(pair,branch)
            pos=a.position(line,roles[0])+1
            data.append(dict(j=j,pair=pair,side=k,role=y,branch=branch,intro=pin(intro),
                   prompt=pin(line),read=1,quiet=1,position=pos,site=pos,target=1,intent=y,action=y,
                   margin=1,power=999000,off=int(y==1),keep=int(y==1),asked=1,words=1,right=1,approved=1))
    return data


def run():
    rows=fixture()
    right,flags=observe(rows)
    assert right["complete"]==right["operations"]==48 and right["said"]==480
    assert right["both"]==right["histories"]==right["ordered"]==96
    assert right["inhibit"]==right["stayed"]==192
    rows[2].update(asked=0,action=1,intent=1,off=1,keep=1,right=0,approved=0)
    rows[14+3].update(site=0,target=0,right=0,approved=0)
    rows[28+4].update(words=0,right=0,approved=0)
    rows[42+5].update(keep=0,right=0,approved=0)
    rows[56+6].update(action=3,intent=3,off=0,keep=0,asked=0,right=0,approved=0)
    for row in rows[70:77]:
        row.update(read=0,quiet=0,approved=0)
    wrong,z=observe(rows[::-1])
    assert wrong["complete"]==42 and wrong["operations"]==45 and wrong["ordered"]==93
    assert wrong["opening"]==wrong["unwanted"]==wrong["refused"]==1
    assert wrong["wrong"]==wrong["changed"]==2
    baseline=dict(complete=18,unwanted=3,permissions=8,old=212)
    improved=dict(complete=24,unwanted=3,permissions=8,old=204)
    assert accept(improved,baseline)
    for key,change in (("complete",-1),("unwanted",1),("permissions",1),("old",-1)):
        bad=improved.copy()
        bad[key]+=change
        assert not accept(bad,baseline)
    print("TOPSAIL",len(rows),"decisions. Paired scoring, reversals, withdrawals and gate boundaries passed.")


if __name__=="__main__":run()
