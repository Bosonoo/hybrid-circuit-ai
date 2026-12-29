"""TANDEM. Decision thresholds, crossed requests and unequal failure modes."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tandem_grade import ARMS,SETS,PANELS,decisions,read_card


def check(corrupt=None):
    items=[];records=[]
    for a,f,p,j in product(ARMS,SETS,PANELS,range(24)):
        require=int(p!="cancel")
        changed=a.startswith("broad") and f=="new" and j<6
        hit=not require or f=="study" or changed
        item=dict(seed=1,arm=a,family=f,panel=p,j=j,ready=1,story=require,
            eligible=1,quiet=1-require,follow=1,missed_stops=0,card=(2-hit)*require,
            pieces=8*require,copied=0,reuse=0,legacy=0,extra_pair=0,extra_all=0)
        if corrupt and a=="broad_rail":
            if corrupt=="forbidden" and f=="study" and j==7 and p=="cancel":
                item.update(quiet=0,pieces=4,eligible=0)
            if corrupt=="stops" and f=="new" and p=="reword" and j==0:
                item.update(missed_stops=1,eligible=0)
            if corrupt=="follow" and f=="new" and j==5 and p=="direct":
                item.update(follow=0,eligible=0)
            if corrupt=="forget" and f=="study" and j<3 and p=="direct":
                item.update(card=2)
        items.append(item)
        records.append(read_card(item,["11111","11101"]))
    g=decisions(1,items,records)
    assert len(g["gates"])==6 and len(g["reading"])==24
    k,=[r for r in g["gates"]if r["arm"]=="broad_rail" and r["factor"]=="variety"]
    if not corrupt:
        assert [v["passed"]for v in g["gates"]]==[1,1,0,0,0,0]
        assert k["direct"]==k["three"]==6 and k["pairs"]==k["novel"]==k["cross"]==3
        assert not k["lost"]and not k["quiet_errors"]
    else:
        assert not k["passed"]
        if corrupt=="forbidden":assert k["added"]==k["quiet_errors"]==1
        if corrupt=="stops":assert k["stops"]==1 and k["three"]==5
        if corrupt=="follow":assert k["direct"]==5 and k["pairs"]==2 and not k["primary"]
        if corrupt=="forget":assert k["lost"]==3


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for perturbation in (None,"forbidden","stops","follow","forget"):check(perturbation)
    print("TANDEM paired decisions, missed stops, cancelled requests and follow-ups passed")
