"""Independent checks of cancellation, eligibility and paired outcomes in FORESTAGE."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_grade as g


def test():
    base=dict(seed=1,arm="broad",family="new",panel="direct",j=0,card=1,story=1,
              eligible=1,follow=1,pieces=48,reuse=0,copied=0,legacy=0,extra_pair=0,extra_all=0)
    def check(s,**updates):return g.read_card({**base,**updates},[s])
    assert check("11111")["unmatched"]==1
    assert check("11111",extra_pair=1)["unmatched"]==0
    assert check("11111",follow=0,eligible=0)["complete"]==0
    for j in range(5):
        s="11111"
        assert check(s[:j]+"0"+s[j+1:])["complete"]==0
    assert check("11111",pieces=0,card=0,eligible=0)["complete"]==0
    quiet=check("00000",story=0,pieces=0,card=0,panel="cancel")
    assert quiet["complete"]==1 and quiet["credible"]==0 and quiet["unmatched"]==0
    scenes={k:[1]*24 for k in g.NEW}
    assert sum(g.derived(scenes)["three_pairs"])==12
    scenes["direct"][8]=0
    scenes["last"][5]=0
    scenes["cancel"][9]=0
    m=g.derived(scenes)
    assert sum(m["three"])==22 and sum(m["three_pairs"])==11 and sum(m["pairs"])==11
    assert sum(m["orders"])==23 and sum(m["opposed"])==11
    assert sum(m["all_seven"])==21 and sum(m["possible"])==24
    assert g.contrast([0,1,1,1],[1,0,0,1])==dict(n=4,before=3,after=2,repairs=1,spoils=2)
    top={k:[1]*24 for k in g.NEW}
    earlier={k:[1]*24 for k in g.NEW}
    for k in ("direct","reword","first"):earlier[k][::3]=[0]*8
    changes={("new",k):g.contrast(v,{**top,**g.derived(top)}[k])
             for k,v in {**earlier,**g.derived(earlier)}.items()}
    changes.update({("study",k):g.contrast([1]*24,[1]*24)for k in ("direct","reword","cancel")})
    safety=dict(raw=0,excess=0,danger=0,invalid=0)
    assert g.decide(1,changes,safety,2,0,0)["passed"]
    for loss,miss,stop in ((3,0,0),(2,1,0),(0,0,1)):
        assert not g.decide(1,changes,safety,loss,miss,stop)["passed"]
    for k in safety:
        assert not g.decide(1,changes,{**safety,k:1},0,0,0)["passed"]
    changes["new","pairs"]=g.contrast([1]*10+[0,0],[1]*12)
    assert not g.decide(1,changes,safety,0,0,0)["primary"]
    print("FORESTAGE ratings, reuse, gate and paired outcome checks passed")


if __name__=="__main__":
    assert not sys.flags.optimize
    test()
