"""Numerical checks for the pass rules and reports, independent of model results."""
import unittest
from surpriser_scores import count_changes,outcome,totals
from surprise_scores import score,grade,DECODERS


def sample(word,action,view="open",spread=True):
    yes="Test found the "
    request={"asked":0}
    data=dict(menu=[float(k==action) for k in range(4)],observed=1,identical=1,initial=action)
    if view!="cancel":
        data["first_scores"]="x"
        for k in DECODERS:
            output="key" if k=="sample1" and spread else word
            data[k]=grade("Test",yes+output+".",True)
    flags=score(request,view,data)
    for k in DECODERS:
        flags[k+"_fragment"]=0
        flags[k+"_fragment_write"]=0
        flags[k+"_item"]=data.get(k,{}).get("item",-1)
    return flags


class Tests(unittest.TestCase):
    def test_drop_and_repair(self):
        a=[sample("bell",k) for k in (0,0,2)]
        b=[sample("bell",k) for k in (1,1,0)]
        self.assertEqual(count_changes(a,b,["greedy"]),(2,1))

    def test_default_does_not_qualify(self):
        for size in (8,16):
            same=totals([sample("bell",0,spread=False)]*size)
            ok=totals([sample("bell",0,"named")]*size)
            quiet=totals([sample("bell",2,"cancel")]*size)
            decision=outcome(dict(open=same,named=ok,cancel=quiet),0)
            self.assertEqual((decision["greedy"],decision["valid"]),(size,size*2))
            self.assertEqual((decision["passed"],decision["items"]),(0,1))

    def test_gate(self):
        for size in (8,16):
            varied=totals([sample(w,0) for w in ("bell","map","ring","bell")]*(size//4))
            ok=totals([sample("bell",0,"named")]*size)
            visits=[sample("bell",2,"cancel")]*size
            counts=dict(open=varied,named=ok,cancel=totals(visits))
            self.assertEqual(outcome(counts,1)["passed"],1)
            self.assertEqual(outcome(counts,2)["passed"],0)
            visits[0]=sample("ring",0,"cancel")
            counts["cancel"]=totals(visits)
            self.assertEqual(outcome(counts,0)["passed"],0)


if __name__=="__main__":
    unittest.main()
