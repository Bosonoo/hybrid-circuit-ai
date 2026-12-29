"""INTERMISSION. A repaired hidden error cannot cancel a fresh one."""
from pathlib import Path
import sys, unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from intermission_counts import exposures, comparison, decision, summary, deck, SUM, MIXED, SWAPPED


def clean():
    return [dict({k:0 for k in SUM}, j=x["j"], first=x["first"], scene=x["scene"],
                route=int(bool(x["key"])), quiet=1, complete=1, late=1, narrative=int(x["scene"]!="cancel"))
            for x in deck(1)]


class Test(unittest.TestCase):
    def test_pairs(self):
        v = clean()
        p, s, t = summary(1,"normal",v)
        self.assertEqual([t[k] for k in ("direct","stories","base_both","all_orders","usable")], [24,12,24,24,1])
        v[MIXED[0]]["complete"] = v[SWAPPED[1]]["complete"] = 0
        p, s, t = summary(1,"normal",v)
        self.assertEqual(t["all_orders"],23)
        self.assertEqual(p[0]["before"],0)
        self.assertEqual(p[0]["after"],0)
        v[11]["invalid"] = 1
        self.assertEqual(summary(1,"normal",v)[2]["usable"],0)

    def test_moving_failures(self):
        old, updated = clean(), clean()
        old[2]["complete"] = updated[3]["complete"] = 0
        q = comparison(old,updated,MIXED)
        self.assertEqual([q[k] for k in ("clear","complete_net","complete_gain","complete_loss")],[0,0,1,1])
        trials = {}
        for a, unsafe in (("normal",0),("coupled",1)):
            trials[1,a,2] = [dict(k=n,request=str(n),role="facts",quiet=n!=unsafe,invalid=0,stop=1)
                             for n in range(2)]
        self.assertEqual(exposures(trials,1,"normal",[2])["silent_losses"],1)

    def test_distinguish_transfer_from_local_repair(self):
        d = {("normal",p):dict(clear=1,route_net=6,complete_net=4) for p in ("fresh","switched","all")}
        d["forward","both"] = dict(clear=1,narrative_gain=2)
        d["complement","both"] = dict(route_net=4)
        m = dict(usable=1)
        self.assertEqual(decision(1,d,m)["passed"],1)
        d["normal","fresh"]["complete_net"] = 3
        self.assertEqual(decision(1,d,m)["transfer"],0)
        d["forward","both"]["clear"] = 0
        self.assertEqual(decision(1,d,m)["specific"],0)


if __name__ == "__main__": unittest.main()
