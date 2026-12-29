"""Prevent silent failures, a changed subset or an averaged gain from earning a pass."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from missort_counts import extra,gate


class Cases(unittest.TestCase):
    def test_first(self):
        d={("coupled","opening",p):dict(clear=1,risk_free=1,route_net=4,first_new=0,
             first_old=5,first_loss=0,first_gain=3)for p in ("all","fresh","switched")}
        self.assertFalse(gate(1,"opening",d,1)["first"])
        d["coupled","opening","all"]["first_gain"]=4
        self.assertTrue(gate(1,"opening",d,1)["passes"])
        d["coupled","opening","all"]["risk_free"]=0
        self.assertFalse(gate(1,"opening",d,1)["passes"])

    def test_factor(self):
        v=dict(clear=1,risk_free=1,route_net=4,first_new=0,first_old=6,first_loss=2,first_gain=6)
        d={("coupled","both",p):v for p in ("all","fresh","switched")}
        d["value","both","both"]=dict(route_net=2)
        d["opening","both","both"]=dict(route_net=1)
        self.assertFalse(gate(1,"both",d,1)["passes"])
        d["opening","both","both"]["route_net"]=2
        g=gate(1,"both",d,0)
        self.assertTrue(g["repair"])
        self.assertFalse(g["passes"])

    def test_wrong(self):
        x=dict(request="a",role="route",invalid=0,stop=1,raw=0,spoken=0,exact=0,
               internal=1,first_error=0,values_exact=0)
        y=dict(x,raw=1,spoken=1,first_error=1,values_exact=1)
        log={(1,"a",0):[x],(1,"b",0):[y]}
        r=extra(log,1,"a","b",[0])
        self.assertEqual((r["opened"],r["first_gain"],r["wrong"],r["risk_free"]),(1,1,1,0))
        y["exact"]=1
        self.assertEqual(extra(log,1,"a","b",[0])["risk_free"],1)


if __name__=="__main__":
    unittest.main()
