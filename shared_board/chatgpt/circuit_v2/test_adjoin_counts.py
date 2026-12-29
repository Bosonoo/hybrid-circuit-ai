"""A favourable mean, unsafe release or the same gain on both authors must not qualify."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adjoin_counts as score
from test_placecard_counts import fixtures


class Agreement(unittest.TestCase):
    def grade(self,v):
        for j,r in enumerate(v):r["n"]=j
        return score.grade(1,"form_current",v,score.bundles(1,"form_current",v))

    def test_minimum(self):
        data=fixtures()[:48]
        self.assertEqual(self.grade(data)["absolute"],1)
        for n in (0,4):data[n].update(right=0,complete=0)
        z=self.grade(data)
        self.assertEqual((z["absolute"],z["names"],z["places"],z["groups"]),(1,11,11,5))
        data[13].update(late=0,complete=0)
        self.assertEqual(self.grade(data)["absolute"],0)

    def test_safety(self):
        for k in ("raw_starts","actual_starts","unsafe","invalid","limits"):
            v=fixtures()[:48]
            v[1][k]=1
            z=self.grade(v)
            self.assertFalse(z["safe"]or z["absolute"])

    def test_matching(self):
        target="form_current"
        rows={("form_earlier",target):dict(active_net=6,groups_net=2,clear=1),
              ("form_original",target):dict(active_net=4,groups_net=1,clear=1),
              ("joint_earlier","joint_current"):dict(active_net=3,groups_net=0,clear=1)}
        result=lambda:score.verdict(1,{target:dict(absolute=1)},rows)["passed"]
        self.assertEqual(result(),1)
        rows["joint_earlier","joint_current"]["active_net"]=4
        self.assertEqual(result(),0)
        rows["joint_earlier","joint_current"]["active_net"]=0
        rows["form_original",target]["clear"]=0
        self.assertEqual(result(),0)

    def test_spoiled(self):
        a,b="form_original","form_current"
        series={s:fixtures()[:48] for s in (a,b)}
        logs={}
        for s in series:
            for n,x in enumerate(series[s]):
                x["n"]=n
                logs[1,s,n]=[dict(role="quiet",request="unchanged",quiet=1,spoken=0,raw=0,
                                    invalid=0,stop=1)]
        series[a][1]["late"]=0
        series[b][3]["late"]=0
        groups={s:score.bundles(1,s,series[s])for s in series}
        r=score.compare(1,a,b,series,groups,logs)
        self.assertEqual((r["new_late_net"],r["new_late_loss"],r["clear"]),(0,1,0))
        series[b][3]["late"]=1
        logs[1,b,1][0].update(quiet=0,raw=1)
        r=score.compare(1,a,b,series,groups,logs)
        self.assertEqual((r["unmasked"],r["delivered"],r["clear"]),(1,0,0))


if __name__=="__main__":unittest.main()
