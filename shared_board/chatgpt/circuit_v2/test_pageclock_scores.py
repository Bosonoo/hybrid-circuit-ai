import unittest
from pageclock_scores import stable,compare,OLD,MORE


def arm(name):
    cfg=dict(seed=1,origin="same",size="small",count=123,precision="float",optimizer="AdamW",
             peak=.00036,interval=1000,clip=1,warm=250,batch=16,length=256,brief=True,answers=True,
             target=12000,parts="3,2,3",shares=[5,3,8],stop=3,dispatch=True,pad=True,bookmark=True,
             scrap=True,slate=True,data="bindery" if name=="bindery" else "dispatch")
    joint=dict(run=name,complete=0,short=4,short_read=4,ask=4,sum=4,wait=4,courier=10,short_visit=3)
    joint.update({k:n for k,n in OLD+MORE})
    joint.update({a+"_"+k:0 for a in ("courier","pad","manuscript","document") for k in ("wrong","held","blocked")})
    return dict(cfg=cfg,all_steps=True,initial=[1.],risk=(set(),set(),set()),joint=joint)


class PageClockScores(unittest.TestCase):
    def test_gate(self):
        x,y=arm("quartz"),arm("slate")
        self.assertFalse(compare("quartz",x,y,y)["improvement"])
        x["joint"].update(courier=12,short_visit=4)
        self.assertTrue(compare("quartz",x,y,y)["improvement"])
        x["joint"]["document_wrong"]=1
        self.assertFalse(compare("quartz",x,y,y)["improvement"])
        x["joint"]["document_wrong"]=0
        x["risk"][1].add(42)
        self.assertFalse(compare("quartz",x,y,y)["improvement"])

    def test_retention(self):
        x,y,z=arm("bindery"),arm("rebind"),arm("quartz")
        x["joint"].update(short_visit=5)
        self.assertTrue(compare("bindery",x,y,z)["improvement"])
        x["joint"]["visits"]-=1
        self.assertFalse(compare("bindery",x,y,z)["improvement"])
        self.assertTrue(stable(x["joint"],y["joint"]))
        x["all_steps"]=False
        self.assertFalse(compare("bindery",x,y,z)["matched"])
        x["initial"]=[2.]
        with self.assertRaises(AssertionError):
            compare("bindery",x,y,z)


if __name__=="__main__":
    unittest.main()
