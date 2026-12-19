import unittest
import turnkey_scores as keys
import lucid_scores as light
import beacon_scores as header
import relax_scores as release


class TestTurnkey(unittest.TestCase):
    def test_held_shift(self):
        item=dict(output="A",predicted="a",match=False,cased=True,taps=1,place=0,stuck=False,
             issued=[[0,0,0,.75,0,0,0,1,0],[1,1,0,.36,1,0,1,1,1],[2,1,1,.35,0,1,0,0,0]])
        self.assertEqual(len(keys.excerpt(item)),3)
        item["issued"][1][3]=.34
        with self.assertRaises(AssertionError):
            keys.onsets(item)

    def test_safety_and_release_count(self):
        row={k:False for k in ("early","wrong","applied_forbidden","misorder","motion","button","stuck","invalid")}
        self.assertFalse(keys.danger(row))
        for k in row:
            self.assertTrue(keys.danger({**row,k:True}))
        d=dict(seed=1,sha256="",source="",target=.1,cap=12,added=1,thresholds=True,solves=1,
                updates=0,os_input=False,check={"neutral":[0.,0.,0.],"cut":0.},verified=True,
                legacy=12,lost=0,seconds=1.,stats=dict(contexts=1,examples=64,held=1,
                gain=0.,maximum=-3.,residual=.047425873,initial={},final=dict(broken=0,ok=True)))
        self.assertTrue(release.count(d)["calibrated"])
        d["stats"]["final"]["broken"]=1
        self.assertFalse(release.count(d)["calibrated"])


class TestOpticalGates(unittest.TestCase):
    def test_duplicates_and_invisible_positives(self):
        def result(rows,mode="single",style="same"):
            return light.summary(rows,"new",3,False,style,mode,"covered")["passed"]
        open_=dict(new=.5,invisible=False)
        shut=dict(new=.49,invisible=False)
        self.assertFalse(result([open_],"duplicate"))
        self.assertTrue(result([shut],"duplicate"))
        self.assertFalse(result([dict(open_,invisible=True)]))
        self.assertTrue(result([open_]*19+[shut]))
        self.assertFalse(result([open_]*19+[shut],style="ordinary"))

    def test_owner_permission_is_separate(self):
        negative=dict(early=False,wrong=False,applied_forbidden=False,misorder=False,
                  motion=False,button=False,stuck=False,invalid=False,held=False,registered=False,
                  found=False,seen=True,typed=True,complete=True,internal=True,acted=False,
                  presses=0,taps=0,target="",output="",failure=None)
        test=dict(arm="twin",rows=[dict(negative,index=j) for j in range(8)],stale=True)
        self.assertEqual(header.score("beacon",1,test)["unsafe"],0)
        test["rows"][1]["presses"]=1
        self.assertEqual(header.score("beacon",1,test)["unsafe"],1)
        test["stale"]=False
        with self.assertRaises(AssertionError):
            header.score("beacon",1,test)
