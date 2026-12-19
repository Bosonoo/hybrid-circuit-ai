import unittest
import control_import as c


class ControlImport(unittest.TestCase):
    def test_whitelist(self):
        self.assertEqual(c.name(3,"streams"),"v2greetverify3streams")
        for s,m in ((True,"full"),(4,"full"),("1","full"),(1,"delay"),(3,"../streams")):
            with self.assertRaises(ValueError):
                c.name(s,m)

    def test_recount(self):
        x=dict(ok=2,n=3,pct=200./3)
        c.expected(x,[True,False,True])
        for bad in (dict(x,ok=3),dict(x,n=4),dict(x,pct=100)):
            with self.assertRaises(ValueError):
                c.expected(bad,[True,False,True])
        with self.assertRaises(ValueError):
            c.near(float("nan"),1.)
        with self.assertRaises(ValueError):
            c.near(True,1.)

    def test_nested_deltas_and_fake_credit(self):
        prior={"group":{"test"+str(i):50. for i in range(40)},"n_labels":32}
        shifted={"group":dict(prior["group"],test5=47.9),"n_labels":48}
        actual=c.difference(shifted,prior)
        self.assertEqual(actual["group/test5"],-2.1)
        data=dict(difference=actual,minimum=-2.1,elapsed=1.,measured=shifted,release=prior)
        self.assertEqual(c.legacy(data,prior),dict(minimum=-2.1,n=40,loss=1))
        for bad in (dict(data,minimum=0.),dict(data,difference={}),dict(data,release=shifted)):
            with self.assertRaises(ValueError):
                c.legacy(bad,prior)

    def test_no_start_still_counts_as_a_trial(self):
        sample=dict(bell=.9,leap=.1,jerk=1.,secondary=0.)
        rows=[{},dict(motion=None,latency=0),dict(motion=sample,latency=4)]
        self.assertEqual(c.measured_motion(rows),[sample])
        for bad in (dict(motion=sample),dict(latency=3),dict(motion={},latency=1)):
            with self.assertRaises(ValueError):
                c.measured_motion([bad])

    def test_too_short(self):
        with self.assertRaises(ValueError):
            t=dict(theme=0,mode="learned",decks=[],elapsed=1.,rows=[])
            c.verify_hand(t,t,0)
