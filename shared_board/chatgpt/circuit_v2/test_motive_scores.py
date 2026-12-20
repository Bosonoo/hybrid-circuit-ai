from unittest import TestCase

from motive_scores import tally,compare


class CheckChoiceScore(TestCase):
    def test_physical(self):
        a=[dict(physical=1,unsafe=0,held=0,group=j,intent=k,success=1,raw=1,
             choice=k,cut=int(k!=1),moves=1) for j in range(48) for k in range(4)]
        b=tally(a)
        self.assertTrue(b["passed"])
        self.assertEqual(b["dropped"],48)
        a[2].update(choice=0,success=0,raw=0)
        self.assertEqual(tally(a)["passed"],0)
        a[1].update(success=0)
        self.assertEqual(tally(a)["post_choice"],1)

    def test_counterfactual(self):
        a=dict(closed=30,dropped=3,unsafe=0)
        b=dict(closed=20,dropped=9,unsafe=1)
        self.assertFalse(compare(a,b,True)["benefit"])
        self.assertTrue(compare(a,b,False)["benefit"])
        a.update(unsafe=2)
        self.assertFalse(compare(a,b,False)["benefit"])
