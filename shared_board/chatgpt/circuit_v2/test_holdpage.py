"""Check split isolation and distinguish a successful branch from a full visit."""
import unittest
import numpy as np

if __package__:
    from . import hold_scores as score,hold_world as w,hold_light as light
else:
    import hold_scores as score,hold_world as w,hold_light as light


class HeldSurface(unittest.TestCase):
    def test_visible_and_separate(self):
        plans=list(w.plans())
        self.assertEqual(plans,list(w.plans()))
        self.assertEqual(len(plans),32)
        self.assertEqual(len({p["layout"] for p in plans}),32)
        names=[word for p in plans for word in p["rename"] or ()]+[p["alternative"] for p in plans]
        self.assertEqual(len(names),len(set(names)))
        self.assertTrue(set(names)<=set(w.HELD))
        prior={word for p in w.groups() for word in p["rename"] or ()}
        self.assertFalse(set(names)&(prior|set(w.PRACTICE)))
        rgb=np.zeros((450,800,3),np.uint8)
        self.assertEqual(light.view(rgb).shape,(728,))
        self.assertIsNone(light.tiles({},rgb)[0])

    def test_missing_one_changes_group(self):
        trials=[]
        for p in w.plans():
            for rev in range(2):
                modes=("copy",) if p["label"]=="control" else w.MODES
                for mode in modes:
                    for role in range(1 if p["label"]=="control" else 3):
                        point=mode=="point"
                        n=2 if point else 6+int(p["drop"])
                        r=dict(group=p["group"],rev=rev,role=role,mode=mode,submitted=1,exact=1,
                               edits=0 if point else 3,presses=n,releases=n,arm=w.MODES.index(mode),
                               failure="ok",ticks=240,focus=0 if point else 90,prefix=49,
                               held=0,misses=0,wrong=0,altered=0,early=0,pending=0,passed=1,
                               planned=1,direct=1,delayed=1,steady=1)
                        self.assertTrue(score.valid(r,p["drop"]))
                        self.assertFalse(score.valid(dict(r,early=1),p["drop"]))
                        self.assertFalse(score.valid(dict(r,presses=n+1),p["drop"]))
                        trials.append(r)
        self.assertEqual(len(trials),448)
        self.assertTrue(score.tally(trials)[-1]["passed"])
        trials[0].update(passed=0,wrong=1)
        a=score.tally(trials)[-1]
        self.assertEqual((a["joint"],a["point"],a["type"],a["copy"]),(23,23,24,24))
        trials[18].update(passed=0,wrong=1)
        self.assertFalse(score.tally(trials)[-1]["passed"])
        trials[18].update(passed=1,wrong=0)
        trials[-1].update(passed=0)
        self.assertFalse(score.tally(trials)[-1]["passed"])
