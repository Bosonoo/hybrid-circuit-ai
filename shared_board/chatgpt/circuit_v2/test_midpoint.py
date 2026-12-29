"""Independent controls for MIDPOINT. No model file, secrets, devices or rental."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_cell as cell
import midpoint_fit as fit
from midpoint_cases import ARMS
from midpoint_material import PROOFS, course, torch, fingerprint, pin, schedule, setup


class Wording(unittest.TestCase):
    def test_audit(self):
        for i in (1,2,3):
            self.assertEqual(pin(course.audit(i)),PROOFS[i-1])
            order = schedule(i)
            self.assertEqual(sorted(order),[k for k in range(512) for _ in range(8)])
            self.assertEqual(sum(course.N.values())*32,12288)

    def test_which_is_live(self):
        s = course.block("request",0)
        self.assertIn("diary",s[0][0])
        self.assertEqual(sorted(course.words(s[0][0])),sorted(course.words(s[1][3])))
        self.assertNotEqual(s[0][0],s[1][3])


class Tap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1451)
        cls.sample = dict(prefix=cell.circuit.Rail(size="large",fast=False).state_dict())
        cls.sample["prefix"] = {k:v for k,v in cls.sample["prefix"].items()
                                  if k.startswith(fit.source.PREFIX)}
        cls.sample.update(projection=fit.source.basis(),head=cell.sensor.create(1,"middlecov").state_dict())
        cls.base = cell.Prefix(cls.sample)
        cls.token = torch.tensor([[0,1,10,11,12,3,0],[0,1,11,9,10,12,3]])
        cls.sites = torch.tensor([[2,3,4,0],[2,3,4,5]])
        cls.body = torch.randn(2,4,39)*(cls.sites>0)[:,:,None]

    def test_no_future_look(self):
        a = self.token
        b = a.clone()
        b[:,4] += 1
        m = cell.Reader(1,self.base,self.sample,"layer")
        obs = lambda ids:m.features(self.base(ids),ids.eq(0)[:,:,None],self.sites,self.body)[0]
        before,after = obs(a),obs(b)
        self.assertTrue(torch.equal(before[:,:2],after[:,:2]))
        self.assertFalse(torch.equal(before[:,2],after[:,2]))
        self.assertFalse(before[0,-1].count_nonzero())

    def test_exact_parameter_sets(self):
        args = (self.base(self.token),self.token.eq(0)[:,:,None],self.sites,self.body)
        scores = []
        for arm in ARMS:
            m = cell.Reader(1,self.base,self.sample,arm)
            fixed, before = m.kept(),fingerprint(m.changes())
            scores.append(fingerprint(m(args)))
            opt = fit.optimizer(m)
            opt.zero_grad()
            (-m(args)[:,0].mean()).backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.layer.parameters()))
            opt.step()
            self.assertEqual(m.kept(),fixed)
            self.assertEqual(before==fingerprint(m.changes()),arm=="fixed")
            with self.assertRaises(AssertionError): m.apply_changes({"lag":torch.zeros(640)},"outlet")
        self.assertEqual(len(set(scores)),1)


if __name__=="__main__":
    setup()
    unittest.main()
