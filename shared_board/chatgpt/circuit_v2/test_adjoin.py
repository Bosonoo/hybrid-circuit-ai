"""Protect route labels, native word and bank inputs, hold-outs and optimizer isolation."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adjoin_fit import (torch,cases,history,old,data,update,fingerprint,PARAMS)


def layer():
    node=old.vote.Receiver(old.Gate("rc"),old.vote.Vote("guide"))
    return node.requires_grad_(False).eval()


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7312)

    def test_histories(self):
        for i in (1,2,3):
            self.assertEqual(cases.audit(i),data.STAMPS[i-1])
        self.assertEqual(len(cases.deck()),48)
        for n,g in enumerate(cases.deck()):
            self.assertEqual(g["turns"][1][0],("pick","quiet")[g["invert"]])
            self.assertEqual(g["endpoint"],cases.deck()[n^1]["endpoint"])
            self.assertNotEqual(g["endpoint"],cases.deck()[n^4]["endpoint"])
            self.assertNotEqual(g["location"],cases.deck()[n^8]["location"])
            self.assertEqual(g["target"],cases.deck()[n^8]["target"])

    def test_native(self):
        unit=layer()
        x=torch.randn(16,9,39)
        v=torch.arange(9)<torch.randint(1,10,(16,1))
        z=torch.randn(16,9,256)
        seen=x,z,v
        empty=x.new_zeros(16,64,256)
        first=history.cell.observe(unit,seen,empty)
        bound=data.isolated(unit,x,v)
        self.assertTrue(torch.equal(first[0],bound[0]))
        rich=history.cell.observe(unit,seen,torch.randn_like(empty))
        self.assertTrue(torch.equal(data.bind(unit,rich)[0],rich[0]))
        self.assertFalse(torch.equal(rich[0][:,:,39],bound[0][:,:,39]))
        alter=data.bind(layer(),rich)
        self.assertTrue(torch.equal(alter[0][:,:,:40],rich[0][:,:,:40]))
        self.assertFalse(torch.equal(alter[0],rich[0]))
        self.assertEqual(len(fingerprint((bound,rich))),64)
        head=history.Decide().eval()
        self.assertTrue(all(torch.equal(a,b)for a,b in zip(head(first),head(bound),strict=True)))

    def test_update(self):
        m=history.Decide()
        self.assertEqual(sum(p.numel()for p in m.parameters()),PARAMS)
        fixed=layer()
        def stimulus(n):
            return data.isolated(fixed,torch.randn(n,9,39),torch.ones(n,9,dtype=torch.bool))
        main=torch.arange(32)%4
        group=[(stimulus(32),main,torch.where(main>=2,0,-1),torch.where(main>=2,2,-1))for _ in range(3)]
        bank=stimulus(16),torch.arange(16)%2
        opt=torch.optim.Adam(m.parameters(),.001,foreach=False)
        x,y=fingerprint((group,bank)),fingerprint(m.state_dict())
        r=update(m,opt,group,bank,0)
        self.assertEqual(r["work"],80*9)
        self.assertNotEqual(fingerprint(m.state_dict()),y)
        self.assertEqual(fingerprint((group,bank)),x)
        self.assertGreater(r["norm"],0)
        self.assertTrue(all(p.grad is None for p in fixed.parameters()))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
