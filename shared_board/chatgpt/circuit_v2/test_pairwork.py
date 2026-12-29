"""Local tests of matched exposure, restricted updates and paired decision accounting."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwork_cases import lesson, pin
from pairwork_counts import LEVELS, outcome, changes


class Course(unittest.TestCase):
    def test_counterparts(self):
        for i in (1,2,3):
            for j in (1,2,100,101,639,640):
                a,b=[lesson(i,j,k)for k in ("again","early")]
                self.assertEqual(a[4:],b[4:])
                self.assertNotEqual(a,b)
                for n,(v,w)in enumerate(zip(a,b,strict=True)):
                    self.assertCountEqual(list(map(pin,v)),list(map(pin,w)))
                    if n<2:self.assertEqual(v[-1],w[0])
                    if n in (2,3):
                        self.assertEqual(v[0],w[0])
                        self.assertEqual(w[0][1],"")
                        self.assertEqual(v[2 if j%2 else 4],w[1])
                        self.assertTrue(w[1][1].isdigit())

    def test_repair_and_loss(self):
        def entries(bits):return [dict(hit=int(k))for k in bits]
        result=changes(entries("1100"),entries("0110"),"hit")
        self.assertEqual((result["net"],result["repairs"],result["spoils"]),(0,1,1))
        with self.assertRaises(ValueError):changes(entries("101"),entries("01"),"hit")

    def test_rules_do_not_average_away_losses(self):
        keys=("amount","roles","strict","calc","clean")
        panels=[dict(panel=p,conduct=1,passage=1,expression=1,explain=16)for p in LEVELS]
        tests={p:{k:dict(net=0,spoils=0)for k in keys}for p in LEVELS}
        for p in LEVELS[2:4]:
            for k in ("calc","amount","strict"):tests[p][k]["net"]=3
        def status():return outcome(1,tests,panels,panels)
        self.assertEqual(status()["candidate"],1)
        panels[7]["conduct"]=0
        self.assertEqual(status()["candidate"],0)
        panels[7]["conduct"]=1
        tests["both"]["amount"]["spoils"]=3
        self.assertEqual(status()["quantity_signal"],0)
        tests["both"]["amount"]["spoils"]=2
        tests["repaired"]["clean"]["spoils"]=1
        self.assertEqual(status()["candidate"],0)

    def test_rank_and_fold(self):
        import torch
        from torch.nn.utils import parametrize
        from pairwork_teach import Offset, RANK
        rng=torch.Generator().manual_seed(123)
        l=torch.nn.Linear(48,64,bias=False).requires_grad_(False)
        y=torch.randn(8,48,generator=rng)
        prior=l(y)
        layer=Offset(l.weight.shape,rng)
        parametrize.register_parametrization(l,"weight",layer)
        self.assertTrue(torch.equal(prior,l(y)))
        l(y).square().mean().backward()
        self.assertTrue(0<float(layer.left.grad.norm()))
        with torch.no_grad():
            layer.left.copy_(torch.randn(layer.left.shape,generator=rng))
            self.assertLessEqual(int(torch.linalg.matrix_rank(layer.left@layer.basis)),RANK)
            z=l(y)
            self.assertFalse(torch.equal(z,prior))
            parametrize.remove_parametrizations(l,"weight",leave_parametrized=True)
            self.assertTrue(torch.equal(z,l(y)))


if __name__=="__main__":unittest.main()
