"""No model required. Exercise the exact split and the English and arithmetic supervisory weights."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_cases as c
import worksheet_exam as e


class Paper(unittest.TestCase):
    def test_opposites(self):
        self.assertEqual(e.audit(),"0367d45874850650b32743462da351b49eb433f0be3a07973bf616fa0273f1d0")
        self.assertEqual(len(e.arithmetic()),120)
        for s in e.trials():
            who,other=(s["right"],s["left"]) if s["rev"]else(s["left"],s["right"])
            self.assertEqual(s["answers"][:3],("",who,other))
            n,k=s["n"],s["k"]
            signed=k if s["rev"]else -k
            if s["panel"]=="long":signed+=1 if s["rev"]else -1
            if s["panel"]=="imagined":signed=0
            self.assertEqual(n+signed,int(s["answers"][3]))
            self.assertEqual(n+(k if s["rev"]else -k),int(s["result"]))

    def test_independent(self):
        reserved=set(c.HOLD)|{u[::-1]for u in c.HOLD}
        self.assertTrue(reserved.isdisjoint(c.PRACTICE))
        for i in range(1,4):
            seen=set()
            used=set()
            for j in range(1,c.STEPS+1):
                b=c.contacts(i,j)
                self.assertEqual(len(b),8)
                seen.update((n,k)for n,k,_ in c.pick(i,j)[:2])
                tags=set(x[2]for row in b for x in row)
                self.assertEqual(tags,set(c.DOMAINS))
                used.update(z[0]for row in b for z in row)
                self.assertNotEqual(b[0][-1][1],b[1][-1][1])
                self.assertEqual(b[2][0][1],b[3][0][1],"silence must agree")
                self.assertEqual(b[2][2][0],b[3][2][0])
            self.assertEqual(seen,set(c.PRACTICE))
            self.assertFalse(seen&reserved)
            for p in e.trials():
                self.assertNotIn(p["questions"][0],used)
                if p["panel"]in ("phrases","pairs","both","range"):
                    self.assertNotIn(p["math"],used)

    def test_teacher(self):
        import worksheet_teach as w
        t=w.torch
        vals=t.tensor([2.,0.,2.,3.,4.],requires_grad=True)
        tags=t.tensor([0,0,1,2,3])
        truth=t.arange(1.,5.)
        for arm in w.ARMS:
            avg=w.means(vals,tags,arm)
            weights=t.tensor(w.WEIGHTS[arm])
            t.testing.assert_close(avg,weights@truth)
            deriv,=t.autograd.grad(avg,vals)
            t.testing.assert_close(deriv,t.cat([weights[:1].expand(2)/2,weights[1:]]))

    def test_observer(self):
        import worksheet_run as run
        total=0
        for row in e.trials():
            swap=dict(row,answers=None,left="fake",right=None,result="mislead",thing=None,n=-1,k=99)
            self.assertEqual(run.prompts(row),run.prompts(swap))
            total+=len(run.prompts(row))
        self.assertEqual(936,total)


if __name__=="__main__":unittest.main()
