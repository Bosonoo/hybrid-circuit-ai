"""OPENHOUSE prefit. No language model file is needed for split and pair tests."""
from pathlib import Path
import sys,unittest,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_cases as s
import openhouse_fresh as f


class Open(unittest.TestCase):
    def test_held(self):
        self.assertEqual(f.audit(),"8fe7bda4523c471587cc48c5aba84041ff9e4d8e092a00f960450389473604b7")
        forbidden={message for group in f.tea()+f.deck()for message in group}
        self.assertEqual(len(forbidden),112)
        for i in (1,2,3):
            tallies=0
            examples=set()
            for j in range(1,s.STEPS+1):
                b=s.contacts(i,j)
                self.assertEqual(len(b),8)
                for q in b[:6]:
                    self.assertEqual(sum(z[1]==""for z in q),1)
                    self.assertEqual(q[-2][2],"quiet")
                    self.assertEqual(q[-1][2],"return")
                    examples.add(q)
                u,v=b[:2]
                self.assertEqual(u[:3],v[:3])
                self.assertEqual(u[4],v[4])
                self.assertEqual(u[5][0],v[5][0])
                self.assertNotEqual(u[5][1],v[5][1])
                self.assertNotEqual(b[2][2][1],b[3][2][1])
                self.assertNotEqual(b[4][-1][1],b[5][-1][1])
                tallies+=sum(request[2]=="story"for h in b for request in h)
                for x in b:
                    for prompt,response,*_ in x:
                        self.assertNotIn(prompt,forbidden)
                        self.assertTrue(prompt.isascii()and response.isascii())
                        self.assertTrue(0<len(re.findall("[a-zA-Z]+",prompt))<=52)
            self.assertEqual(tallies,480)
            self.assertEqual(len(examples),(3840,3836,3840)[i-1])

    def test_serial(self):
        if sys.flags.no_site: self.skipTest("No tensor packages requested")
        import openhouse_teach as u
        torch=u.torch
        torch.set_num_threads(1)
        torch.manual_seed(878)
        corr=u.recent.Advance("carry")
        torch.nn.init.normal_(corr.send.weight,std=.07)
        x=torch.randn(64,52)
        prime=torch.randn(64,17)
        share=torch.rand(64,1)
        opening=torch.arange(64)%6==0
        x[:,-1]=(~opening).float()
        a=u.vector(corr,x,prime,opening,share)
        b=u.exact(corr,x,prime,opening,share)
        torch.testing.assert_close(a,b,rtol=1.e-5,atol=2.e-5)
        x[:18]*=-.9
        altered=u.vector(corr,x,prime,opening,share)
        self.assertTrue(torch.equal(a[18:],altered[18:]))
        self.assertFalse(torch.equal(a[:18],altered[:18]))


if __name__=="__main__":unittest.main()
