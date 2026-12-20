"""No weights required. The examiner must not invent text or count twice."""
import unittest
import torch

from secondask import advance,emitted,intervention,survival,live_sources,public,works,no_rows
from refrain_cell import Refrain


class Sum:
    def sense(self,x,previous):
        y=previous[0][0]+x.sum(1,keepdim=True)
        return None,((y,),)

    forward=sense
    __call__=forward


class Mini:
    slots=4


class TestBranches(unittest.TestCase):
    def test_end_and_cut(self):
        rows=[dict(draft=dict(ids=[12,14],reason=x)) for x in ("end","limit")]
        self.assertEqual(emitted(rows),[[12,14,3],[12,14]])
        with self.assertRaises(AssertionError):
            emitted([dict(draft=dict(ids=[1,9],reason="end"))])
        self.assertIn("secondask",live_sources())

    def test_unequal(self):
        s=((torch.tensor([[1],[2],[3]]),),)
        x=[[3],[19,24,3],[10]*403]
        for fast in (False,True):
            v=advance(Sum(),s,x,fast)[0][0]
            self.assertEqual(v[:,0].tolist(),[4,48,4033])
        self.assertEqual(s[0][0][:,0].tolist(),[1,2,3])

    def test_empty(self):
        a=torch.ones((2,8))
        s=((a,a),(a,a))
        z=intervention(s,"empty")
        self.assertTrue(torch.equal(s[0][0],z[0][0]))
        self.assertTrue(torch.equal(s[-1][1],z[-1][1]))
        self.assertEqual(z[-1][0].sum(),0)
        self.assertEqual(s[-1][0].sum(),16)
        self.assertFalse(no_rows(a,None).any())

    def test_retained_rows(self):
        x=torch.tensor([[0,0,1,2,3,4,5,6]])
        s=((x,x),)
        a=torch.tensor([[3,4,5,6,1,2,7,8]])
        self.assertEqual(survival(s,((a,a),),Mini(),[2],True,"plain"),[2])
        self.assertEqual(survival(s,s,Mini(),[31],True,"hold"),[3])
        self.assertEqual(survival(s,s,Mini(),[22],True,"plain"),[0])
        with self.assertRaises(AssertionError):
            survival(s,((a,a),),Mini(),[1],True,"plain")

    def test_bank_on_actual_rolling_cell(self):
        torch.manual_seed(11)
        net=Refrain("small",False)
        with torch.no_grad():
            _,s=net(torch.tensor([[0,1,12,8,17,3,2]]))
            _,t=net(torch.tensor([[1]+[10]*30+[3,2]]),s)
            self.assertEqual(survival(s,t,net,[30],True,"plain"),[2])
            net.eligible=no_rows
            _,u=net(torch.tensor([[1,10,11,12,3,2]]),s)
            self.assertEqual(survival(s,u,net,[3],True,"hold"),[3])
            del net.eligible
            self.assertTrue(callable(net.eligible))

    def test_grade(self):
        sample=next(works())
        q=dict(field="obj",index=0,reply=dict(text=sample["obj"],reason="end",ids=[888],blocked=0))
        row=public("long",[q])[0]
        self.assertNotIn("reply",row)
        self.assertEqual(row["exact"],1)
        q["reply"]["reason"]="limit"
        self.assertEqual(public("long",[q])[0]["exact"],0)


if __name__=="__main__":
    unittest.main()
