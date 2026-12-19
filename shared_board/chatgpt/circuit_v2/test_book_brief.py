"""Loss-only boundary emphasis. Assess across chunk boundaries."""
import unittest
import torch

from book_stream import Edition,ANSWER,END,CODE,train_cost,loss_weight

class TestBrief(unittest.TestCase):
    def test_spans(self):
        doc=[0,1,11,12,13,END,2]+[ANSWER+i for i in range(9,18)]+[ANSWER+END]
        stream=torch.tensor(doc+[0,1,15,END,2,ANSWER+9,ANSWER+END])
        data=Edition.__new__(Edition)
        data.device="cpu"
        data.series=[(stream,torch.tensor([[0],[len(doc)]]))]
        weights=[0,0,1,1,1,1,0]+[2]*6+[1]*3+[3]+[0,0,1,1,0,2,3]
        for step in range(6):
            pair,early=data.brief_batch(step,4)
            self.assertTrue(torch.equal(data.batch(step,4),pair))
            got=loss_weight(pair[:,1:],early)
            for row,start in enumerate([0,len(doc)]):
                expected=[weights[(start+step*4+t+1)%len(weights)] for t in range(4)]
                self.assertEqual(expected,got[row].tolist())

    def test_no_changed_inputs(self):
        a=torch.tensor([[15,12,END,0,2,9,END]])
        b=a+torch.tensor([[0,0,0,0,0,ANSWER,ANSWER]])
        x=torch.randn(1,7,32)
        self.assertTrue(torch.equal(a&CODE,b&CODE))
        self.assertEqual(train_cost(x,a),train_cost(x,b))
        early=torch.ones_like(a,dtype=torch.bool)&((b&ANSWER)>0)
        self.assertEqual(loss_weight(b,early).tolist(),[[1,1,1,0,0,2,3]])
        self.assertEqual(loss_weight(b).tolist(),[[1,1,1,0,0,1,1]])
        self.assertTrue(torch.isfinite(train_cost(x,b,early)))
