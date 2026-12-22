"""TURNPAGE. Check release, time direction and spelling handoff on the inherited step."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from turnpage_cell import retain,handback,Return
from inset_cell import Reading,Inset,DIGITS,LINES,TOTAL,ROWS
from inset_body import Writing


class TestRelease(unittest.TestCase):
    def test_expiry(self):
        x=torch.zeros(4,5,4096)
        x[0,0,3]=1
        x[1,2,3]=1
        x[2,2,3]=x[2,2,4081]=1
        x[3,2,3]=1
        x[3,2,0]=2
        self.assertEqual(retain(x).int().tolist(),[[0]*5,[1,1,0,0,0],[1]*5,[1]*5])
        y=x.clone()
        y[:,3:]=torch.randn_like(y[:,3:])
        self.assertTrue(torch.equal(retain(x)[:,:3],retain(y)[:,:3]))

    def test_empty(self):
        s=Reading(torch.ones(2,4,3),None,torch.ones(2),torch.ones(2),torch.tensor([1.,0.]))
        def rule(seen):
            v=torch.zeros(2,4,8)
            v[:,0,3]=3.
            return v,None
        r=handback(s,rule)
        self.assertTrue(torch.equal(r.value[1],s.value[1]))
        self.assertTrue(torch.equal(r.value[0],torch.zeros_like(s.value[0])))
        self.assertTrue(torch.equal(r.level,torch.zeros(2)))

    def test_body(self):
        # Real spelling voltage, alignment, feedback and mixture. Synthetic body.
        torch.manual_seed(105)
        field=Inset()
        n=3
        page=torch.zeros(n,DIGITS,LINES)
        page[:,0]=field.alphabet[12]
        page[:,1]=field.alphabet[3]
        page[:,2]=field.alphabet[15]
        page[0,0]=field.alphabet[3]
        page[2,1]=field.alphabet[13]
        def attend(bank,q):
            return Reading(page,None,torch.full((n,),10.),torch.zeros(n),torch.ones(n))
        field.attend=attend
        vocab=torch.zeros(n,1,4096)
        vocab[:,:,20]=2.
        body=SimpleNamespace(decode=None,net=lambda x,s:(vocab,s))
        model=Writing(body,None,None,Return(field))
        bank=torch.randn(n,ROWS,TOTAL)
        b=bank.clone()
        y=model.field.attend(bank,None)
        self.assertEqual(y.level.tolist(),[0.,1.,1.])
        self.assertTrue(torch.equal(y.value[1,0],page[1,0]))
        self.assertFalse(y.value[1,1:].ne(0).any())
        new=(bank.flatten(1),y.value.flatten(1),y.enable[:,None],y.release[:,None],y.level[:,None])
        step=torch.ones(n,1,dtype=torch.long)*12
        out,s=model.net(step,(new,))
        self.assertTrue(torch.equal(out[:2],vocab[:2]))
        self.assertFalse(torch.equal(out[2],vocab[2]))
        again,_=model.net(step,(new,))
        self.assertTrue(torch.equal(again,out))
        future,_=model.net(step,s)
        self.assertTrue(torch.equal(future[:2],vocab[:2]))
        self.assertTrue(torch.equal(b,bank))


if __name__=="__main__":
    unittest.main()
