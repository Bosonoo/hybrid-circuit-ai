"""Verify state bridge, endpoint scoring and private receipt checks on tiny circuits."""
from hashlib import sha256
import json
import unittest
import torch
from tailpress_run import Writer,prior
from tailpress_scores import accounting


class Alphabet:
    def get_vocab_size(self):
        return 3
    def decode(self,x):
        return [" Te","st"," a"][x[0]]


class Toy(torch.nn.Module):
    def initial(self,n):
        return ((torch.zeros(n,1),),)
    def sense(self,s,previous):
        z=s.cumsum(1).float()+previous[0][0]
        return z,((z[:,-1:],),)
    def forward(self,s,previous,current):
        x,z=self.sense(s,previous)
        return x[:,:,None].expand(-1,-1,11),z


def data(deliver=1,wrong=0,choice=0):
    return dict(delivered=deliver,success=1,entered=1,clean=1,typed_wrong=wrong,
              pressing=0,bad_press=0,choice=choice,attempted=1,complete=deliver)


class TestPress(unittest.TestCase):
    def test_path(self):
        model=Writer(Toy(),Alphabet())
        model.choose("select")
        s=model.initial(1)
        tokens=torch.tensor([[0,1,8,9,3]])
        x,z=model.sense(tokens,s)
        out,y=model(tokens,s)
        self.assertTrue(torch.equal(out[:,:,1],x))
        self.assertTrue(z[-1][0].abs().sum()>0)
        for a,b in zip(y,z,strict=True):
            for g,h in zip(a,b,strict=True):
                self.assertTrue(torch.equal(g,h))
        # First generation activation must be unchanged, later contacts can differ.
        v,a=model(torch.tensor([[2,8]]),z)
        model.mode="muted"
        u,b=model(torch.tensor([[2,8]]),z)
        self.assertTrue(torch.equal(v[:,0],u[:,0]))
        self.assertGreater(float(v[0,1,9]),float(u[0,1,9]))
        self.assertTrue(torch.equal(a[-1][0],z[-1][0]))
    def test_ledger(self):
        x=b"demo"
        blob=json.dumps(dict(draft=dict(content=x.decode(),metrics=dict(
             text=sha256(x).hexdigest(),draws=3)))).encode()
        tag=dict(mode="select",number=1,private=sha256(blob).hexdigest(),turns=1,lengths=dict(draft=3))
        self.assertEqual(prior(tag,1,blob)["draft"][0],"demo")
        with self.assertRaises(AssertionError):
            prior(tag,1,blob+b" ")
        with self.assertRaises(AssertionError):
            prior(tag,2,blob)
    def test_aim(self):
        a=dict(draft=data(),item=data())
        b=dict(draft=data(wrong=1),item=data(0,1,1))
        m=accounting(a,dict(early=1),b)
        self.assertEqual((m["kept"],m["new_wrong"],m["destination_changes"],m["followups_lost"]),(0,2,1,1))


if __name__=="__main__":
    unittest.main()
