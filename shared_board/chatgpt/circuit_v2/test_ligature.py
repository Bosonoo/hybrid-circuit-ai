"""State and operation tests on a tiny deterministic vocabulary, with no scored examples."""
import io
import unittest

import torch
from torch import nn

from ligature_cell import BODIES,WIDTH,VALUE,Ligature,exchange


class Codec:
    text=(" Vi","Vi","p","t"," v"," ",".","!","Vi!","V","ia"," pi","e","rem","y")

    def decode(self,ids):
        return "".join(self.text[i] for i in ids)

    def get_vocab_size(self):
        return len(self.text)


class Base(nn.Module):
    def initial(self,n):
        return ((torch.zeros(n,1),),)

    def forward(self,tokens,previous=None,current=None):
        prev=self.initial(len(tokens)) if previous is None else previous
        x=prev[0][0]
        seq=[]
        for t in tokens.unbind(1):
            x=(x*.5+t[:,None])*(t!=0)[:,None]
            seq.append(x)
        return torch.stack(seq,dim=1).expand(-1,-1,len(Codec.text)+8),((x,),)


class TestLigature(unittest.TestCase):
    def setUp(self):
        self.actor=Ligature(Base(),Codec())
        self.actor.mode="prefix"
        self.pair=torch.tensor([[0,1,8,v,3] for v in (10,11)])

    def test_causal_contacts_and_control(self):
        y,s=self.actor(self.pair)
        base,_=self.actor.body(self.pair)
        self.assertTrue(torch.equal(y,base))
        bank,q,r=s[-1]
        self.assertEqual(bank.shape,(2,WIDTH*VALUE))
        self.assertEqual(q.shape,(2,WIDTH))
        self.assertFalse(bool(q.any() or r.any()))
        self.assertFalse(torch.equal(bank[0],bank[1]))
        self.assertTrue(torch.equal(self.actor.keys[8],self.actor.keys[9]))
        launch=torch.tensor([[2,9],[2,9]])
        out,a=self.actor(launch,s)
        y,_=self.actor.body(launch,s[:-1])
        self.assertTrue(torch.equal(out[:,0],y[:,0]))
        self.assertTrue(torch.equal(out[:,:,~self.actor.join],y[:,:,~self.actor.join]))
        self.assertEqual(out[:,1].argmax(1).tolist(),[10,11])
        self.assertTrue(torch.equal(bank,a[-1][0]))
        donor=exchange(s)
        alt,_=self.actor(launch,donor)
        self.assertEqual(alt[:,1].argmax(1).tolist(),[11,10])
        self.assertTrue(torch.equal(donor[0][0],s[0][0]))
        self.assertTrue(torch.equal(exchange(donor)[-1][0],bank))
        self.actor.mode="muted"
        out,_=self.actor(launch,s)
        self.assertTrue(torch.equal(y,out))

    def test_end_update_and_memory_protection(self):
        _,s=self.actor(self.pair)
        _,s=self.actor(torch.tensor([[1,9,11,3],[1,9,10,3]]),s)
        x=torch.tensor([[2,9,11,3],[2,9,10,3]])
        y,a=self.actor(x,s)
        self.assertEqual(y[:,1].argmax(-1).tolist(),[11,10])
        self.assertTrue((y[:,2,10]<y[:,2,3]).all())
        self.assertTrue(torch.equal(a[-1][0],s[-1][0]))
        _,r=self.actor(torch.zeros(2,1,dtype=torch.long),a)
        self.assertFalse(any(bool(v.any()) for v in r[-1]))

    def test_restart_chunking_no_future_leak(self):
        x=torch.cat((self.pair,torch.tensor([[2,9,10,3],[2,9,11,3]])),1)
        for mode in BODIES:
            self.actor.mode=mode
            target,s=self.actor(x)
            self.assertTrue(torch.equal(target[0,:3],target[1,:3]))
            initial=self.actor.initial(2)
            seq=[]
            for tok in x.unbind(1):
                f=io.BytesIO()
                torch.save(initial,f)
                f.seek(0)
                out,initial=self.actor(tok[:,None],torch.load(f,weights_only=True))
                seq.append(out)
            torch.testing.assert_close(torch.cat(seq,1),target,rtol=0.,atol=1.e-5)
            for a,b in zip(s,initial,strict=True):
                for c,d in zip(a,b,strict=True):
                    self.assertTrue(torch.equal(c,d))


if __name__=="__main__":
    unittest.main()
