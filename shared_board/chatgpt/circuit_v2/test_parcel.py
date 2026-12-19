import io
import random
import unittest

import numpy as np
import torch

if __package__:
    from . import parcel_cell as c, parcel_world as w
else:
    import parcel_cell as c, parcel_world as w


class ParcelProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(4)

    def test_text(self):
        self.assertFalse(set(w.PRACTICE)&set(w.HELD+w.FIXED))
        self.assertFalse(set(w.V)&set(w.PRACTICE+w.HELD))
        self.assertEqual(len(set(w.HELD)),1024)
        self.assertEqual(len(set(w.PRACTICE)),4096)
        for step in (1,500,501,1200,1201,2400):
            r=random.Random(800+step)
            for _ in range(12):
                text,value=w.practice(r,step)
                self.assertIn(value," ".join(text[:-1]).lower().replace('.', ' ').split())
                self.assertNotIn(value,text[-1].rstrip('?').lower().split())
                self.assertTrue(all(w.optical(s).shape==(14,10) for s in text))

    def test_shapes_and_opposites(self):
        for kind in w.SETS:
            pairs=w.deck(kind)
            self.assertEqual(len(pairs),128)
            x,y=w.token_deck(pairs)
            self.assertTrue(np.array_equal(x[0::2,-3:],x[1::2,-3:]))
            self.assertTrue(np.array_equal(y[0::2],y[1::2][:,[1,0,2]]))
            self.assertTrue(((x[0::2]!=x[1::2]).any((-2,-1)).sum(1)==1).all())
            for left,right in pairs:
                self.assertTrue(set(left[-1])<=set(w.HELD))

    def test_contact(self):
        x=torch.randn(32,2,64)
        for prod in (False,True):
            k=c.conduct(x,prod)
            self.assertTrue(torch.allclose(k.norm(dim=-1),torch.ones(32,2),atol=1e-6))
        k=torch.eye(64)[None,:2]
        value=torch.randn(1,2,96)
        bank=torch.randn(1,64,96)
        for delta in (True,False):
            self.assertTrue(torch.equal(bank,c.charge(bank,k,torch.zeros(1,2,1),value,delta)))
            new=c.charge(bank,k,torch.ones(1,2,1),value,delta)
            self.assertTrue(torch.equal(bank[:,2:],new[:,2:]))
            self.assertTrue(torch.allclose(new[:,:2],value,atol=1e-6))

    def test_restart_counter_and_blindness(self):
        x,y=w.token_deck(w.deck("correction")[:3])
        x=torch.tensor(x)
        for form in c.FORMS:
            m=c.Parcel(form)
            with torch.no_grad():
                mid,_=m.advance(x[:,:3],m.start(len(x)))
                buf=io.BytesIO()
                torch.save(tuple(mid),buf)
                buf.seek(0)
                resumed=c.State(*torch.load(buf,weights_only=True))
                silent,nothing=m.advance(x[:,3:4],resumed,fresh=False)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(mid,silent)))
                self.assertEqual(nothing.abs().sum().item(),0)
                end,raw=m.advance(x[:,3:5],mid)
                # Change the reference only. There is no label channel.
                y[:]=25-y
                other,out=m.advance(x[:,3:5],resumed)
                self.assertTrue(torch.equal(raw,out))
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(end,other)))
                self.assertEqual(end.commits.unique().tolist(),[0 if m.plain else 5])
                self.assertTrue(torch.equal(m(x[:,:5]).argmax(-1),raw.argmax(-1)))

    def test_capacity_and_gradients(self):
        x,_=w.token_deck(w.deck("ordinary")[:3])
        sizes=[]
        for form in c.FORMS:
            m=c.Parcel(form)
            sizes.append(sum(q.numel() for q in m.parameters()))
            output=m(torch.from_numpy(x[:,:5]))
            output.square().mean().backward()
            self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all() for q in m.parameters()))
        self.assertLess(max(sizes)/min(sizes),1.01)


if __name__=="__main__":
    unittest.main()
