import unittest
from types import SimpleNamespace
import torch
from leafmark_cases import freeze,HELD,LESSONS,TESTS
from leafmark_fit import LOCK,order
from leafmark_cell import Leaf,Light,encode,packet,Chamber


def sensor():
    book=SimpleNamespace(body=SimpleNamespace(embedding=torch.nn.Embedding(4096,128)))
    port=SimpleNamespace(encode=lambda raw:list(raw+70))
    return Light(book,port)


class LeafTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(38)
        torch.set_num_threads(1)

    def test_freeze(self):
        banks,tests,d=freeze()
        self.assertEqual(d,LOCK)
        self.assertEqual(len(tests),TESTS)
        self.assertEqual(len(banks["true"]),LESSONS)
        for j,a in enumerate(banks["true"]):
            b=banks["exchange"][j]
            self.assertEqual(a[1],banks["exchange"][j^1][1])
            self.assertEqual(a[:1]+a[2:],b[:1]+b[2:])
            self.assertNotIn(a[2],[q for k,q,n in HELD])
        self.assertEqual(list(order(1).shape),[1024,24])
        self.assertEqual(order(2).flatten().bincount().tolist(),[16]*1536)

    def test_continuous(self):
        eye=sensor()
        cell=Leaf()
        x=eye.line(encode("A page for Eve."),False)
        blank=eye.line(encode(""),True)
        y=eye.line(encode("A page for Eve."),True)
        self.assertFalse(torch.equal(x,y))
        self.assertTrue(torch.equal(x[:,-192:],y[:,-192:]))
        a=cell.sense(None,x)
        b=cell.sense(a,blank,True)
        c=cell.sense(b,y)
        self.assertTrue(torch.equal(a.bank,b.bank))
        self.assertFalse(a.page)
        self.assertTrue(c.page)
        q,_=cell.update(cell.initial(1),packet([[x,blank,y]]))
        torch.testing.assert_close(c.bank,q.bank,atol=1e-6,rtol=1e-6)
        self.assertEqual(c.bank.size(),(1,32,192))
        self.assertTrue(c.bank.abs().max()<=1)
        self.assertEqual(len(eye.line(encode("I "*144),True)),144)

    def test_learning_and_stop(self):
        cell=Leaf()
        x=sensor().line(encode("Sam."),False)
        a=cell.sense(None,x,True)
        b=cell.return_current(a)
        v=torch.randn(4096)
        self.assertTrue(torch.equal(v,cell.combine(v,b,0)))
        z=torch.zeros_like(a.word)
        z[0,0]=cell.alphabet[123]
        z[0,1]=cell.alphabet[3]
        gate=torch.tensor([20.])
        for stop in (True,False):
            s=Chamber(a.bank,z,gate,gate if stop else -gate,True)
            read=cell.return_current(s)
            self.assertEqual(int(cell.combine(v,read,0).argmax()),123)
            if stop:
                self.assertEqual(int(cell.combine(v,read,1).argmax()),3)
            else:
                torch.testing.assert_close(cell.combine(v,read,1).softmax(0),v.softmax(0))
            self.assertTrue(torch.equal(v,cell.combine(v,read,12)))
            idle=s._replace(page=False)
            self.assertTrue(torch.equal(v,cell.combine(v,cell.return_current(idle),0)))

    def test_adjacency(self):
        eye=sensor()
        cell=Leaf()
        a=eye.line(encode("Rose has a pencil."),False)
        b=eye.line(encode("Tim can jump."),False)
        two,_=cell.update(cell.initial(2),packet([[a],[b]]))
        one=cell.sense(None,a)
        torch.testing.assert_close(one.bank[0],two.bank[0],atol=1e-6,rtol=1e-6)
