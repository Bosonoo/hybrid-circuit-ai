"""Source gating, charged continuation and causality for paper and speech."""
from collections import Counter
from itertools import islice
from pathlib import Path
from random import Random
from unittest import TestCase
import torch
import book_pages
import book_scrap
from book_bookmark import Frame,encode
from book_cell import make,count
from book_pad import feedback
from book_pad_data import Visit
from book_stream import ANSWER,CODE,train_cost
from fireside_run import serialize,restore,check_record
from scrap_cases import cases,marker,screen


class Pages(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3340)

    def test_deck(self):
        self.assertEqual(marker(),"ad231cfe4b69f929fabeb6f3ab38446cdfd372b0ee6a72fa625d287f7f1c611f")
        for row in cases():
            self.assertTrue(all(screen(row["loaded"],row).values()))
            self.assertFalse(all(screen(row["write"],row).values()))
            self.assertFalse(all(screen(row["loaded"].split(".")[0]+".",row).values()))

    def test_route(self):
        row=torch.tensor([[0,1,10,11,3,2,4,5,7,12,13,7,6,7,14,7,15,3,1,16,3]])
        expected=[0,1,1,1,0,-1,-1,-1,-2,-2,-2,-1,-1,-2,-2,-1,-1,0,1,1,0]
        self.assertEqual(book_scrap.sources(row,torch.tensor([[-2.]]))[0].tolist(),expected)
        for split in range(1,row.shape[1]):
            self.assertEqual(book_scrap.sources(row[:,split:],torch.tensor([[float(expected[split-1])]]))[0].tolist(),expected[split:])
        reset=book_scrap.sources(torch.tensor([[7,22,0,1,28,3,2,19,7,72]]),torch.tensor([[-1.]]))
        self.assertEqual(reset[0].tolist(),[-2,-2,0,1,1,0,-1,-1,-2,-2])

    def test_transplant(self):
        prior=make("rail","small",False)
        row=torch.tensor([[0,1,24,3,2,6,7,25,26,7,29,3]])
        target,live=prior(row)
        tallies=[]
        for kind in ("scrapbook","mingle"):
            net=make(kind,"small",False)
            tallies.append(count(net))
            book_scrap.transplant(net,prior)
            packed=row.clone()
            packed[:,4:6]+=4096
            out,state=net.practice(packed,None)
            self.assertEqual(check_record(live,state[:-1]),0.)
            self.assertTrue(torch.equal(out,target))
            self.assertEqual(sum(t.numel() for t in state[-1]),6145)
        self.assertEqual(*tallies)

    def test_isolation(self):
        for kind in ("scrapbook","mingle"):
            net=make(kind,"small",False)
            s=net.initial(1)
            for word,expected in [(1,0),(11,1),(12,1),(3,0),(2,0),(5,0),(7,0),(24,-2),(7,0),(25,-1),(3,0),(27,0)]:
                _,new=net(torch.tensor([[word]]),s)
                change=(s[-1][0]!=new[-1][0]).view(32,192).any(1)
                expected_rows=(net.group==expected)
                if kind=="mingle" and expected<0:
                    expected_rows=net.group<0
                self.assertTrue(torch.equal(change,expected_rows))
                self.assertLessEqual(float(new[-1][0].detach().abs().max()),1.)
                s=new
            _,s=net(torch.tensor([[0]]),s)
            self.assertFalse(s[-1][0].count_nonzero())

    def test_restart_mid_page_and_edges(self):
        row=torch.tensor([[0,1,23,3,2,7,357,35,7,6,4,5,7,46,7,33,3],
                          [0,1,27,3,2,24,30,31,3,1,57,3,2,7,61,7,3]])
        for k in ("scrapbook","mingle"):
            net=make(k,"small",False)
            with torch.no_grad():
                net.lamps.weight.normal_(0,.01)
                net.couple.weight.normal_(0,.01)
            lights=(row==2)|((row>=4)&(row<=6))
            packet=row+lights.long()*8192
            y,s=net.practice(packet,None)
            _,p=net.practice(packet[:,:7],None)
            saved=restore(serialize(p),net.initial(2))
            a,u=net.practice(packet[:,7:],p)
            b,v=net.practice(packet[:,7:],saved)
            self.assertTrue(torch.equal(a,b))
            self.assertEqual(check_record(u,v),0.)
            self.assertLess(check_record(s,u),1.e-5)
            torch.testing.assert_close(y[:,7:],a,rtol=4.e-5,atol=2.e-5)
            serial=[]
            prev=None
            for col in packet.split(1,dim=1):
                z,prev=net.practice(col,prev)
                serial.append(z)
            torch.testing.assert_close(torch.cat(serial,1),y,rtol=4.e-5,atol=2.e-5)
            self.assertLess(check_record(prev,s),1.e-5)

    def test_inputs_and_future(self):
        # Future text, the actual effect of Enter and all teacher labels
        # are allowed to change. Through the pre-Enter decision nothing changes.
        a=torch.tensor([[0,1,22,3,2+8192,5+16384,7,78,7,31,3]])
        b=a.clone()
        b[:,5]=5+4096
        b[:,7]=89
        b[:,9]=28
        b[:,5:]+=ANSWER
        model=make("scrapbook","small",False)
        with torch.no_grad():
            model.lamps.weight.normal_(0,.01)
        u,_=model.practice(a,None)
        v,_=model.practice(b,None)
        self.assertTrue(torch.equal(u[:,:5],v[:,:5]))
        self.assertGreater((u[:,5]-v[:,5]).abs().max().item(),0.)
        self.assertTrue(torch.equal(u,model.practice(a+ANSWER,None)[0]))
        target=a[:,1:].clone()
        target[:,[4,8,9]]+=ANSWER
        loss=train_cost(u[:,:-1],target,None,True,True)
        grad=torch.autograd.grad(loss,u)[0].abs().sum(-1)>0
        self.assertTrue(torch.equal(grad[:,:-1],(target&ANSWER)>0))
        self.assertFalse(grad[:,-1].any())

    def test_lessons(self):
        stats=Counter()
        rows=list(islice(book_pages.samples("pages",stats),450))
        self.assertTrue(all(stats[k]>0 for k in ("consider","quiet","chat","alone","write_name","write_colour","loaded_empty_name")))
        for sample in rows:
            self.assertEqual(len(sample),2*len(sample.views))
            for view in sample.views:
                self.assertEqual(view[0].key,2)
                self.assertTrue(all(f.view>=2 or f.light=="" for f in view))
                self.assertTrue(all(f.key in (4,5,6) for f in view[1:]))
