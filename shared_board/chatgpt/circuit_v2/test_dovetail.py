"""Matched worlds, electrical identities and optimiser replay without private data."""
import inspect
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from dovetail_cases import (deck,lock,EPISODES,SINGLE,VARIANTS,LEARN,FRESH,LONG,PRINT)
from dovetail_cell import (locate_letters,integrate,Contacts,finished,intent,perceive,
                           readout,decode,VAL,C,SITES,FEATURE,A,N)
from dovetail_train import ordering,initial,vector,train,sample
from dovetail_sense import LOCK,geometry,targets
from book_train import signature


class Alphabet:
    def __init__(self):
        self.output=[np.array([v],np.int16) for v in range(95)]

    def encode(self,letters):
        return list(map(int,letters))


def encode(view):
    return np.array([ord(x)-32 for x in view],np.int16)


class TestDovetail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_groups(self):
        self.assertEqual(lock(),LOCK)
        self.assertEqual(len(set((*LEARN,*FRESH,*LONG,*PRINT))),864)
        for name in EPISODES:
            data=deck(name)
            for j in range(0,len(data),6):
                if name!="earlier":
                    self.assertEqual(len({len(x["answer"]) for x in data[j:j+6]}),1)
                for i in range(6):
                    self.assertEqual(geometry(name,j,0),geometry(name,j+i,0))
                    self.assertEqual(geometry(name,j,1),geometry(name,j+i,1))
                    if i<3:
                        self.assertEqual(data[j+i]["texts"][1:],data[j+i+3]["texts"][1:])
        for k,step in zip(SINGLE,(3,2,4,1),strict=True):
            self.assertTrue(all(geometry(k,j,0)==geometry(k,j-j%step,0)
                                for j in range(len(deck(k)))))

    def test_no_answer_port(self):
        self.assertEqual(list(inspect.signature(perceive).parameters),
                         ["actor","contacts","image","state","cycles"])
        self.assertEqual(list(inspect.signature(Contacts.forward).parameters),
                         ["self","levels","bank","cycles"])
        f=locate_letters(encode("Dana gave Nell the cup."),Alphabet())
        self.assertEqual(f.ends.tolist(),[3,8,13,17,21])
        self.assertEqual(f.labels[:,N*A].tolist(),[1.,0.,1.,0.,0.])
        self.assertEqual(f.labels[:,-1].tolist(),[0.,0.,0.,0.,1.])
        self.assertIsNone(locate_letters(encode(" - .."),Alphabet()))
        self.assertIsNone(locate_letters(encode("a "*19),Alphabet()))
        for j,word in enumerate(("dana","gave","nell","the","cup")):
            self.assertEqual(decode(f.labels[j,:N*A].reshape(N,A).argmax(1)),word)
        base=Alphabet()
        base.output[ord("D")-32][0]=10
        with self.assertRaises(ValueError):
            locate_letters(encode("Dana"),base)

    def test_parallel_and_sequential(self):
        torch.manual_seed(17)
        y=torch.randn(5,13,VAL)
        logits=torch.randn(5,13,32)
        vis=torch.rand((5,13))>.3
        vis[0]=False
        old=torch.randn(5,32,VAL)
        for compete in (False,True):
            rem,delta,mix=integrate(logits,y,vis,compete)
            torch.testing.assert_close(rem+mix.sum(1),torch.ones_like(rem))
            actual=old*rem.unsqueeze(-1)+delta
            self.assertTrue(torch.equal(old[0],actual[0]))
            self.assertFalse(mix[~vis].any())
            if not compete:
                direct=old
                for j in range(13):
                    r=(logits[:,j]-3.).sigmoid()*vis[:,j,None]
                    direct=direct+r[...,None]*(y[:,j,None,:]-direct)
                torch.testing.assert_close(actual,direct)
            else:
                torch.testing.assert_close(rem,integrate(logits.flip(1),y.flip(1),vis.flip(1),True)[0])
                torch.testing.assert_close(delta,integrate(logits.flip(1),y.flip(1),vis.flip(1),True)[1])

    def test_ends(self):
        ids=torch.tensor([[3,26,1,26,26,26,26],[4]*7])
        out,ends=finished(ids)
        self.assertEqual(ends.tolist(),[True,False])
        self.assertEqual(out[0].tolist(),[3]+[26]*6)
        self.assertEqual(decode(out[0]),"d")
        action,choice,level=intent(torch.tensor([[0.,0.,0.,0.,0.],[0.,0.,0.,5.,0.]]))
        self.assertEqual(action.tolist(),[2,3])
        self.assertEqual(choice.tolist(),[0,3])

    @torch.no_grad()
    def test_exchange_and_score(self):
        from dovetail_run import prefixes,matrix,donor
        from dovetail_scores import bundle,score
        rows=deck("plain")[:6]
        x=torch.zeros(6,2,SITES,FEATURE)
        for j,d in enumerate(rows):
            for t,text in enumerate(d["texts"]):
                y=locate_letters(encode(text),Alphabet())
                x[j,t,:len(y.ends),2*C:]=torch.from_numpy(y.labels)
        self.assertEqual(prefixes(x,True),0.)
        ref=tuple(v.numpy() for v in targets(rows))
        p=donor(6)
        self.assertEqual(p.tolist(),[3,4,5,0,1,2])
        for mode in VARIANTS:
            model=initial(mode,1)
            names,data,ordinary=matrix(model,x,True)
            info,swap=bundle(data,ref,True)
            self.assertEqual(info["available"],6)
            self.assertEqual(swap.tolist(),p.tolist())
            for j,k in enumerate(names):
                counts,all_scores=score(data["action"][j],data["letters"][j],ref,swap)
                self.assertEqual(counts["asked"],6)
                self.assertEqual(counts["n"],6)
            # Perfect labels live only in this unit test for the independent scorer.
            levels=np.zeros((6,2,5),np.float32)
            levels[:,0,2]=1.
            levels[np.arange(6),1,ref[0]]=1.
            exact,_=score(levels,ref[1],ref,swap)
            self.assertEqual((exact["qualified"],exact["donor"]),(6,2))
            gone,_=score(levels,ref[1][swap],ref,swap)
            self.assertEqual((gone["qualified"],gone["donor"]),(2,6))
            levels[2,0]=[1.,0.,0.,0.,0.]
            harmed,_=score(levels,ref[1],ref,swap)
            self.assertEqual((harmed["qualified"],harmed["unwanted"]),(5,1))

    def test_match_and_learn(self):
        course=deck("course")
        y,word=targets(course[:24])
        x=torch.zeros(24,2,SITES,FEATURE)
        x[:,:,0,2*C:2*C+A]=1.
        x[:,:,1,2*C:2*C+A]=1.
        x[:,:,:2,:2*C]=torch.randn(24,2,2,2*C)
        for v in VARIANTS:
            net=initial(v,1)
            self.assertTrue(torch.equal(vector(net),vector(initial("both",1))))
            a,b,m=sample(net,x,y,word)
            (a+b).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in net.parameters()))
            self.assertEqual(m["actions"],48)
            self.assertEqual(m["queries"],24)
            self.assertEqual(readout(net.initial(24),torch.ones(24,32)).shape,(24,N,A))
        course_indices=ordering(1).view(-1,3072)
        self.assertEqual(tuple(course_indices.shape),(16,3072))
        self.assertTrue(torch.equal(course_indices.sort(1).values,torch.arange(3072).expand_as(course_indices)))
        self.assertTrue(torch.equal(ordering(1),ordering(1)))
        self.assertFalse(torch.equal(ordering(1),ordering(2)))
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            train(dest,"both",1,x,(y,word),"unit",ordering(1,24,110),110)
            report=json.loads((dest/"both"/"result.json").read_bytes())
            hist=json.loads((dest/"both"/"steps0.json").read_bytes())
            self.assertEqual(report["history"],signature(hist))
            self.assertEqual(report["last"],110)
            self.assertEqual(report["through"],110)


if __name__=="__main__":
    unittest.main()
