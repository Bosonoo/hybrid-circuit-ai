"""No trained systems or scored examples required."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import midstream_run as m
import midstream_cases as c


class Fake:
    @staticmethod
    def net(ids,s):
        step=s[0][0]+1
        y=torch.full((m.N,1,4096),-100.)
        y[torch.arange(m.N),0,torch.where(step.flatten()>=torch.arange(m.N),3,8).long()]=10.
        return y,((step,),)

    @staticmethod
    def decode(ids):
        return "k"*len(ids)


class Tests(unittest.TestCase):
    def test_continue(self):
        x=torch.zeros(m.N,1)
        y=torch.full((m.N,4096),-100.)
        y[:,8]=12.
        mask=torch.arange(4096).eq(3)|torch.arange(4096).eq(8)
        start=(y,((x,),),torch.ones(m.N,dtype=torch.bool))
        tape=m.randoms(1,"fresh",0)[:16]
        a,t=m.segment(Fake,mask,start,tape[:5])
        b,u=m.segment(Fake,mask,t,tape[5:])
        z,r=m.old.decode_batch(Fake,start[:2],mask,tape,16,False)
        self.assertEqual(m.decode(Fake,torch.cat((a,b))),z)
        self.assertEqual(m.fingerprint(r),m.fingerprint(u[1]))
        self.assertEqual(int(u[-1].sum()),0)
        self.assertEqual(m.segment(Fake,mask,u,tape)[0].numel(),0)
        self.assertEqual(m.key(u),m.key(m.segment(Fake,mask,u,tape)[1]))

    def test_seed_pair(self):
        self.assertTrue(torch.equal(m.randoms(3,"carry",0),m.randoms(3,"carry",1)))
        a,b=[m.randoms(1,"fresh",d) for d in (0,1)]
        self.assertFalse(torch.equal(a[:64],b[:64]))
        self.assertTrue(torch.equal(a[64:],b[64:]))
        self.assertTrue(all("name" not in k for k in c.prompts("carry")))

    def test_no_credit(self):
        row=lambda s:dict(reason="end",text=s,blocked=0,ids=[9])
        x=c.rows("begin")[0]
        r=dict(story=row("Dobi was a weaver with a necklace. Dobi went home."),
               name=row("Dobi"),object=row(x["item"]))
        name=c.identity("fresh",x,r)
        self.assertEqual(name,"Dobi")
        self.assertEqual(c.assess(r,x,name,"Dobi")["ready"],0)
        self.assertEqual(c.assess(r,x,"Other","Dobi")["twin"],1)
        r["opening"]=row("The weaver came home in the morning.")
        self.assertFalse(c.identity("carry",x,r))
        self.assertFalse(c.exact(row("Dobi"),""))
        self.assertFalse(c.exact(dict(row("Dobi"),reason="limit"),"Dobi"))

    def test_gates(self):
        item=c.rows("begin")[0]
        words=["ad"+chr(97+k//676)+chr(97+(k//26)%26)+chr(97+k%26) for k in range(1200)]
        def reply(text):
            return dict(reason="end",text=text,blocked=0,ids=[8])
        v=dict(story=reply("Dobi "+" ".join(words)+" Dobi."),name=reply("Dobi"),object=reply(item["item"]))
        self.assertEqual(c.assess(v,item,"Dobi","Other")["ready"],1)
        v["story"]=dict(v["story"],ids=[8]*m.LIMIT,reason="limit")
        self.assertEqual(c.assess(v,item,"Dobi","Other")["ready"],0)
        v["story"]=reply("Dobi "+" ".join(words)+" Other Dobi.")
        self.assertEqual(c.assess(v,item,"Dobi","Other")["screen"],0)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
