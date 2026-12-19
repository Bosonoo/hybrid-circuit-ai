"""Tests with synthetic training rows, no training cache or GPU required."""
import random
import unittest
import numpy as np

from book_bookmark import encode
from book_pad_data import TAB,ENTER,ESC,ANSWER,USER,BOT,END
from bindery_scenes import safe,edited
from bindery_visits import Session,reread,job,oldstory,last,interrupt
from manuscript_cases import cases


class Fake:
    def encode_batch(self,texts):
        from types import SimpleNamespace
        return [SimpleNamespace(ids=[ord(c) for c in s]) for s in texts]


def code(s):
    return np.asarray(next(encode(Fake(),[s.done()])),dtype=np.int64)


class Visits(unittest.TestCase):
    def test_reservation(self):
        for row in cases():
            for key in ("long","short","ask","sum","wait","read","name"):
                self.assertFalse(safe([("user",row[key].upper()+"!")]))
        self.assertTrue(safe([("user","Write something else about an island.")]))

    def test_swap_only_visible_after_navigation(self):
        a,b=[Session(random.Random(235),["","an old "+word],initial=2) for word in ("list","page")]
        for v in (a,b):
            reread(v,"own")
        left,right=map(code,(a,b))
        self.assertEqual(a.rows[0],b.rows[0])
        self.assertNotEqual(a.rows[-1],b.rows[-1])
        observed=np.flatnonzero((left&4095)==7)
        where=np.flatnonzero(left!=right)
        self.assertTrue(observed[0]<where[0]<observed[1])
        self.assertTrue(np.all((left[observed[0]:observed[1]+1]&ANSWER)==0))
        self.assertEqual((left[observed[0]-1]>>12)&7,4)
        self.assertEqual(left[observed[0]-1]&4095,ENTER)
        self.assertEqual(left[-1],ANSWER+END)
        self.assertEqual(right[-1],ANSWER+END)

    def test_same_input_prefix(self):
        a,b=[Session(random.Random(362),initial=0) for i in (0,1)]
        a.say("Hello","One.",1)
        b.say("Hello","Two.",1)
        x,y=map(code,(a,b))
        self.assertTrue(np.array_equal(x[:-5],y[:-5]))
        self.assertTrue((x[-5:]&ANSWER).all())
        self.assertFalse((x[1:np.flatnonzero((x&4095)==BOT)[0]+1]&ANSWER).any())
        self.assertFalse(np.any((x&4095)==7))
        self.assertEqual(a.views[0][-1].light,"")

    def test_history(self):
        r=random.Random(2325)
        stages=["wait","sum","read","copy","edit","question","short","trace","give","order"]
        for typ in stages*12:
            k,v=job(r,typ)
            self.assertTrue(k.startswith(typ))
            self.assertEqual(len(v.views)*2,len(v))
            for j,tape in enumerate(v.views):
                self.assertEqual(tape[0].key,BOT)
                self.assertTrue(all(len(f.light)<=128 and (not f.light or f.view>=2) for f in tape))
                self.assertTrue(all(f.key in (TAB,ENTER,ESC) for f in tape[1:]))
                if typ=="wait":
                    self.assertEqual(len(tape),1)
                    self.assertFalse(v[j*2+1][1])
            self.assertEqual(v[0][0],"user")
            self.assertEqual(v[-1][0],"assistant")

    def test_external_memory(self):
        x=Session(random.Random(87632),initial=1)
        s="One line. "*30+"The pen."
        x.say("Add a story to the notebook.",s,1)
        self.assertTrue(all(not z.light for z in x.views[-1]))
        interrupt(x)
        self.assertEqual(x.views[1][0].light,s[-128:].lstrip())
        old=x.lines[1]
        reread(x,"other")
        self.assertNotEqual(last(old),x.rows[-1][1])
        self.assertEqual(last(x.lines[1]),x.rows[-1][1])
        self.assertEqual(x.at,2)
        self.assertTrue(any(z.view==3 for z in x.views[-1]))
        reread(x,"blank")
        self.assertEqual(x.rows[-1][1],"Empty.")
        self.assertFalse(any(z.view==3 and z.light for z in x.views[-1]))

    def test_continuity(self):
        r=random.Random(315)
        para="Caroline saw the piano in the garden. "
        x=edited(r,(para*200).strip(),["Caroline"],["piano"])
        self.assertIsNotNone(x)
        body,name,prop,late=x
        self.assertEqual(late,1)
        self.assertEqual(body.replace(name,"Caroline"),(para*200).strip())
        s=oldstory(r,dict(body=body,name=name,item=prop))
        self.assertIn(("assistant",body),s)
        self.assertTrue(all(len(f.light)<=128 for turn in s.views for f in turn))


if __name__=="__main__":
    unittest.main()
