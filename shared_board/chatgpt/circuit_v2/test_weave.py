from pathlib import Path
from random import Random
from unittest import TestCase
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import book_work as work
from book_weave import restrictions,known,blind,NAMES,turns,PARTS,SALT


class Weave(TestCase):
    def test_contraries(self):
        r=Random(SALT)
        for maker in (work.numbers,work.trades,work.match,work.chronology,work.colours,
                      work.signals,work.fragments,work.local):
            for _ in range(400):
                (_,x),(_,y)=list(maker(r))
                self.assertEqual(len(x),len(y))
                self.assertNotEqual(x[-1][1].lower(),y[-1][1].lower(),(maker,x,y))
                self.assertNotEqual([v for who,v in x if who=="user"],[v for who,v in y if who=="user"])
                if maker in (work.numbers,work.trades):
                    for row in (x,y):
                        count=int(row[-1][1].split()[-1].rstrip("."))
                        self.assertGreater(count,0)
                        self.assertLess(count,30)

    def test_removal(self):
        reject=restrictions()
        for _,_,qs,_ in known():
            for q in qs:
                self.assertTrue(reject(turns(q,"ok")))
        for _,_,_,qs,_ in blind():
            for q in qs:
                self.assertTrue(reject(turns(q,"ok")))
        for n in NAMES:
            self.assertTrue(reject(turns("What do you mean?",n)))
        self.assertTrue(reject(turns("Tell me about Moss.","A.")))

    def test_no_new_tags(self):
        r=Random(SALT)
        source=work.practice(r)
        reject=restrictions()
        ok=0
        for _ in range(2000):
            _,row=next(source)
            for j,(role,msg) in enumerate(row):
                self.assertTrue(msg)
                self.assertEqual(role,("user","assistant")[j%2])
            ok+=not reject(row)
        self.assertGreater(ok,1400)
        self.assertEqual(list(PARTS.values()),[2,1,3])
