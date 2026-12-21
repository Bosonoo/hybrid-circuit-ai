"""Check exact longest-match lengths at every offset, including missing and repeated turns."""
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import concordance as b


class Agreement(unittest.TestCase):
    def test_against_naive(self):
        rng=random.Random(933)
        for turn in range(64):
            c=b.Collection()
            groups=[]
            width=(turn%6)+1
            for k in range(1+turn%8):
                tokens=[str(rng.randrange(width)) for _ in range(rng.randrange(32))]
                c.add(tokens,k%3)
                groups.append(tokens)
            ids,actual=c.run([0,1,2],[0,1,2])
            for g,m in enumerate(actual):
                n=0
                for j,text in enumerate(groups):
                    for i in range(len(text)):
                        value=0
                        for k in range(g,len(groups),3):
                            ref=groups[k]
                            for u in range(len(ref)):
                                if i==u and j==k:
                                    continue
                                h=0
                                while i+h<len(text) and u+h<len(ref) and text[i+h]==ref[u+h]:
                                    h+=1
                                value=max(h,value)
                        self.assertEqual(m[n],value)
                        n+=1
                self.assertEqual(n,len(ids))

    def test_boundaries(self):
        row=list(b.documents(["Say hello.","I am here."],["Mary is the hero."],
            [[("Say hello.","Say hello I am here."),("No.","Mary is the hero.")]]))
        self.assertEqual(row[0]["longest"],3)
        self.assertEqual(row[0]["paired_open"],1)
        self.assertEqual(row[0]["four"],0)
        self.assertEqual(row[1]["four"],1)
        self.assertEqual(row[1]["retained_longest"],4)

    def test_windows(self):
        words="abc "*16+"one "+"abc "*16
        row=list(b.documents(["abc "*16],[],[[("",words),("","")]]))
        self.assertEqual((row[0]["covered"],row[0]["sixteen"]),(32,2))
        self.assertEqual((row[0]["extensive"],row[1]["extensive"]),(1,0))
        self.assertEqual(row[0]["repeats"],16)
        val=b.counts(np.arange(64,0,-1).tolist()+[0]*100)
        self.assertEqual(val["covered"],64)
        self.assertEqual(val["extensive"],1)

    def test_transfer(self):
        names=["Amanda","Trent"]
        def visit(k):
            rows=[]
            for d in (0,1):
                who=names[d^k]
                x=dict(opening={"text":names[d]},story={"text":"word "*900+who},
                       name={"text":who,"reason":"end"})
                rows.append([x]*b.N)
            return rows
        books={k:visit(int(k=="swap")) for k in ("return","sham","erase","swap")}
        with patch.object(b,"named",lambda p,r,x:x["opening"]["text"]):
            self.assertTrue(all(x["bilateral"] and not x["lost"] for x in b.transfer(books)))
            books["swap"][1][0]["story"]["text"]+=" Trent"
            self.assertTrue(all(not x["bilateral"] for x in b.transfer(books)))
            books["sham"][0][0]["name"]["text"]="Mismatch"
            with self.assertRaises(AssertionError):
                b.transfer(books)


if __name__=="__main__":
    unittest.main()
