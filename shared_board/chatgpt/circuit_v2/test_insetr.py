"""INSETR. Mechanical and score checks with no held inference or fitting."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from insetr_cases import editions,seals,FRESH,signature,COUNT,schedule
from insetr_fit import LOCK,setup
from insetr_screen import conflict,stats
from sidetrack_measure import rotate


class Fixtures(unittest.TestCase):
    def test_freeze(self):
        self.assertEqual(signature(seals()),LOCK)
        material,dev,fresh=editions()
        self.assertEqual(len(fresh),64)
        self.assertEqual(len(dev),64)
        for j,source in enumerate(material["old"]):
            query,story,mixed=(material[k][j] for k in ("queries","stories","mixed"))
            self.assertEqual(mixed,dict(story,query=query["query"]))
            self.assertEqual(source,dict(query,query=source["query"]))
            self.assertEqual(source["name"],mixed["name"])
            self.assertEqual(source["guest"],mixed["guest"])
            self.assertEqual(mixed["query"],material["mixed"][j^1]["query"])
            self.assertNotEqual(mixed["first"],material["mixed"][j^1]["first"])
            self.assertEqual((mixed["kind"],mixed["blank"]),(source["kind"],source["blank"]))
            if source["kind"]!="first":
                self.assertEqual(source["target"],mixed["target"])
        for i in range(1,4):
            self.assertEqual(len(schedule(i)),12*COUNT)

    def test_question(self):
        r=[]
        pairs=[]
        for j in range(64):
            pairs.append(dict(j=j,name=1,ordinary=1,complete=1,unwanted=0))
            for side in ("left","right"):
                for kind in ("name","ordinary"):
                    r.append(dict(kind=kind,j=j,side=side,right=1,exact=int(kind=="name"),positive=int(kind=="name")))
        data=dict(rows=r,pairs=pairs)
        self.assertEqual(stats(data)["exact"],64)
        views={str(k):data for k in range(4)}
        z=conflict(views,data)
        self.assertEqual(z["all_forms"],64)
        self.assertEqual(z["false_use"],0)
        pairs[1]["unwanted"]=1
        with self.assertRaises(AssertionError):
            stats(data)

    def test_cost(self):
        rows=[dict(form=j%4,choice=int(j<16)*3,bad=int(j<16),
                raw=int(j>=16),offered=int(j<16)) for j in range(32)]
        z,f=rotate(rows)
        self.assertAlmostEqual(z,16-16*.05)
        self.assertEqual(f,8)


if __name__=="__main__":
    unittest.main()
