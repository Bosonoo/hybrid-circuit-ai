import unittest
from collections import Counter
from turnabout_cases import pairs,ROLES,SPLIT,copy,stamp
from turnabout_scores import joint,best,response


class Turnabout(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(stamp(),"e814c3b1f71c8a9fd8900708110f228406c8e96cea011ebaa9cbeea6dadb0aaa")
        self.assertEqual(len(list(pairs())),64)
        self.assertEqual(len(list(copy())),32)
        roster=Counter()
        for x,y in pairs():
            self.assertEqual(x["choices"],y["choices"])
            self.assertEqual(x["gold"],(y["gold"][1],y["gold"][0],y["gold"][2]))
            for u in (x,y):
                self.assertEqual(len(set(u["gold"])),3)
                for i,word in enumerate(u["gold"]):
                    roster[u["group"],u["form"],u["reverse"],i,word]+=1
        self.assertEqual(set(roster.values()),{1})

    def test_scores(self):
        good=dict(text="Joy.",reason="end")
        self.assertTrue(response(good,"Joy")["correct"])
        self.assertFalse(response(good,"Joy")["exact"])
        for s in ("Joy. Nia","Joy??","joyce","My choice is Joy."):
            self.assertFalse(response(dict(good,text=s),"Joy")["correct"])
        self.assertEqual(best([-3,-2,-2]),-1)
        self.assertEqual(best([-5,-7,-9]),0)

    def test_wrong_question_and_bias(self):
        data=[]
        for n in (0,1,2,1,0,2):
            data.append(dict(target=n,reverse=int(len(data)>=3),names=[-2.,-3.,-5.],choice=int(n==0),correct=n==0))
        self.assertEqual(joint(data)["zero"],2)
        self.assertEqual(joint(data)["free"],0)
        for r in data:
            r.update(correct=1,choice=1)
            r["names"][r["target"]]=-1.
        self.assertEqual(joint(data)["free"],1)
        self.assertEqual(joint(data)["sign"],2)
        data[-1]["correct"]=0
        self.assertEqual(joint(data)["free"],0)
        self.assertEqual(joint(data)["moves_both"],1)
