import unittest
from outline_scores import count


class OpticalCounts(unittest.TestCase):
    def test_complete_layout(self):
        block=dict(n=1,mode=0,dim=False,rows=[])
        for i in range(4):
            e=2 if i==2 else 1
            c=dict(currents=[0.,float(e==1),float(e==2)],edge=e)
            block["rows"].append(dict(i=0,focus=i,target=2,initial=3,wanted=e,mode=0,fixed=c))
        self.assertTrue(count(block,"fixed")["passed"])
        block["rows"][0]["fixed"]=dict(currents=[.7,.3,0.],edge=0)
        self.assertEqual(count(block,"fixed")["complete"],0)
        block["rows"][0]["fixed"]=dict(currents=[.1,.25,.65],edge=2)
        self.assertEqual(count(block,"fixed")["wrong"],1)
        block["rows"][0]["fixed"]["edge"]=1
        with self.assertRaises(AssertionError):
            count(block,"fixed")
