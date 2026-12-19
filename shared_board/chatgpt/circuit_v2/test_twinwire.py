import torch
import unittest
from twinwire import change,packet,pairs,ARMS
from twinwire_scores import PACKET,summary,grade


class Twins(unittest.TestCase):
    def test_swap(self):
        v=torch.arange(4*6144).view(4,-1)
        st=((v+1,v-1),(v,v[:,:1]))
        self.assertTrue(torch.equal(change(st,"bank")[-1][0][2],v[3]))
        self.assertIs(change(st,"bank")[-1][1],st[-1][1])
        self.assertIs(change(st,"clear")[0],st[0])
        self.assertEqual(change(st,"clear")[-1][0].count_nonzero(),0)
        self.assertTrue(torch.equal(change(st,"whole")[0][0][3],v[2]+1))
        self.assertTrue(torch.equal(v,torch.arange(4*6144).view(4,-1)))

    def test_grade(self):
        self.assertEqual(packet(),PACKET)
        records=[]
        truth={}
        for f,j,inputs in pairs():
            own=[dict(reason="end",n=1,text=y+".") for q,y in inputs]
            truth.update({q:True for q,y in inputs})
            rev=own[::-1]
            clear=[dict(reason="end",n=0,text="")]*2
            records.append(dict(family=f,example=j,answers=dict(intact=own,whole=rev,clear=clear,bank=rev)))
        left=list(summary("on",records,truth))
        for item in records:
            val=item["answers"]
            val["clear"]=val["bank"]=val["intact"]
        right=list(summary("off",records,truth))
        self.assertEqual(len(right),8)
        for i in (0,4):
            check=grade(left[i:i+4],right[i:i+4])
            self.assertTrue(check["numeric"])
            self.assertEqual(check["gain"],128)
            self.assertEqual(left[i+2]["both_donor"],64)
            self.assertFalse(grade(right[i:i+4],left[i:i+4])["numeric"])
        records[-1]["answers"]["whole"]=records[-1]["answers"]["intact"]
        bad=list(summary("off",records,truth))
        self.assertFalse(grade(left[-4:],bad[-4:])["numeric"])

    def test_latches(self):
        from book_cell import make
        a=torch.tensor([[0,1,78,92,3],[0,1,48,91,3]])
        for k in ("rivet","drain","bind","pool"):
            net=make(k,"small",False)
            with torch.no_grad():
                _,state=net(a)
                for arm in ARMS:
                    q,_=net(torch.tensor([[2],[2]]),change(state,arm))
                    self.assertTrue(torch.isfinite(q).all())


if __name__=="__main__":
    unittest.main()
