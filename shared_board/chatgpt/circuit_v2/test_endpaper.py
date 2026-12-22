"""Synthetic checks. No model or private story needed."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import endpaper_run as m
from endpaper_cases import compare,gate,book,lock,observed,AT


def row(x,y,z,transfer=1,eligible=1):
    return dict(object32=x,object256=y,object4096=z,job32=0,name32=1,name4096=1,
                transfer=transfer,eligible=eligible)


class Test(unittest.TestCase):
    def test_gate(self):
        g=[row(1,1,0) for _ in range(4)]+[row(1,1,1) for _ in range(8)]
        a=gate(g+[row(0,0,1,0,1),row(0,1,1,1,0)])
        self.assertEqual((a["n"],a["loss"],a["late_dominant"],a["loss_criterion"]),(12,4,1,1))
        self.assertEqual(a["kept_object"],8)
        self.assertEqual(gate(g[:-1])["loss_criterion"],0)
        self.assertEqual(gate(g+[row(0,0,1),row(0,0,1)])["loss_criterion"],0)
        self.assertEqual(gate([])["covered"],0)

    def test_return(self):
        g=[row(1,0,1),row(0,1,0),row(1,1,0),row(0,0,1)]
        delta=compare(g,"object",32,4096)
        self.assertEqual(tuple(delta[k] for k in ("lost","repaired","wrong_both","kept","loss")),(1,1,1,1,0))

    def test_interruption(self):
        self.assertEqual(len(lock()),64)
        t=book.cases("return")[0]
        r=dict(text="Ada",reason="end")
        b=dict(story=dict(ids=[11]*1024,reason="end"),opening=dict(
            text="Ada the shepherd carried a lantern.",reason="end"),job=r,name=r,object=r)
        answers={str(x):{k:[r] for k in m.FIELDS} for x in AT}
        obs=observed(t,0,"return",answers,b)
        self.assertEqual(obs["eligible"],1)
        b["story"]["ids"].pop()
        self.assertEqual(observed(t,0,"return",answers,b)["eligible"],0)
        answers["1024"]["job"]=[dict(text="Ada",reason="limit")]
        with self.assertRaises(AssertionError):
            observed(t,0,"return",answers,b)

    def test_exact_tail(self):
        data=[dict(story=dict(ids=[10]*32,reason="end")) for _ in range(m.N)]
        data[1]["story"]["ids"].append(23)
        data[2]["story"]["ids"]=[10]*7
        trace=m.torch.full((2,m.N,2),-1,dtype=m.torch.long)
        trace[:,:,1]=0
        trace[0,:,0]=3
        trace[0,1,0]=23
        trace[1,1,0]=3
        trace[0,2,0]=-1
        self.assertEqual(m.continuation(trace,data),m.N)
        trace[1,0,0]=9
        with self.assertRaises(AssertionError):
            m.continuation(trace,data)


if __name__=="__main__":
    unittest.main()
