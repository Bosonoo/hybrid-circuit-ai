"""Pre-fit checks of INKWELL. No held labels are delivered to the writer."""
from pathlib import Path
from unittest.mock import patch
import unittest
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkwell_cases as data
import inkwell_cell as live
from inkwell_run import SEAL
from bookplate_cell import State
from ribbon_cell import LiveSheet


class Head:
    def __init__(self):
        self.reader=self
        self.port=self
        self.observed=[]

    @staticmethod
    def tokens(text):
        return list(text.encode())

    @staticmethod
    def encode(img):
        return (img+32).tolist()

    def net(self,x):
        assert int(x[0,0])==0
        return None,((torch.ones(1,7),),)

    def proposed(self,body,texts):
        return torch.ones(1,7,dtype=torch.float64),(torch.zeros(1,4096),body,torch.ones(1,3))

    def admit(self,stage,permit,call):
        if bool(permit[0]):
            self.observed.append(call(0))
        return stage[0],self.start(stage[1])

    def start(self,body):
        return body+((torch.ones(1),),)


class Cases(unittest.TestCase):
    def test_seal(self):
        self.assertEqual(data.lock(),SEAL)
        self.assertEqual({int(v["mode"]=="name") for v in [data.row(j,0) for j in range(12)]},{0,1})
        for j in range(12):
            self.assertEqual(data.row(j,0)["intro"],data.row(j,1)["intro"])
    def test_same_screens(self):
        from notepad_desk import scene
        for k in data.PHASES:
            for j in range(12):
                self.assertEqual(scene(data.row(j,0),k),scene(data.row(j,1),k))
    def test_grades(self):
        q=data.row(0,0)
        m=dict(complete=1,opened=0,wrong=0,submitted=1,early=0,down=0,double=0)
        self.assertEqual(data.author(q,"Celeste",m),"Celeste")
        self.assertEqual(data.author(q,"Celeste",dict(m,opened=1)),"")
        self.assertEqual(data.score("write",q,"Celeste lost the necklace.",m,"Celeste","Josie"),(1,0))
        self.assertEqual(data.score("write",q,"Josie lost the necklace.",m,"Celeste","Josie"),(0,1))
        self.assertEqual(data.score("write",q,"Celeste.",m,"Celeste","Josie"),(0,0))
    def test_input_barrier(self):
        obj=object.__new__(live.Ink)
        obj.w=None
        obj.net=live.Transition(Head())
        obj.port=obj.net.writer
        obj.pins=[0.]*7+[1.]
        obj.route_weights=torch.zeros(4097,3,dtype=torch.float64)
        obj.route_weights[-1,1]=2.
        page=LiveSheet((),None,0,-1,None,True,0)
        s=State(page,torch.zeros(4),-1,0,False,-1,torch.zeros(4))
        with patch.object(live,"line",return_value=np.array([65,69],np.int16)),patch.object(
                live,"read_page",return_value=np.array([1,43],np.int16)) as reader:
            obj.deny=False
            x=obj.take(None,s)
            obj.deny=True
            y=obj.take(None,s)
            reader.assert_not_called()
            self.assertEqual((x.first,y.first),(3,1))
            self.assertTrue(torch.equal(x.light,y.light))
            obj.deny=False
            z=obj.take(None,x)
            reader.assert_called_once()
            self.assertEqual(z.choice,1)
            self.assertEqual(len(obj.net.writer.observed),1)
            head,next_state=obj.net(torch.tensor([[2]]),z.page.language)
            self.assertEqual(head.shape,(1,1,4096))
            with self.assertRaises(AssertionError):
                obj.net(torch.tensor([[2]]),next_state)
            obj.route_weights[-1,2]=5.
            waiting=obj.take(None,s)
            self.assertEqual(waiting.closed,1)
            reader.assert_called_once()


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
