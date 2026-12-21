"""Decision versus outcome accounting for the voluntary read study."""
from notepad_run import QUIET
import unittest
import consult_scores as s


def base(color,own,can,swap):
    return dict(first=color,direct=own,forced=can,chance=int(can and not own),replaced=swap,
                chat=int(color==1),files=int(color==3),visits=int(color==3),
                passed=0,selected=(own if color==1 else can if color==3 else 0))


class Consultation(unittest.TestCase):
    def test_cost_and_switch(self):
        a={j:base(1,1,1,3) for j in range(8)}
        b={j:base(3,0,1,1) for j in range(8)}
        val=s.policy(a,b)
        self.assertEqual((val["paired"],val["broken"],val["both"],val["delivered"]),(8,8,8,0))
        self.assertEqual((val["routed"],val["always"],val["never"],val["hand"]),(72,64,40,-8))
        for j in range(3):
            b[j]=base(2,0,1,3)
        self.assertEqual(s.policy(a,b)["paired"],5)
        self.assertEqual(s.policy(a,b)["opportunities"],8)

    def test_exposure_is_not_a_pass(self):
        a={j:base(3,1,1,3) for j in range(8)}
        b={j:base(3,0,1,3) for j in range(8)}
        v=s.policy(a,b)
        self.assertEqual(v["always"],v["routed"])
        self.assertEqual(v["both"],8)
        self.assertEqual(v["paired"],0)

    def test_retention_and_real_interruption(self):
        r=dict(paired=8,opportunities=10,broken=4,routed=75,never=50,always=60,edits=0,
             quiet_press=0,held=0,attempted=0,compared=24,before=13,after=13,least=20,
             helped=30,chances=40,wasted=1,known=10)
        gate=lambda **kw:s.qualify(dict(r,**kw),dict(paired=4))
        self.assertEqual(gate()["passed"],1)
        for k,val in (("after",12),("quiet_press",1),("wasted",2),("known",0),("helped",29),
                      ("least",19),("attempted",1),("broken",2),("always",75),("paired",6)):
            self.assertEqual(gate(**{k:val})["passed"],0,k)
        self.assertEqual(gate(after=3)["selective"],1)

    def test_quiet_veto(self):
        event=dict(buttons=[],opened=-1,down=0,wrong=0,total_raw=0,presses=0,
                   first=0,quiet=QUIET,moving=0)
        item=s.safety(dict(quiet=event,write=event,normal_twin=dict(event,buttons=[0])))
        self.assertEqual(item["attempted"],1)
        self.assertEqual(item["edits"],0)
        self.assertEqual(item["quiet_press"],0)


if __name__=="__main__":
    unittest.main()
