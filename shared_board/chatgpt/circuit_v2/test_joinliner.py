"""JOINLINER. Device proposal, delayed receipt and the challenge convention."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinliner_run as run
import ribbon_cell as ribbon
from keyway_cell import Pen
from joinliner_run import optics,task


def test():
    assert run.LOCK==task.lock(dict(run.parent.practice()))
    assert sum(len(task.sequence(q)) for *_,q in task.SITES)==336
    assert task.separate("See."," Then.") and not task.separate("See.","Then.")
    assert task.separate("See. ","Then.") and not task.separate("See. "," Then.")
    assert task.separate("See.\n","Then.") and not task.separate("See.","  Then.")
    assert not task.separate(""," ") and task.separate("","Then.")
    assert task.difference("abc","ab")==2 and task.difference("","")==-1
    assert len(task.challenge("Now.","wrap").splitlines()[-1])==64
    assert task.challenge("Now.","wrap").endswith("!")
    # Synthetic untrained test double. Neither the action nor its receipt may
    # require an extra sample or a language update.
    fake=object.__new__(optics.Boundary)
    fake.gap=np.ones(optics.WIDTH)
    fake.consume=False
    fake.n=4096
    fake.space=8
    fake.w=None
    fake.port=SimpleNamespace(output={10:np.array([26,13]),4106:np.array([0,26,13])})
    seen=np.full(64,20,dtype=np.int16)
    p=Pen(None,seen,None,None,None,2,0,0,1,0,0,0)
    st=ribbon.LiveSheet((4,),p,4,10,object(),False,0)
    src=SimpleNamespace(choice=0)
    with patch.object(optics.Occupied,"join",return_value=st):
        sent=fake.join(None,src)
        assert sent.pending==4106 and sent.memory.index==0
        assert fake.join(None,SimpleNamespace(choice=1)) is st
        fake.consume=True
        assert fake.join(None,src).pending==fake.space
        fake.gap*=-1.
        assert fake.join(None,src) is st
    with patch.object(optics.Occupied,"join",return_value=st._replace(pending=3)):
        assert fake.join(None,src).pending==3
    with patch.object(ribbon,"observe",return_value=(4,seen)):
        for _ in range(49):
            sent=fake.feedback(None,sent)
        assert sent.memory.retries==1 and not sent.memory.clock and sent.pending==4106
    with patch.object(ribbon,"observe",return_value=(5,np.array([0]))):
        resumed=fake.feedback(None,sent)
    assert resumed.row==5 and resumed.memory.index==0 and resumed.pending==10
    assert resumed.language is st.language and resumed.rng is st.rng
    with patch.object(ribbon,"observe",return_value=(5,np.array([1]))):
        assert fake.feedback(None,sent).fault==8
    print("JOINLINER seal, leading space, hidden choice, stop, release, wrap, echo and retry passed")


if __name__=="__main__":
    test()
