"""LIVEINK. Piece merging, exact-once closure, word boundaries and exchange thresholds."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveink_run as r
from liveink_run import cell,task,np,torch,ARMS


def test():
    seq="Ame went to the park."
    q,raw=cell.advance(cell.begin(),seq)
    assert q[0]==-1 and not q[1:].any() and len(raw)==12
    assert np.array_equal(raw,np.frombuffer(seq[:12].encode(),np.uint8).astype(np.int16)-32)
    for j in range(len(seq)+1):
        s,t=cell.advance(cell.begin(),seq[:j])
        s2,u=cell.advance(s,seq[j:],stop=True)
        assert torch.equal(q,s2) and (t is None)!=(u is None)
        assert np.array_equal(t if u is None else u,raw)
    _,y=cell.advance(cell.begin(),"no final",stop=True)
    assert cell.parent.textof(y)=="no final"
    _,z=cell.advance(cell.begin(),"B"*1000)
    assert len(z)==cell.SLOTS
    assert cell.advance(q,"Some more words.")[1] is None
    a=[]
    for j,d,b,k in task.SITES:
        for arm in ARMS:
            for name in task.FIELDS[:4]:
                a.append(dict(j=j,draw=d,variant=b,change=k,arm=arm,valid=1,pair=1,ack=0,quiet=0,
                   role=name,own=1,swap=1,deny=int(arm!="erased"),look=int(name=="visible"),
                   voluntary=int(arm=="erased"),other_before=0,benefit=0,spoil=0,waste=0,stale=0))
    cases=r.result(a)
    assert cases["contrast"]==dict(added=16,improvement=16,repair=1,candidate=0,component=1)
    assert all(t["opposites"]==8 and t["exchange"]==16 for t in cases["summary"])
    print("LIVEINK",cell.SPAN,len(a))


if __name__=="__main__":
    test()
