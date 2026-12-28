"""Validate all layer exchanges on synthetic values before examining the trained writer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backstay_run import (CROSS,torch,merge,LAYOUT,deck,visit,PAIRS,components,fingerprint)
from backstay_plan import index,lane,FULL,PART,MASK
from seafold_read import pack
from backstay_report import matches


def test():
    torch.set_num_threads(1)
    values=torch.arange(12,dtype=torch.float32)[:,None]*50
    def origin(b):
        seq=tuple(tuple((values+b+2*k+j).expand(-1,x)for j,x in enumerate(g))for k,g in enumerate(LAYOUT))
        state=pack(seq)
        return state,values.clone(),-values.clone(),values.clone()
    states=(origin(0),origin(1000))
    h=fingerprint(states)
    for a in CROSS:
        new=merge(states,a)
        assert all(torch.equal(v,w)for v,w in zip(new[1:],states[0][1:]))
        assert torch.equal(new[0][:,15360:],states[0][0][:,15360:])
        x=components(new)[0].reshape(12,24,640)
        assert set(lane(a,j)for j in range(12))==set(range(12))
        for j in range(12):
            for k in range(24):
                carry=bool(CROSS[a]&(1<<k))
                recent=int(carry and not a.startswith("remote_"))
                assert (x[j,k]==(lane(a,j)if carry else j)*50+1000*recent+k).all()
        if a in PART:assert MASK[a]^MASK[PART[a]]==FULL and not MASK[a]&MASK[PART[a]]
    assert fingerprint(states)==h
    assert len(CROSS)==15 and len(set(MASK.values()))==10
    for j in range(48,96):
        t=deck()[j]
        u=deck()[index("opposite",j)]
        assert u[6]==t[6][::-1]
        for p,q in PAIRS:
            assert visit(t,p)[0][-1]==visit(u,q)[0][-1]
        for a in ("next","prior"):
            k=index(a,j)
            assert k//4!=j//4 and k%4==j%4
            assert index("next",index("prior",j))==j
        txt=" ".join(t[6][1])
        assert matches(u[6][0],txt,t[6])==(1,1,1,1,0,0,0)
    print("BACKSTAY",len(CROSS),"transfers, complements, opposite assignments, donors checked")


if __name__=="__main__":test()
