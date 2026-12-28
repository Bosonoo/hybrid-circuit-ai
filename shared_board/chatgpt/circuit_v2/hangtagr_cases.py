"""HANGTAGR. Reuse precisely the balanced directive lessons. No acting from labels."""
from pathlib import Path
import sys,re,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_teach as prior
import switchplate_cases as c
from switchplate_cases import pin,STEPS


def extra(s,y):
    # Learn the two observed links for all examples. Suppress goal loss on a cancellation.
    w=re.findall("[a-z]+",s.lower())
    switches=[j for j,v in enumerate(w)if v in c.OBJECTS]
    anchors=[j for j,v in enumerate(w)if v in c.ANCHORS]
    assert len(switches)==2 and len(anchors)==3 and len(w)<=52
    a,b,x=anchors
    assert switches[0]<a<switches[1]<b<x
    assert w[a]!=w[b]and w[x]in (w[a],w[b])
    edges=list(zip(anchors[:2],switches,strict=True))
    assert all(1<=u-v<=6 for u,v in edges)
    return (s,2,-1,-1,edges)if y==1 else (s,1,switches[int(w[x]==w[b])],x,edges)


def course(i):
    pairs,spans=prior.materials(i)
    material=[]
    checksum=hashlib.sha256()
    for j in range(1,STEPS+1):
        batch=pairs[(j-1)*22:j*22]
        b=c.sample(i,j,"guide")
        assert [s for s,*_ in b]==[s for s,k in batch[:14]]
        b.extend(extra(*v)for v in batch[14:])
        material.append(b)
        checksum.update(pin(b).encode("ascii"))
    assert len(material)==640 and sum(len(v)for v in material)==14080
    assert sum(t[2]>=0 for v in material for t in v)==6080
    return material,checksum.hexdigest()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for k in sys.argv[4:]:
        b,d=course(int(k))
        print("HANGTAGR",k,d,len(b),flush=True)
