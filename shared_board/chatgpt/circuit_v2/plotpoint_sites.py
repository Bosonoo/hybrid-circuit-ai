"""PLOTPOINT. Placement in training sequences only. No score or action can call into the writer."""
from pathlib import Path
import sys,hashlib
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_cases as q
from foundry_cases import EVENTS,Lexicon,pin,STEPS

ARMS=("offset","branch")
SHARE=.4


@lru_cache(None)
def catalogue(lex):
    def select(cases):
        ids=[lex.ids(" "+x)for x in cases]
        assert len(set(ids))==len(ids)
        out={}
        for line in ids:
            fork=tuple(j for j in range(len(line))if any(
                y[:j]==line[:j]and len(y)>j and y[j]!=line[j]for y in ids))
            shift=tuple(sorted((j+len(line)//2)%len(line)for j in fork))
            assert 0<len(fork)==len(set(shift))<len(line)
            out[line]=(shift,fork)
        return out
    return (select([v for e in EVENTS for v in e.problem]),
            select([e.result.capitalize()+"."for e in EVENTS]),
            select([v for e in EVENTS for v in e.finish]))


def marks(lex,question):
    # Use the actual course segmentation at the lexical inserts. It may differ
    # from encoding an entire answer as a single string.
    template=question[1]
    tar,modes=lex.pieces(question)
    a=[0]*len(tar)
    b=a.copy()
    c=a.copy()
    if question[2]!=q.c.TALE:return a,b,c
    assert template.count(".")==5
    sentences=template.split(".")[:-1]
    for which,site in enumerate((1,3,4)):
        seq=lex.ids(sentences[site]+".")
        starts=[j for j in range(len(tar)-len(seq)+1)if tuple(tar[j:j+len(seq)])==seq]
        assert len(starts)==1,(site,template,seq,tar)
        loc=starts[0]
        offset,chosen=catalogue(lex)[which][seq]
        for dest,slots in ((a,offset),(b,chosen)):
            for j in slots:
                assert modes[loc+j]==0 and not dest[loc+j]
                dest[loc+j]=which+1
    c=[int(v==0)for v in modes]
    assert sum(u>0 for u in a)==sum(v>0 for v in b)
    return a,b,c


def positions(i,j,lex):
    locations=[[],[],[]]
    for group in q.course(i,j,"vary"):
        assert len(group)==3
        for k,t in enumerate(group):
            if k==1:
                for to,x in zip(locations,marks(lex,t),strict=True):to.extend(x)
            else:
                n=len(lex.pieces(t)[0])
                for to in locations:to.extend([0]*n)
    return locations


def audit(h,i):
    lex=Lexicon(h,i)
    count=0;matches=0;total=0
    parts=[0]*3
    proof=hashlib.sha256()
    for j in range(1,STEPS+1):
        a,b,c=positions(i,j,lex)
        proof.update(pin([a,b,c]).encode("ascii"))
        count+=sum(int(x>0)for x in b)
        matches+=sum(int(x*y>0)for x,y in zip(a,b,strict=True))
        total+=sum(c)
        for k in range(3):
            assert a.count(k+1)==b.count(k+1)
            parts[k]+=a.count(k+1)
        assert all(not (x or y)or z for x,y,z in zip(a,b,c,strict=True))
        batch,packed,n=q.training(i,j,lex,"vary")
        assert len(a)==sum(sum(v!=-100 for v in row[1])for row in packed[:4])
        assert all(n>=len(t[0])for t in packed)
    return dict(seed=i,sites=count,overlap=matches,total=total,parts=parts,mark=proof.hexdigest())


if __name__=="__main__":
    for i in (1,2,3):print(audit(Path(sys.argv[1]),i),flush=True)
