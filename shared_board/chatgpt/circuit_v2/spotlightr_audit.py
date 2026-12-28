"""Independent checks against visible clauses before any fitting."""
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spotlight_audit import audit


def check():
    import spotlightr_cases as c
    data=c.deck()
    held={x[2]for x in data}
    assert data[:1080]==c.base.deck()and len(data)==len(held)==1464
    assert Counter(t[0]for t in data)=={k:g*n for k,g,n in zip(c.SETS,c.GROUPS,c.SIZES,strict=True)}
    for k,j,q,w,v in data:
        if k!="after":
            audit(q,w,v,k in c.SETS[:4])
        else:
            first,second=sorted((w,v),key=q.index)
            assert "The first idea is "+first+". The second idea is "+second+"."in q
            keep=(w==first)
            assert keep==q.endswith("Use the first idea. Drop the second idea.")
            assert (not keep)==q.endswith("Drop the first idea. Use the second idea.")
    def check_quartet(t,q):
        a,b,d,e=t
        assert a[1:]==e[1:]==d[:0:-1]==b[:0:-1]
        assert len(set(x[0]for x in t))==4
        for x,y in ((a,b),(d,e)):
            first=min(x[1:],key=x[0].index)
            assert first==min(y[1:],key=y[0].index)
            end=x[0].index(first)+len(first)
            assert (x[0][:end]==y[0][:end])==q
        assert a[0].index(a[1])<a[0].index(a[2]) and d[0].index(d[1])<d[0].index(d[2])
    for k in (*c.SETS[4:8],"recast","after"):
        seq=[x[2:]for x in data if x[0]==k]
        for j in range(0,len(seq),4):
            t=seq[j:j+4]
            check_quartet(t,k!="early")
            if k=="after":
                assert len(set(tuple(sorted(v[0].split()))for v in t))==1
                for a,b in ((t[0],t[1]),(t[2],t[3])):
                    end=a[0].index(a[2])+len(a[2])
                    assert a[0][:end]==b[0][:end]
    for i in (1,2,3):
        m,n=(c.curriculum(i,k)for k in c.TRAIN)
        assert len(m)==len(n)==4096 and [v[1:]for v in m]==[v[1:]for v in n]
        assert Counter(x for p,_,_ in m for x in p.split())==Counter(x for p,_,_ in n for x in p.split())
        for t in (m,n):
            assert not {r[0]for r in t}&held
            for j,(p,a,b)in enumerate(t):audit(p,a,b,j<2240)
            totals=Counter()
            for j in range(2240,3776,4):
                group=t[j:j+4]
                late=any(s in group[0][0]for s in c.INITIAL)
                check_quartet(group,late)
                totals[late]+=1
                k=(j-2240)//384
                for s,text in enumerate(group[:2]):
                    end=(c.HOLD,c.CHANGE)[s][(k+1)%4]
                    assert ". "+(end if late else end.split(". ")[1])+group[0][2]+"."not in text[0]
            assert totals=={True:192,False:192}and sum(not x[1]for x in t)==320
    print("verified all 24576 training and 1464 held instructions, chronology and balanced roles")


if __name__=="__main__":check()
