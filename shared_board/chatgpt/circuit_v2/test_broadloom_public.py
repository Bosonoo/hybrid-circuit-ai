"""No network, fitted model, owner input or non-public data is used in these checks."""
from pathlib import Path
from collections import Counter
import sys,itertools,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import broadloom_cases as w
import broadloom_counts as p


def cases():
    w.validate()
    for i in (1,2,3):
        watch=w.paired(i)
        tests={a[0]for t in w.base.TAGGED for a,b,_ in w.base.heldout(i,t)}
        for line,want,absent,cond in watch:
            tests.update((*line,absent,cond))
            assert sum(a!=b for a,b in zip(line[0].split(),absent.split(),strict=True))==1
            assert len(want)==6 and [j for j,m in enumerate(want)if m]==[1,3,5]
        seen=set()
        signatures=[]
        pools=w.base.course(i)
        maxlen=0
        for j in range(1,2049):
            rows=w.draw(i,j,pools)
            assert [a[3]for a in rows]==[2]*36+[1]*4+[0]*8
            offset=20 if j%2 else 0
            for k,(front,q,value,op,delay,cancel,plain,missing,tail)in enumerate(rows):
                assert front!=missing and bool(value)==(op==2)
                assert rows[k^1][1]==q==rows[k^2][1] and q==rows[k^3][1]
                if k<36:
                    assert len({rows[n][2]for n in (k,k^1,k^2,k^3)})==2
                    if k<12:assert value==rows[k^1][2]!=rows[k^2][2]
                    elif k<20:assert value==rows[k^2][2]!=rows[k^1][2]
                    else:assert value==rows[k^3][2]!=rows[k^2][2]
                seen.update((front,q,delay,cancel,plain))
                if offset<=k<offset+12:seen.update((missing,q+tail))
            signatures.append(w.base.old.digest(rows))
        assert len(set(signatures))==2048 and not seen&tests
        bound=max(len(re.findall("[A-Za-z]+",text))for text in seen)
        assert bound<=52
        print("BROADLOOM",i,len(seen),bound,w.base.old.digest(signatures),flush=True)


def fixtures():
    perfect=[dict(seed=1,course="prior",j=j,exact=2047,raw=2047,routed=0,tied=0,bad=0,hush=0)
             for j in range(96)]
    a=p.serial(perfect)["sequence"][0]
    assert a["pass_serial"]==1 and a["complete"]==a["both"]==a["swap"]==96
    for k in (0,2,4,6,8,10):
        perfect[0]["raw"]=2047-(1<<k)
        a=p.serial(perfect)["sequence"][0]
        assert a["pass_serial"]==0 and a["unwanted"]==0 and a["unwanted_raw"]==1
    for k in (1,3,5,7,9):
        perfect[0]["raw"]=2047-(1<<k)
        assert p.serial(perfect)["sequence"][0]["unwanted_raw"]==0
    for j in range(96):perfect[j]["exact"]=2047-(1<<8)
    a=p.serial(perfect)["sequence"][0]
    assert a["both"]==0 and a["swap"]==96 and a["complete"]==96 and a["pass_serial"]==0
    print("BROADLOOM serial masks, unfiltered speech and conditional controls checked")


if __name__=="__main__":
    assert not sys.flags.optimize
    fixtures()
    if len(sys.argv)==1:p.test()
    else:
        assert sys.argv[1]=="fixture"
        cases()
